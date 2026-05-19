from __future__ import annotations

import os
import tempfile
from pathlib import Path

_MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "stablecoin-yield-allocator-mpl"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

_XDG_CACHE_DIR = Path(tempfile.gettempdir()) / "stablecoin-yield-allocator-cache"
_XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_XDG_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from allocator.backtest import BacktestResult


DEFAULT_NAV_SHOCK = 0.05
DEFAULT_RISK_LOOKBACK_HOURS = 14 * 24
WRONG_WAY_WEIGHT_DIFF_THRESHOLD = 0.05
DEFAULT_EVENT_WINDOWS = (
    ("jan_fomc_leadup", "2026-01-11", "2026-01-25"),
    ("feb_fomc_minutes_usd1_depeg", "2026-02-16", "2026-03-01"),
)


def build_one_day_nav_shock_stress_from_result(
    result: BacktestResult,
    initial_capital: float,
    nav_shock: float = DEFAULT_NAV_SHOCK,
) -> pd.DataFrame:
    """Build a deterministic one-day single-reserve NAV shock table from a backtest result."""
    if result.hourly_curve.empty:
        raise ValueError("result.hourly_curve cannot be empty")
    final_portfolio_value = float(result.hourly_curve["strategy_value"].iloc[-1])
    return build_one_day_nav_shock_stress(
        final_weights=result.final_weights,
        rebalances=result.rebalances,
        initial_capital=initial_capital,
        final_portfolio_value=final_portfolio_value,
        nav_shock=nav_shock,
    )


def build_one_day_nav_shock_stress(
    final_weights: pd.Series,
    rebalances: pd.DataFrame,
    initial_capital: float,
    final_portfolio_value: float,
    nav_shock: float = DEFAULT_NAV_SHOCK,
) -> pd.DataFrame:
    """
    Apply a stylized deterministic one-day NAV loss to one reserve at a time.

    This is an exposure stress, not a modeled depeg probability.
    """
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if final_portfolio_value <= 0:
        raise ValueError("final_portfolio_value must be positive")
    if nav_shock < 0:
        raise ValueError("nav_shock must be non-negative")

    final = final_weights.astype(float).clip(lower=0.0)
    if final.empty:
        raise ValueError("final_weights cannot be empty")
    if float(final.sum()) > 0.0:
        final = final / float(final.sum())

    weights_by_type = {"final": final}
    average = _average_rebalance_weights(rebalances)
    if not average.empty:
        weights_by_type["average"] = average.reindex(final.index).fillna(0.0)

    cumulative_yield = final_portfolio_value - initial_capital
    rows: list[dict[str, float | str]] = []
    for weight_type, weights in weights_by_type.items():
        for reserve, weight in weights.items():
            loss_dollars = final_portfolio_value * float(weight) * nav_shock
            rows.append(
                {
                    "reserve": str(reserve),
                    "weight_type": weight_type,
                    "weight": float(weight),
                    "nav_shock": nav_shock,
                    "loss_dollars": loss_dollars,
                    "loss_pct_of_cumulative_yield": loss_dollars / cumulative_yield
                    if cumulative_yield > 0
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_wrong_way_apr_vol_audit(
    hourly_apr: pd.DataFrame,
    rebalances: pd.DataFrame,
    lookback_hours: int = DEFAULT_RISK_LOOKBACK_HOURS,
    material_weight_diff: float = WRONG_WAY_WEIGHT_DIFF_THRESHOLD,
) -> pd.DataFrame:
    """Audit whether reserve weights rise during high rolling APR-instability periods."""
    weights = extract_weight_matrix(rebalances)
    if hourly_apr.empty:
        raise ValueError("hourly_apr cannot be empty")
    if weights.empty:
        raise ValueError("rebalances must include weight_* columns")
    if lookback_hours <= 1:
        raise ValueError("lookback_hours must be greater than 1")

    rolling_volatility = compute_prior_rolling_apr_volatility(hourly_apr, lookback_hours)
    aligned_volatility = align_to_rebalance_timestamps(rolling_volatility, weights.index)
    reserves = [reserve for reserve in weights.columns if reserve in aligned_volatility.columns]

    rows: list[dict[str, float | str | bool]] = []
    for reserve in reserves:
        frame = pd.DataFrame(
            {
                "weight": weights[reserve].astype(float),
                "rolling_apr_instability": aligned_volatility[reserve].astype(float),
            }
        ).dropna()

        if frame.empty:
            avg_volatility = np.nan
            correlation = np.nan
            top_quartile_weight = np.nan
            bottom_quartile_weight = np.nan
            diff = np.nan
        else:
            avg_volatility = float(frame["rolling_apr_instability"].mean())
            correlation = _safe_correlation(frame["weight"], frame["rolling_apr_instability"])
            high_threshold = float(frame["rolling_apr_instability"].quantile(0.75))
            low_threshold = float(frame["rolling_apr_instability"].quantile(0.25))
            top_quartile_weight = float(
                frame.loc[frame["rolling_apr_instability"] >= high_threshold, "weight"].mean()
            )
            bottom_quartile_weight = float(
                frame.loc[frame["rolling_apr_instability"] <= low_threshold, "weight"].mean()
            )
            diff = top_quartile_weight - bottom_quartile_weight

        wrong_way_flag = bool(np.isfinite(diff) and diff >= material_weight_diff)
        rows.append(
            {
                "reserve": reserve,
                "average_weight": float(weights[reserve].mean()),
                "max_weight": float(weights[reserve].max()),
                "average_rolling_apr_instability": avg_volatility,
                "weight_apr_instability_correlation": correlation,
                "average_weight_top_instability_quartile": top_quartile_weight,
                "average_weight_bottom_instability_quartile": bottom_quartile_weight,
                "top_minus_bottom_quartile_weight": diff,
                "wrong_way_flag": wrong_way_flag,
                "flag_reason": "weight materially higher during high APR-instability periods"
                if wrong_way_flag
                else "",
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["wrong_way_flag", "top_minus_bottom_quartile_weight"],
        ascending=[False, False],
    )


def build_event_window_signal_audit(
    hourly_apr: pd.DataFrame,
    rebalances: pd.DataFrame,
    strategy,
    event_windows: tuple[tuple[str, str, str], ...] = DEFAULT_EVENT_WINDOWS,
) -> pd.DataFrame:
    """Report model-visible forecast and APR-covariance signals around annotated event windows."""
    weights = extract_weight_matrix(rebalances)
    if hourly_apr.empty:
        raise ValueError("hourly_apr cannot be empty")
    if weights.empty:
        raise ValueError("rebalances must include weight_* columns")

    risk_lookback_hours = getattr(strategy, "risk_lookback_hours", DEFAULT_RISK_LOOKBACK_HOURS)
    credible_bound_z = getattr(strategy, "credible_bound_z", 0.0)
    min_history_hours = getattr(strategy, "min_history_hours", 0)
    rolling_volatility = compute_prior_rolling_apr_volatility(hourly_apr, risk_lookback_hours)
    aligned_volatility = align_to_rebalance_timestamps(rolling_volatility, weights.index)

    rows: list[dict[str, float | int | str | pd.Timestamp]] = []
    for window_name, start, end in event_windows:
        start_ts = _to_utc_timestamp(start)
        end_ts = _to_utc_timestamp(end)
        window_weights = weights.loc[(weights.index >= start_ts) & (weights.index <= end_ts)]

        for timestamp, weight_row in window_weights.iterrows():
            history = hourly_apr.loc[hourly_apr.index < timestamp]
            if len(history) < min_history_hours:
                continue

            forecast = strategy.optimizer_forecast(history)
            covariance = strategy.apr_covariance(history).reindex(
                index=weights.columns,
                columns=weights.columns,
            ).fillna(0.0)
            forecast_mean = forecast.mean.reindex(weights.columns).astype(float)
            posterior_uncertainty = np.sqrt(
                forecast.state_variance.reindex(weights.columns).fillna(0.0).astype(float).clip(lower=0.0)
            )
            credible_apr = forecast_mean - credible_bound_z * posterior_uncertainty
            credible_rank = credible_apr.rank(ascending=False, method="min").astype(int)
            volatility_row = aligned_volatility.loc[timestamp].reindex(weights.columns)

            for reserve in weights.columns:
                rows.append(
                    {
                        "event_window": window_name,
                        "window_start": start_ts.date().isoformat(),
                        "window_end": end_ts.date().isoformat(),
                        "timestamp": timestamp,
                        "reserve": reserve,
                        "weight": float(weight_row[reserve]),
                        "forecast_apr": float(forecast_mean[reserve]),
                        "posterior_state_uncertainty": float(posterior_uncertainty[reserve]),
                        "credible_apr": float(credible_apr[reserve]),
                        "credible_apr_rank": int(credible_rank[reserve]),
                        "prior_apr_instability": float(volatility_row[reserve]),
                        "apr_variance": float(covariance.loc[reserve, reserve]),
                        "apr_covariance_with_cash": float(covariance.loc[reserve, "CASH"])
                        if "CASH" in covariance.columns
                        else np.nan,
                        "apr_covariance_with_usd1": float(covariance.loc[reserve, "USD1"])
                        if "USD1" in covariance.columns
                        else np.nan,
                    }
                )

    return pd.DataFrame(rows)


def compute_prior_rolling_apr_volatility(hourly_apr: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """Rolling APR-process standard deviation using only observations strictly before each timestamp."""
    return hourly_apr.astype(float).shift(1).rolling(lookback_hours, min_periods=lookback_hours).std(ddof=0)


def align_to_rebalance_timestamps(values: pd.DataFrame, rebalance_timestamps: pd.Index) -> pd.DataFrame:
    timestamps = pd.to_datetime(rebalance_timestamps, utc=True)
    aligned = values.sort_index().reindex(timestamps, method="ffill")
    aligned.index = timestamps
    return aligned


def save_one_day_nav_shock_chart(stress: pd.DataFrame, path: str | Path) -> None:
    """Save grouped bars of deterministic NAV stress loss as a percent of cumulative yield."""
    if stress.empty:
        return

    chart = stress.copy()
    chart["loss_pct_display"] = chart["loss_pct_of_cumulative_yield"] * 100.0
    pivot = chart.pivot(index="reserve", columns="weight_type", values="loss_pct_display")
    ordered_columns = [column for column in ("final", "average") if column in pivot.columns]
    pivot = pivot.loc[:, ordered_columns]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    pivot.plot(kind="bar", ax=ax, color=["#2563eb", "#f97316"][: len(pivot.columns)])
    ax.set_title("Stylized One-Day 5% Single-Reserve NAV Shock")
    ax.set_ylabel("Loss (% of cumulative strategy yield)")
    ax.set_xlabel("Reserve")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Weight type")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_wrong_way_apr_vol_chart(
    hourly_apr: pd.DataFrame,
    rebalances: pd.DataFrame,
    path: str | Path,
    lookback_hours: int = DEFAULT_RISK_LOOKBACK_HOURS,
) -> None:
    """Save a faceted weight-vs-rolling-APR-instability audit chart."""
    weights = extract_weight_matrix(rebalances)
    if weights.empty:
        return

    rolling_volatility = compute_prior_rolling_apr_volatility(hourly_apr, lookback_hours)
    aligned_volatility = align_to_rebalance_timestamps(rolling_volatility, weights.index)
    reserves = [reserve for reserve in weights.columns if reserve in aligned_volatility.columns]
    if not reserves:
        return

    ncols = 2
    nrows = int(np.ceil(len(reserves) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.7 * nrows), sharex=True)
    axes_array = np.atleast_1d(axes).ravel()

    for ax, reserve in zip(axes_array, reserves):
        frame = pd.DataFrame(
            {
                "weight": weights[reserve].astype(float),
                "rolling_apr_instability": aligned_volatility[reserve].astype(float),
            }
        )
        ax.plot(frame.index, frame["weight"] * 100.0, color="#2563eb", linewidth=1.8, label="Weight")
        ax.set_title(reserve)
        ax.set_ylabel("Weight (%)", color="#2563eb")
        ax.tick_params(axis="y", labelcolor="#2563eb")
        ax.grid(True, alpha=0.22)

        vol_ax = ax.twinx()
        vol_ax.plot(
            frame.index,
            frame["rolling_apr_instability"] * 100.0,
            color="#f97316",
            linewidth=1.3,
            alpha=0.85,
            label="14d APR instability",
        )
        vol_ax.set_ylabel("APR instability (pp)", color="#f97316")
        vol_ax.tick_params(axis="y", labelcolor="#f97316")

    for ax in axes_array[len(reserves) :]:
        ax.axis("off")

    fig.suptitle("Wrong-Way APR-Instability Audit: Weight vs Rolling APR Instability", fontsize=14)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_wrong_way_quartile_weight_chart(audit: pd.DataFrame, path: str | Path) -> None:
    """Save grouped bars of weights during low- and high-APR-instability regimes."""
    if audit.empty:
        return

    rows = audit.copy().sort_values("average_weight", ascending=False)
    reserves = rows["reserve"].to_numpy()
    x = np.arange(len(rows))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    bottom = rows["average_weight_bottom_instability_quartile"] * 100.0
    top = rows["average_weight_top_instability_quartile"] * 100.0
    ax.bar(x - width / 2, bottom, width, label="Bottom APR-instability quartile", color="#94a3b8")
    ax.bar(x + width / 2, top, width, label="Top APR-instability quartile", color="#f97316")

    flagged = rows["wrong_way_flag"].astype(bool).to_numpy()
    for idx, is_flagged in enumerate(flagged):
        if is_flagged:
            ax.annotate(
                "flag",
                xy=(x[idx] + width / 2, top.iloc[idx]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#b91c1c",
            )

    ax.set_title("Wrong-Way APR-Instability Audit: Weights in High vs Low Instability Regimes")
    ax.set_ylabel("Average weight (%)")
    ax.set_xlabel("Reserve")
    ax.set_xticks(x)
    ax.set_xticklabels(reserves)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def extract_weight_matrix(rebalances: pd.DataFrame) -> pd.DataFrame:
    weight_columns = [column for column in rebalances.columns if column.startswith("weight_")]
    if not weight_columns:
        return pd.DataFrame()

    weights = rebalances.loc[:, ["timestamp", *weight_columns]].copy()
    weights["timestamp"] = pd.to_datetime(weights["timestamp"], utc=True)
    weights = weights.set_index("timestamp")
    return weights.rename(columns={column: column.removeprefix("weight_") for column in weight_columns})


def _average_rebalance_weights(rebalances: pd.DataFrame) -> pd.Series:
    weights = extract_weight_matrix(rebalances)
    if weights.empty:
        return pd.Series(dtype=float)
    average = weights.mean().astype(float).clip(lower=0.0)
    if float(average.sum()) > 0.0:
        average = average / float(average.sum())
    return average


def _safe_correlation(left: pd.Series, right: pd.Series) -> float:
    if len(left) < 2:
        return float("nan")
    if float(left.std(ddof=0)) == 0.0 or float(right.std(ddof=0)) == 0.0:
        return float("nan")
    return float(left.corr(right))


def _to_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")
