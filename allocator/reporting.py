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

MATERIAL_TURNOVER_THRESHOLD = 0.001


def build_comparison_curves(
    strategy_curve: pd.DataFrame,
    equal_curve: pd.DataFrame,
    best_single_curve: pd.DataFrame,
    extra_curves: dict[str, pd.Series | pd.DataFrame] | None = None,
) -> pd.DataFrame:
    curves = strategy_curve[["strategy_value"]].join(
        [
            equal_curve[["equal_weight_value"]],
            best_single_curve[["best_single_value"]],
        ],
        how="inner",
    )
    if extra_curves:
        for column, curve in extra_curves.items():
            if isinstance(curve, pd.DataFrame):
                if column not in curve.columns:
                    raise ValueError(f"extra curve is missing expected column {column}")
                curves = curves.join(curve[[column]], how="inner")
            else:
                curves = curves.join(curve.rename(column), how="inner")
    return curves


def build_daily_reserve_yields(hourly_apr: pd.DataFrame, periods_per_year: int = 365 * 24) -> pd.DataFrame:
    daily_yields = (1.0 + hourly_apr.astype(float) / periods_per_year).resample("D").prod() - 1.0
    return daily_yields.reset_index().rename(columns={"index": "timestamp"})


def summarize_performance(
    comparison_curves: pd.DataFrame,
    rebalances: pd.DataFrame,
    initial_capital: float,
    gross_curve: pd.DataFrame | None = None,
) -> pd.Series:
    strategy = comparison_curves["strategy_value"]
    equal_weight = comparison_curves["equal_weight_value"]
    days = _elapsed_days(strategy.index)
    daily_returns = strategy.resample("D").last().pct_change().dropna()

    active_curve = strategy / equal_weight
    active_drawdown = active_curve / active_curve.cummax() - 1.0

    metrics = {
        "cumulative_yield_net": strategy.iloc[-1] / initial_capital - 1.0,
        "annualized_yield_net": _annualized_return(strategy.iloc[-1] / initial_capital, days),
        "daily_sharpe": _sharpe(daily_returns),
        "max_drawdown_vs_equal": abs(float(active_drawdown.min())),
        "total_turnover": float(rebalances["turnover"].sum()) if not rebalances.empty else 0.0,
        "average_daily_turnover": float(rebalances["turnover"].mean()) if not rebalances.empty else 0.0,
        "rebalance_days": float(len(rebalances)),
        "active_rebalance_days": float((rebalances["turnover"] >= MATERIAL_TURNOVER_THRESHOLD).sum())
        if not rebalances.empty
        else 0.0,
        "slippage_cost_total": float(rebalances["slippage_cost"].sum()) if not rebalances.empty else 0.0,
        "final_portfolio_value": float(strategy.iloc[-1]),
        "equal_weight_cumulative_yield": equal_weight.iloc[-1] / initial_capital - 1.0,
        "best_single_cumulative_yield": comparison_curves["best_single_value"].iloc[-1] / initial_capital - 1.0,
    }
    if gross_curve is not None:
        gross_value = gross_curve["strategy_value"].iloc[-1]
        metrics["gross_cumulative_yield"] = gross_value / initial_capital - 1.0
        metrics["slippage_drag"] = metrics["gross_cumulative_yield"] - metrics["cumulative_yield_net"]
    return pd.Series(metrics, name="value")


def format_metrics(metrics: pd.Series) -> str:
    percent_fields = {
        "cumulative_yield_net",
        "annualized_yield_net",
        "max_drawdown_vs_equal",
        "total_turnover",
        "average_daily_turnover",
        "equal_weight_cumulative_yield",
        "best_single_cumulative_yield",
        "gross_cumulative_yield",
        "slippage_drag",
    }
    currency_fields = {"slippage_cost_total", "final_portfolio_value"}

    rows = []
    for key, value in metrics.items():
        label = key.replace("_", " ").title()
        if key in percent_fields:
            rendered = f"{value:.2%}"
        elif key in currency_fields:
            rendered = f"${value:,.2f}"
        elif key == "daily_sharpe":
            rendered = "nan" if pd.isna(value) else f"{value:.2f}"
        elif key in {"rebalance_days", "active_rebalance_days"}:
            rendered = f"{int(value):,}"
        else:
            rendered = f"{value:,.4f}"
        rows.append(f"{label}: {rendered}")
    return "\n".join(rows)


def save_outputs(
    output_dir: str | Path,
    comparison_curves: pd.DataFrame,
    metrics: pd.Series,
    rebalances: pd.DataFrame,
    best_reserve: str,
    method_comparison: pd.DataFrame | None = None,
    daily_reserve_yields: pd.DataFrame | None = None,
    forecast_error: pd.DataFrame | None = None,
    forecast_error_timeseries: pd.DataFrame | None = None,
    cap_sensitivity: pd.DataFrame | None = None,
    zero_slippage_addendum: pd.DataFrame | None = None,
) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    comparison_curves.to_csv(path / "equity_curve.csv")
    metrics.to_frame().to_csv(path / "summary_metrics.csv")
    rebalances.to_csv(path / "rebalances.csv", index=False)
    if method_comparison is not None:
        method_comparison.to_csv(path / "method_comparison.csv", index=False)
        save_method_comparison_chart(method_comparison, path / "method_comparison.png")
    if daily_reserve_yields is not None:
        daily_reserve_yields.to_csv(path / "daily_yield_by_reserve.csv", index=False)
        save_daily_reserve_yield_chart(daily_reserve_yields, path / "daily_yield_by_reserve.png")
    if forecast_error is not None:
        forecast_error.to_csv(path / "forecast_error_by_reserve.csv", index=False)
        if forecast_error_timeseries is not None:
            forecast_error_timeseries.to_csv(path / "forecast_error_timeseries.csv", index=False)
        save_forecast_error_chart(
            forecast_error,
            path / "forecast_error_by_reserve.png",
            forecast_error_timeseries=forecast_error_timeseries,
        )
    if cap_sensitivity is not None:
        cap_sensitivity.to_csv(path / "cap_sensitivity.csv", index=False)
        save_cap_sensitivity_chart(cap_sensitivity, path / "cap_sensitivity.png")
    if zero_slippage_addendum is not None:
        zero_slippage_addendum.to_csv(path / "zero_slippage_addendum.csv", index=False)
        save_zero_slippage_addendum_chart(zero_slippage_addendum, path / "zero_slippage_addendum.png")
    allocation_summary = build_allocation_summary(rebalances)
    if not allocation_summary.empty:
        allocation_summary.to_csv(path / "allocation_summary.csv", index=False)
    turnover_timeseries = build_turnover_timeseries(rebalances)
    if not turnover_timeseries.empty:
        turnover_timeseries.to_csv(path / "turnover_timeseries.csv", index=False)
    (path / "best_single_reserve.txt").write_text(f"{best_reserve}\n", encoding="utf-8")
    save_performance_chart(comparison_curves, path / "performance_chart.png", best_reserve)
    save_allocation_chart(rebalances, path / "allocation_weights.png")
    save_weight_heatmap(rebalances, path / "weights_heatmap.png")
    save_turnover_timeseries_chart(rebalances, path / "turnover_timeseries.png")
    save_tear_sheet(comparison_curves, metrics, rebalances, path / "tear_sheet.png", best_reserve)


def save_performance_chart(comparison_curves: pd.DataFrame, path: str | Path, best_reserve: str) -> None:
    cumulative = comparison_curves / comparison_curves.iloc[0] - 1.0
    reserve_columns = [
        column
        for column in cumulative.columns
        if column.startswith("reserve_") and column.endswith("_value")
    ]
    reserve_colors = {
        "USDC": "#64748b",
        "PYUSD": "#0ea5e9",
        "USDG": "#22c55e",
        "CASH": "#a855f7",
        "USDS": "#f97316",
        "USD1": "#ef4444",
    }
    labels = {
        "strategy_value": "Bayesian no-trade credible-yield",
        "risk_adjusted_momentum_value": "Risk-adjusted momentum",
        "equal_weight_value": "Equal weight",
    }
    if not reserve_columns:
        labels["best_single_value"] = f"Best single ({best_reserve}, hindsight oracle)"

    fig, ax = plt.subplots(figsize=(11, 6))
    plotted_columns = []
    best_reserve_column = f"reserve_{best_reserve}_value"
    for column in reserve_columns:
        reserve = column.removeprefix("reserve_").removesuffix("_value")
        is_best = column == best_reserve_column
        ax.plot(
            cumulative.index,
            cumulative[column] * 100.0,
            label=f"{reserve}{' (best single)' if is_best else ''}",
            linewidth=2.0 if is_best else 1.2,
            linestyle="-" if is_best else "--",
            alpha=0.80 if is_best else 0.52,
            color=reserve_colors.get(reserve),
            zorder=2 if is_best else 1,
        )
        if is_best:
            plotted_columns.append(column)

    for column, label in labels.items():
        if column in cumulative.columns:
            ax.plot(cumulative.index, cumulative[column] * 100.0, label=label, linewidth=2.4, zorder=3)
            plotted_columns.append(column)

    for column in plotted_columns:
        final_value = cumulative[column].iloc[-1] * 100.0
        ax.annotate(
            f"{final_value:.2f}%",
            xy=(cumulative.index[-1], final_value),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )

    ax.set_title("Cumulative Net Yield: Allocator, Baselines, and Reserve Histories")
    ax.set_ylabel("Cumulative yield (%)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_daily_reserve_yield_chart(daily_reserve_yields: pd.DataFrame, path: str | Path) -> None:
    if daily_reserve_yields.empty:
        return

    yields = daily_reserve_yields.copy()
    yields["timestamp"] = pd.to_datetime(yields["timestamp"], utc=True)
    yields = yields.set_index("timestamp").sort_index()

    reserve_colors = {
        "USDC": "#64748b",
        "PYUSD": "#0ea5e9",
        "USDG": "#22c55e",
        "CASH": "#a855f7",
        "USDS": "#f97316",
        "USD1": "#ef4444",
    }

    fig, ax = plt.subplots(figsize=(11, 5.4))
    for reserve in yields.columns:
        ax.plot(
            yields.index,
            yields[reserve] * 10_000.0,
            label=reserve,
            linewidth=1.35,
            alpha=0.88,
            color=reserve_colors.get(reserve),
        )

    ax.set_title("Daily Yield by Reserve")
    ax.set_ylabel("Daily yield (bps)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=6, fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_allocation_chart(rebalances: pd.DataFrame, path: str | Path) -> None:
    weight_columns = [column for column in rebalances.columns if column.startswith("weight_")]
    if not weight_columns:
        return

    weights = rebalances.loc[:, ["timestamp", *weight_columns]].copy()
    weights["timestamp"] = pd.to_datetime(weights["timestamp"], utc=True)
    weights = weights.set_index("timestamp")
    weights = weights.rename(columns={column: column.removeprefix("weight_") for column in weight_columns})

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.stackplot(weights.index, [weights[column] * 100.0 for column in weights.columns], labels=weights.columns)
    ax.set_title("Daily Strategy Allocation Weights")
    ax.set_ylabel("Weight (%)")
    ax.set_xlabel("Date")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_weight_heatmap(rebalances: pd.DataFrame, path: str | Path) -> None:
    weights = _weight_matrix(rebalances)
    if weights.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 4.8))
    image = ax.imshow(weights.T.values * 100.0, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title("Daily Reserve Weight Heatmap")
    ax.set_ylabel("Reserve")
    ax.set_yticks(np.arange(len(weights.columns)))
    ax.set_yticklabels(weights.columns)

    tick_positions = np.linspace(0, len(weights.index) - 1, num=min(6, len(weights.index)), dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([weights.index[pos].strftime("%Y-%m-%d") for pos in tick_positions], rotation=30, ha="right")
    ax.set_xlabel("Rebalance date")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Weight (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_turnover_timeseries_chart(rebalances: pd.DataFrame, path: str | Path) -> None:
    turnover = build_turnover_timeseries(rebalances)
    if turnover.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.bar(
        turnover["timestamp"],
        turnover["turnover"] * 100.0,
        width=0.85,
        color="#d97706",
        alpha=0.78,
        label="Daily one-way turnover",
    )
    ax.set_title("Daily One-Way Turnover")
    ax.set_ylabel("Daily turnover (%)")
    ax.set_xlabel("Rebalance date")
    ax.grid(True, axis="y", alpha=0.25)

    cumulative_ax = ax.twinx()
    cumulative_ax.plot(
        turnover["timestamp"],
        turnover["cumulative_turnover"] * 100.0,
        color="#2563eb",
        linewidth=2.0,
        label="Cumulative one-way turnover",
    )
    cumulative_ax.set_ylabel("Cumulative turnover (%)")

    handles, labels = ax.get_legend_handles_labels()
    cumulative_handles, cumulative_labels = cumulative_ax.get_legend_handles_labels()
    ax.legend(handles + cumulative_handles, labels + cumulative_labels, loc="upper left", fontsize=8)

    final_turnover = turnover["cumulative_turnover"].iloc[-1] * 100.0
    cumulative_ax.annotate(
        f"{final_turnover:.1f}%",
        xy=(turnover["timestamp"].iloc[-1], final_turnover),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color="#2563eb",
    )

    note = (
        "Execution caveat: 1-3 bps is a day-to-day modeling assumption for ordinary rebalances.\n"
        "Majority liquidations or exits from smaller-NAV/thinner-liquidity reserves can face "
        "capacity constraints and much higher slippage."
    )
    fig.text(
        0.5,
        0.02,
        note,
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.95},
    )

    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0.18, 1, 1])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_method_comparison_chart(method_comparison: pd.DataFrame, path: str | Path) -> None:
    if method_comparison.empty:
        return

    methods = method_comparison.copy()
    display_names = {
        "bayesian_no_trade_credible_yield": "Bayesian no-trade",
        "highest_recent_apr": "Highest recent APR",
        "ewma_risk_turnover": "EWMA risk+turnover",
        "independent_bayesian_risk_turnover": "Bayes APR gate",
        "bayesian_no_risk_aversion": "Bayes no risk aversion",
        "bayesian_forecast_only_capped": "Bayes forecast only",
        "bayesian_forecast_plus_risk": "Bayes forecast+risk",
        "risk_adjusted_momentum": "Risk momentum",
        "equal_weight": "Equal weight",
    }
    methods["label"] = methods["method"].map(display_names).fillna(methods["method"])
    methods = methods.sort_values("cumulative_yield_net", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    y = np.arange(len(methods))

    axes[0].barh(y, methods["cumulative_yield_net"] * 100.0, color="#2d6cdf")
    axes[0].set_title("Net cumulative yield")
    axes[0].set_xlabel("Yield (%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods["label"])

    axes[1].barh(y, methods["total_turnover"] * 100.0, color="#d97706")
    axes[1].set_title("Total turnover")
    axes[1].set_xlabel("Turnover (%)")

    axes[2].barh(y, methods["slippage_cost_total"] / 1_000.0, color="#64748b")
    axes[2].set_title("Slippage paid")
    axes[2].set_xlabel("$ thousands")

    for ax in axes:
        ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Method Ablation: Return, Turnover, and Trading Cost", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_forecast_error_chart(
    forecast_error: pd.DataFrame,
    path: str | Path,
    forecast_error_timeseries: pd.DataFrame | None = None,
) -> None:
    if forecast_error.empty:
        return

    errors = forecast_error.sort_values("forecast_rmse", ascending=True)

    has_timeseries = forecast_error_timeseries is not None and not forecast_error_timeseries.empty
    if has_timeseries:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8.6), gridspec_kw={"height_ratios": [1.35, 1.0]})
        ts_ax, summary_ax = axes
        series = forecast_error_timeseries.copy()
        series["timestamp"] = pd.to_datetime(series["timestamp"], utc=True)
        pivot = series.pivot(index="timestamp", columns="reserve", values="error").sort_index()
        reserve_colors = {
            "USDC": "#64748b",
            "PYUSD": "#0ea5e9",
            "USDG": "#22c55e",
            "CASH": "#a855f7",
            "USDS": "#f97316",
            "USD1": "#ef4444",
        }
        for reserve in pivot.columns:
            ts_ax.plot(
                pivot.index,
                pivot[reserve] * 100.0,
                label=reserve,
                linewidth=1.3,
                alpha=0.86,
                color=reserve_colors.get(reserve),
            )
        ts_ax.axhline(0.0, color="#0f172a", linewidth=0.8)
        ts_ax.set_title("Next-Day APR Forecast Error Over Time")
        ts_ax.set_ylabel("Realized - forecast APR (pp)")
        ts_ax.grid(True, alpha=0.25)
        ts_ax.legend(ncol=6, fontsize=8, loc="upper left")
        fig.autofmt_xdate()
    else:
        fig, summary_ax = plt.subplots(figsize=(10, 5.5))

    summary_ax.barh(errors["reserve"], errors["forecast_rmse"] * 100.0, color="#0f766e", label="RMSE")
    summary_ax.scatter(errors["forecast_mae"] * 100.0, errors["reserve"], color="#f97316", label="MAE", zorder=3)
    summary_ax.axvline(0, color="black", linewidth=0.8)
    summary_ax.set_title("Forecast Error Summary by Reserve")
    summary_ax.set_xlabel("APR error (percentage points)")
    summary_ax.set_ylabel("Reserve")
    summary_ax.grid(True, axis="x", alpha=0.25)
    summary_ax.legend()

    if has_timeseries:
        fig.suptitle("Forecast Diagnostics: Time Series and Reserve Summary", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_cap_sensitivity_chart(cap_sensitivity: pd.DataFrame, path: str | Path) -> None:
    if cap_sensitivity.empty:
        return

    caps = cap_sensitivity.sort_values("max_weight")
    labels = [f"{cap:.0%}" for cap in caps["max_weight"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    axes[0].plot(labels, caps["cumulative_yield_net"] * 100.0, marker="o", linewidth=2)
    axes[0].set_title("Net cumulative yield")
    axes[0].set_ylabel("Yield (%)")

    axes[1].plot(labels, caps["total_turnover"] * 100.0, marker="o", linewidth=2, color="#d97706")
    axes[1].set_title("Total turnover")
    axes[1].set_ylabel("Turnover (%)")

    axes[2].plot(labels, caps["effective_number_reserves"], marker="o", linewidth=2, color="#0f766e")
    axes[2].set_title("Effective number of reserves")
    axes[2].set_ylabel("1 / sum(avg weight^2)")

    for ax in axes:
        ax.set_xlabel("Max reserve weight")
        ax.grid(True, alpha=0.25)

    fig.suptitle("Additional Direction: Concentration Cap Sensitivity", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_zero_slippage_addendum_chart(zero_slippage_addendum: pd.DataFrame, path: str | Path) -> None:
    if zero_slippage_addendum.empty:
        return

    rows = zero_slippage_addendum.copy()
    display_names = {
        "selected_actual_slippage": "Selected, 1-3 bps",
        "selected_zero_execution": "Selected, 0 bps exec",
        "zero_slippage_allocator": "Zero-slip allocator",
        "frictionless_optimizer": "Frictionless optimizer",
        "apr_chaser_zero_slippage": "APR chaser, 0 bps",
    }
    rows["label"] = rows["method"].map(display_names).fillna(rows["method"])

    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    axes[0].barh(y, rows["cumulative_yield_net"] * 100.0, color="#2d6cdf")
    axes[0].set_title("Net cumulative yield")
    axes[0].set_xlabel("Yield (%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(rows["label"])
    for idx, value in enumerate(rows["cumulative_yield_net"] * 100.0):
        axes[0].annotate(f"{value:.2f}%", xy=(value, idx), xytext=(4, 0), textcoords="offset points", va="center")

    axes[1].barh(y, rows["total_turnover"] * 100.0, color="#d97706")
    axes[1].set_title("Total turnover")
    axes[1].set_xlabel("Turnover (%)")
    for idx, value in enumerate(rows["total_turnover"] * 100.0):
        axes[1].annotate(f"{value:.0f}%", xy=(value, idx), xytext=(4, 0), textcoords="offset points", va="center")

    for ax in axes:
        ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Zero-Slippage Addendum: Return vs Trading Activity", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_tear_sheet(
    comparison_curves: pd.DataFrame,
    metrics: pd.Series,
    rebalances: pd.DataFrame,
    path: str | Path,
    best_reserve: str,
) -> None:
    cumulative = comparison_curves / comparison_curves.iloc[0] - 1.0
    weights = _weight_matrix(rebalances)

    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], width_ratios=[1.4, 1.0])
    ax_curve = fig.add_subplot(grid[0, 0])
    ax_heatmap = fig.add_subplot(grid[1, 0])
    ax_metrics = fig.add_subplot(grid[:, 1])

    curve_labels = {
        "strategy_value": "Optimizer",
        "risk_adjusted_momentum_value": "Risk momentum",
        "equal_weight_value": "Equal weight",
        "best_single_value": f"{best_reserve} oracle",
    }
    for column, label in curve_labels.items():
        if column in cumulative.columns:
            ax_curve.plot(cumulative.index, cumulative[column] * 100.0, label=label, linewidth=2)
    ax_curve.set_title("Cumulative net yield")
    ax_curve.set_ylabel("Yield (%)")
    ax_curve.grid(True, alpha=0.25)
    ax_curve.legend(fontsize=8)

    if not weights.empty:
        heatmap = ax_heatmap.imshow(weights.T.values * 100.0, aspect="auto", interpolation="nearest", cmap="viridis")
        ax_heatmap.set_title("Daily reserve weights")
        ax_heatmap.set_yticks(np.arange(len(weights.columns)))
        ax_heatmap.set_yticklabels(weights.columns)
        tick_positions = np.linspace(0, len(weights.index) - 1, num=min(5, len(weights.index)), dtype=int)
        ax_heatmap.set_xticks(tick_positions)
        ax_heatmap.set_xticklabels([weights.index[pos].strftime("%Y-%m-%d") for pos in tick_positions], rotation=25, ha="right")
        fig.colorbar(heatmap, ax=ax_heatmap, fraction=0.046, pad=0.04, label="Weight (%)")

    ax_metrics.axis("off")
    metric_lines = [
        ("Net cumulative yield", f"{metrics['cumulative_yield_net']:.2%}"),
        ("Gross cumulative yield", f"{metrics.get('gross_cumulative_yield', np.nan):.2%}"),
        ("Annualized yield", f"{metrics['annualized_yield_net']:.2%}"),
        ("Daily Sharpe", f"{metrics['daily_sharpe']:.2f}"),
        ("Max drawdown vs equal", f"{metrics['max_drawdown_vs_equal']:.3%}"),
        ("Total turnover", f"{metrics['total_turnover']:.2%}"),
        ("Active rebalance days", f"{int(metrics['active_rebalance_days'])}"),
        ("Slippage paid", f"${metrics['slippage_cost_total']:,.0f}"),
    ]
    table = ax_metrics.table(
        cellText=metric_lines,
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)
    ax_metrics.set_title("Tear sheet metrics", pad=20)

    fig.suptitle("Stablecoin Yield Allocator Tear Sheet", fontsize=16, y=0.98)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_allocation_summary(rebalances: pd.DataFrame) -> pd.DataFrame:
    weights = _weight_matrix(rebalances)
    if weights.empty:
        return pd.DataFrame()

    summary = pd.DataFrame(
        {
            "reserve": weights.columns,
            "average_weight": weights.mean().to_numpy(),
            "max_weight": weights.max().to_numpy(),
            "days_above_25pct": (weights > 0.25).sum().to_numpy(),
        }
    )
    return summary.sort_values("average_weight", ascending=False)


def build_turnover_timeseries(rebalances: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"timestamp", "turnover"}
    if rebalances.empty or not required_columns.issubset(rebalances.columns):
        return pd.DataFrame(columns=["timestamp", "turnover", "cumulative_turnover"])

    turnover = rebalances.loc[:, ["timestamp", "turnover"]].copy()
    turnover["timestamp"] = pd.to_datetime(turnover["timestamp"], utc=True)
    turnover = turnover.sort_values("timestamp").reset_index(drop=True)
    turnover["cumulative_turnover"] = turnover["turnover"].cumsum()
    return turnover


def _weight_matrix(rebalances: pd.DataFrame) -> pd.DataFrame:
    weight_columns = [column for column in rebalances.columns if column.startswith("weight_")]
    if not weight_columns:
        return pd.DataFrame()

    weights = rebalances.loc[:, ["timestamp", *weight_columns]].copy()
    weights["timestamp"] = pd.to_datetime(weights["timestamp"], utc=True)
    weights = weights.set_index("timestamp")
    return weights.rename(columns={column: column.removeprefix("weight_") for column in weight_columns})


def _elapsed_days(index: pd.Index) -> float:
    if len(index) < 2:
        return 1.0 / 24.0
    elapsed = (index[-1] - index[0]) + pd.Timedelta(hours=1)
    return max(elapsed / pd.Timedelta(days=1), 1.0 / 24.0)


def _annualized_return(total_return_multiple: float, days: float) -> float:
    return float(total_return_multiple ** (365.0 / days) - 1.0)


def _sharpe(daily_returns: pd.Series) -> float:
    if daily_returns.empty:
        return float("nan")
    volatility = float(daily_returns.std(ddof=1))
    if volatility == 0.0 or np.isclose(volatility, 0.0):
        return float("nan")
    return float(daily_returns.mean() / volatility * np.sqrt(365.0))
