from __future__ import annotations

from dataclasses import dataclass
import inspect

import numpy as np
import pandas as pd

from allocator.strategy import equal_weights


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000_000.0
    slippage_bps_min: float = 1.0
    slippage_bps_max: float = 3.0
    seed: int = 42
    periods_per_year: int = 365 * 24


@dataclass(frozen=True)
class BacktestResult:
    hourly_curve: pd.DataFrame
    rebalances: pd.DataFrame
    final_weights: pd.Series


def run_strategy_backtest(
    hourly_apr: pd.DataFrame,
    strategy,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Simulate hourly accrual with daily strategy rebalances and seeded slippage."""
    cfg = config or BacktestConfig()
    _validate_apr_matrix(hourly_apr)

    rng = np.random.default_rng(cfg.seed)
    columns = hourly_apr.columns
    positions = pd.Series(cfg.initial_capital / len(columns), index=columns, dtype=float)
    curve_records: list[dict[str, float | pd.Timestamp]] = []
    rebalance_records: list[dict[str, float | pd.Timestamp]] = []
    last_rebalance_day = None

    for idx, (timestamp, apr_row) in enumerate(hourly_apr.iterrows()):
        rebalance_day = timestamp.date()
        if rebalance_day != last_rebalance_day:
            history = hourly_apr.iloc[:idx]
            value_before = float(positions.sum())
            current_weights = positions / value_before
            target_weights = _normalize_weights(_allocate(strategy, history, current_weights), columns)
            turnover = _turnover(current_weights, target_weights)
            slippage_bps = float(rng.uniform(cfg.slippage_bps_min, cfg.slippage_bps_max)) if turnover > 0 else 0.0
            slippage_cost = value_before * turnover * (slippage_bps / 10_000.0)
            value_after = value_before - slippage_cost
            positions = target_weights * value_after

            record: dict[str, float | pd.Timestamp] = {
                "timestamp": timestamp,
                "portfolio_value_before_slippage": value_before,
                "portfolio_value_after_slippage": value_after,
                "turnover": turnover,
                "slippage_bps": slippage_bps,
                "slippage_cost": slippage_cost,
            }
            record.update({f"weight_{asset}": float(target_weights[asset]) for asset in columns})
            rebalance_records.append(record)
            last_rebalance_day = rebalance_day

        hourly_returns = apr_row.astype(float) / cfg.periods_per_year
        positions = positions * (1.0 + hourly_returns)
        portfolio_value = float(positions.sum())

        curve_records.append(
            {
                "timestamp": timestamp,
                "strategy_value": portfolio_value,
                "strategy_cumulative_yield": portfolio_value / cfg.initial_capital - 1.0,
            }
        )

    hourly_curve = pd.DataFrame(curve_records).set_index("timestamp")
    rebalances = pd.DataFrame(rebalance_records)
    final_weights = positions / float(positions.sum())
    return BacktestResult(hourly_curve=hourly_curve, rebalances=rebalances, final_weights=final_weights)


def run_fixed_weight_backtest(
    hourly_apr: pd.DataFrame,
    weights: pd.Series,
    initial_capital: float = 10_000_000.0,
    rebalance_daily: bool = True,
    value_column: str = "value",
) -> pd.DataFrame:
    """Simulate a deterministic benchmark without slippage."""
    _validate_apr_matrix(hourly_apr)
    target_weights = _normalize_weights(weights, hourly_apr.columns)
    positions = target_weights * initial_capital
    records: list[dict[str, float | pd.Timestamp]] = []
    last_rebalance_day = None

    for timestamp, apr_row in hourly_apr.iterrows():
        rebalance_day = timestamp.date()
        if rebalance_daily and rebalance_day != last_rebalance_day:
            positions = target_weights * float(positions.sum())
            last_rebalance_day = rebalance_day

        hourly_returns = apr_row.astype(float) / (365 * 24)
        positions = positions * (1.0 + hourly_returns)
        value = float(positions.sum())
        records.append(
            {
                "timestamp": timestamp,
                value_column: value,
                f"{value_column}_cumulative_yield": value / initial_capital - 1.0,
            }
        )

    return pd.DataFrame(records).set_index("timestamp")


def _turnover(current_weights: pd.Series, target_weights: pd.Series) -> float:
    aligned_current, aligned_target = current_weights.align(target_weights, fill_value=0.0)
    return float(0.5 * np.abs(aligned_target - aligned_current).sum())


def _allocate(strategy, history: pd.DataFrame, current_weights: pd.Series) -> pd.Series:
    parameters = inspect.signature(strategy.allocate).parameters
    if "current_weights" in parameters:
        return strategy.allocate(history, current_weights=current_weights)
    return strategy.allocate(history)


def _normalize_weights(weights: pd.Series, columns: pd.Index) -> pd.Series:
    normalized = weights.reindex(columns).fillna(0.0).astype(float).clip(lower=0.0)
    total = float(normalized.sum())
    if total <= 0.0:
        normalized = equal_weights(columns)
    else:
        normalized = normalized / total
    return normalized


def _validate_apr_matrix(hourly_apr: pd.DataFrame) -> None:
    if hourly_apr.empty:
        raise ValueError("hourly_apr must not be empty")
    if hourly_apr.isna().any().any():
        raise ValueError("hourly_apr must not contain null values")
    if len(hourly_apr.columns) == 0:
        raise ValueError("hourly_apr must include at least one reserve")
