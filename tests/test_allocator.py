from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from allocator.backtest import BacktestConfig, _turnover, run_strategy_backtest
from allocator.data import RESERVES, load_hourly_apr
from allocator.reporting import summarize_performance
from allocator.strategy import HighestRecentAPRStrategy, RiskAdjustedMomentumStrategy, TurnoverAwareOptimizerStrategy, cap_weights


def make_apr_frame(hours: int = 72, apr: float = 0.05) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(apr, index=index, columns=RESERVES)


def test_load_hourly_apr_validates_complete_matrix(tmp_path):
    rows = []
    for timestamp in pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"):
        for reserve in RESERVES:
            rows.append({"timestamp": timestamp, "reserve": reserve, "supply_apr": 0.05})
    path = tmp_path / "apr.parquet"
    pd.DataFrame(rows).to_parquet(path)

    loaded = load_hourly_apr(path)

    assert list(loaded.columns) == list(RESERVES)
    assert loaded.shape == (2, len(RESERVES))


def test_load_hourly_apr_rejects_missing_reserve_row(tmp_path):
    rows = []
    for reserve in RESERVES[:-1]:
        rows.append({"timestamp": pd.Timestamp("2026-01-01", tz="UTC"), "reserve": reserve, "supply_apr": 0.05})
    path = tmp_path / "apr.parquet"
    pd.DataFrame(rows).to_parquet(path)

    with pytest.raises(ValueError, match="all six reserves"):
        load_hourly_apr(path)


def test_strategy_outputs_long_only_normalized_weights():
    hourly_apr = make_apr_frame(hours=24 * 20)
    hourly_apr["CASH"] = 0.12
    hourly_apr["PYUSD"] = 0.02
    strategy = RiskAdjustedMomentumStrategy()

    weights = strategy.allocate(hourly_apr)

    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()
    assert weights.max() <= strategy.max_weight + 1e-12


def test_turnover_aware_optimizer_outputs_feasible_weights():
    hourly_apr = make_apr_frame(hours=24 * 20)
    hourly_apr["CASH"] = 0.12
    hourly_apr["USD1"] = 0.10
    strategy = TurnoverAwareOptimizerStrategy()
    current_weights = pd.Series(1.0 / len(RESERVES), index=RESERVES)

    weights = strategy.allocate(hourly_apr, current_weights=current_weights)

    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()
    assert weights.max() <= strategy.max_weight + 1e-12


def test_turnover_aware_optimizer_stays_put_when_expected_aprs_match():
    hourly_apr = make_apr_frame(hours=24 * 20, apr=0.05)
    strategy = TurnoverAwareOptimizerStrategy(max_weight=0.60, turnover_penalty_apr=1.0)
    current_weights = pd.Series(
        {"USDC": 0.50, "PYUSD": 0.20, "USDG": 0.10, "CASH": 0.10, "USDS": 0.05, "USD1": 0.05}
    )

    weights = strategy.allocate(hourly_apr, current_weights=current_weights)

    assert weights["USDC"] == pytest.approx(current_weights["USDC"], abs=1e-3)
    assert np.isclose(weights.sum(), 1.0)


def test_cap_weights_redistributes_excess_weight():
    raw = pd.Series({"a": 0.80, "b": 0.10, "c": 0.10})

    capped = cap_weights(raw, max_weight=0.50)

    assert np.isclose(capped.sum(), 1.0)
    assert capped["a"] == pytest.approx(0.50)
    assert capped.max() <= 0.50 + 1e-12


def test_backtest_passes_only_past_history_to_strategy():
    class RecordingStrategy:
        def __init__(self):
            self.history_max_timestamps = []

        def allocate(self, history):
            self.history_max_timestamps.append(None if history.empty else history.index.max())
            return pd.Series(1.0 / len(RESERVES), index=RESERVES)

    hourly_apr = make_apr_frame(hours=24 * 3)
    strategy = RecordingStrategy()

    result = run_strategy_backtest(hourly_apr, strategy)

    rebalance_times = pd.to_datetime(result.rebalances["timestamp"])
    assert len(rebalance_times) == len(strategy.history_max_timestamps)
    for rebalance_time, history_max in zip(rebalance_times, strategy.history_max_timestamps):
        if history_max is not None:
            assert history_max < rebalance_time


def test_slippage_is_charged_only_on_moved_notional():
    class AllUsdcStrategy:
        def allocate(self, history):
            return pd.Series({"USDC": 1.0})

    hourly_apr = make_apr_frame(hours=2, apr=0.0)
    config = BacktestConfig(initial_capital=600.0, seed=7)

    result = run_strategy_backtest(hourly_apr, AllUsdcStrategy(), config)
    first_rebalance = result.rebalances.iloc[0]

    expected_turnover = 0.5 * (abs(1.0 - 1.0 / 6.0) + 5 * abs(0.0 - 1.0 / 6.0))
    expected_cost = (
        first_rebalance["portfolio_value_before_slippage"]
        * expected_turnover
        * first_rebalance["slippage_bps"]
        / 10_000.0
    )

    assert first_rebalance["turnover"] == pytest.approx(expected_turnover)
    assert first_rebalance["slippage_cost"] == pytest.approx(expected_cost)


def test_turnover_formula_counts_notional_moved_once():
    current = pd.Series({"a": 0.5, "b": 0.5, "c": 0.0})
    target = pd.Series({"a": 0.0, "b": 0.5, "c": 0.5})

    assert _turnover(current, target) == pytest.approx(0.5)


def test_future_apr_spike_does_not_affect_current_rebalance():
    hourly_apr = make_apr_frame(hours=48, apr=0.02)
    hourly_apr.loc[hourly_apr.index >= hourly_apr.index[24], "USD1"] = 0.50
    strategy = HighestRecentAPRStrategy(lookback_hours=1, min_history_hours=1)

    result = run_strategy_backtest(hourly_apr, strategy)
    second_day_rebalance = result.rebalances.iloc[1]

    assert second_day_rebalance["timestamp"] == hourly_apr.index[24]
    assert second_day_rebalance["weight_USD1"] == pytest.approx(0.0)


def test_backtest_rebalances_at_most_once_per_day():
    hourly_apr = make_apr_frame(hours=24 * 5)
    strategy = RiskAdjustedMomentumStrategy()

    result = run_strategy_backtest(hourly_apr, strategy)
    counts = pd.to_datetime(result.rebalances["timestamp"]).dt.date.value_counts()

    assert counts.max() == 1


def test_summary_handles_zero_volatility_daily_returns():
    index = pd.date_range("2026-01-01", periods=24 * 3, freq="h", tz="UTC")
    comparison = pd.DataFrame(
        {
            "strategy_value": 10_000_000.0,
            "equal_weight_value": 10_000_000.0,
            "best_single_value": 10_000_000.0,
        },
        index=index,
    )
    rebalances = pd.DataFrame({"turnover": [0.0], "slippage_cost": [0.0]})

    metrics = summarize_performance(comparison, rebalances, initial_capital=10_000_000.0)

    assert "daily_sharpe" in metrics.index
    assert np.isnan(metrics["daily_sharpe"])
