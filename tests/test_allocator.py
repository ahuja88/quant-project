from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from allocator.backtest import BacktestConfig, _turnover, run_strategy_backtest
from allocator.data import RESERVES, load_hourly_apr
from allocator.diagnostics import (
    build_event_window_signal_audit,
    build_one_day_nav_shock_stress,
    build_wrong_way_apr_vol_audit,
    compute_prior_rolling_apr_volatility,
)
from allocator.reporting import build_turnover_timeseries, summarize_performance
from allocator.strategy import (
    BayesianAPRForecast,
    BayesianKalmanAPRForecaster,
    EWMATurnoverAwareOptimizerStrategy,
    HighestRecentAPRStrategy,
    RiskAdjustedMomentumStrategy,
    TurnoverAwareOptimizerStrategy,
    cap_weights,
)


def make_apr_frame(hours: int = 72, apr: float = 0.05) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(apr, index=index, columns=RESERVES)


class StaticBayesForecaster:
    def __init__(self, mean: pd.Series, state_variance: pd.Series):
        self.mean = mean
        self.state_variance = state_variance

    def forecast(self, history: pd.DataFrame) -> BayesianAPRForecast:
        return BayesianAPRForecast(
            mean=self.mean.reindex(history.columns),
            state_variance=self.state_variance.reindex(history.columns),
            predictive_variance=self.state_variance.reindex(history.columns),
        )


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


def test_bayesian_kalman_forecaster_outputs_aligned_uncertainty():
    hourly_apr = make_apr_frame(hours=48, apr=0.05)
    hourly_apr["CASH"] = np.linspace(0.04, 0.12, len(hourly_apr))
    forecaster = BayesianKalmanAPRForecaster(lookback_hours=24)

    forecast = forecaster.forecast(hourly_apr)

    assert list(forecast.mean.index) == list(hourly_apr.columns)
    assert list(forecast.state_variance.index) == list(hourly_apr.columns)
    assert list(forecast.predictive_variance.index) == list(hourly_apr.columns)
    assert np.isfinite(forecast.mean).all()
    assert (forecast.state_variance > 0).all()
    assert (forecast.predictive_variance >= forecast.state_variance).all()


def test_bayesian_kalman_forecaster_uses_default_when_pooled_history_is_missing():
    history = make_apr_frame(hours=3).astype(float)
    history.loc[:, :] = np.nan

    forecast = BayesianKalmanAPRForecaster().forecast(history)

    assert (forecast.mean == 0.0).all()
    assert (forecast.state_variance == 1.0).all()
    assert (forecast.predictive_variance == 1.0).all()


def test_turnover_aware_optimizer_forecast_uses_bayesian_forecaster():
    hourly_apr = make_apr_frame(hours=48, apr=0.05)
    hourly_apr["USD1"] = np.linspace(0.08, 0.16, len(hourly_apr))
    forecaster = BayesianKalmanAPRForecaster(lookback_hours=12)
    strategy = TurnoverAwareOptimizerStrategy(forecaster=forecaster)

    forecast = strategy.forecast_apr(hourly_apr)

    pd.testing.assert_series_equal(forecast, forecaster.forecast(hourly_apr).mean)


def test_turnover_aware_optimizer_penalizes_posterior_uncertainty():
    columns = pd.Index(["steady", "uncertain"])
    history = pd.DataFrame(0.05, index=pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC"), columns=columns)
    current_weights = pd.Series({"steady": 1.0, "uncertain": 0.0})
    forecaster = StaticBayesForecaster(
        mean=pd.Series({"steady": 0.10, "uncertain": 0.11}),
        state_variance=pd.Series({"steady": 1e-10, "uncertain": 1.0}),
    )

    mean_only = TurnoverAwareOptimizerStrategy(
        min_history_hours=1,
        forecaster=forecaster,
        risk_aversion=0.0,
        credible_bound_z=0.0,
        turnover_penalty_apr=0.0,
        rebalance_threshold_multiplier=0.0,
        estimated_slippage_bps=0.0,
        minimum_trade_turnover=0.0,
        max_weight=1.0,
    )
    uncertainty_aware = TurnoverAwareOptimizerStrategy(
        min_history_hours=1,
        forecaster=forecaster,
        risk_aversion=0.0,
        credible_bound_z=1.645,
        turnover_penalty_apr=0.0,
        rebalance_threshold_multiplier=0.0,
        estimated_slippage_bps=0.0,
        minimum_trade_turnover=0.0,
        max_weight=1.0,
    )

    mean_only_weights = mean_only.allocate(history, current_weights=current_weights)
    uncertainty_aware_weights = uncertainty_aware.allocate(history, current_weights=current_weights)

    assert mean_only_weights["uncertain"] > 0.99
    assert uncertainty_aware_weights["steady"] > 0.99


def test_optimizer_fallback_penalizes_posterior_uncertainty(monkeypatch):
    columns = pd.Index(["steady", "uncertain"])
    history = pd.DataFrame(0.05, index=pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC"), columns=columns)
    forecaster = StaticBayesForecaster(
        mean=pd.Series({"steady": 0.11, "uncertain": 0.20}),
        state_variance=pd.Series({"steady": 1e-10, "uncertain": 4.0}),
    )

    monkeypatch.setattr(TurnoverAwareOptimizerStrategy, "_solve_socp", lambda self, *args: None)

    strategy = TurnoverAwareOptimizerStrategy(
        min_history_hours=1,
        forecaster=forecaster,
        credible_bound_z=1.645,
        estimated_slippage_bps=0.0,
        minimum_trade_turnover=0.0,
        max_weight=1.0,
    )

    weights = strategy.allocate(history)

    assert weights["steady"] > 0.99
    assert weights["uncertain"] == pytest.approx(0.0)


def test_utility_gate_rejects_positive_apr_edge_with_negative_utility_gain():
    columns = pd.Index(["risky", "steady"])
    strategy = TurnoverAwareOptimizerStrategy(
        risk_aversion=0.20,
        credible_bound_z=0.0,
        estimated_slippage_bps=0.0,
        rebalance_threshold_multiplier=0.0,
        minimum_trade_turnover=0.0,
    )
    candidate = pd.Series({"risky": 1.0, "steady": 0.0})
    previous = pd.Series({"risky": 0.0, "steady": 1.0})
    forecast = pd.Series({"risky": 0.10, "steady": 0.09})
    covariance = pd.DataFrame([[1.0, 0.0], [0.0, 0.0]], index=columns, columns=columns)
    posterior_variance = pd.Series(0.0, index=columns)

    assert not strategy._rebalance_is_worth_cost(candidate, previous, forecast, covariance, posterior_variance)


def test_utility_gate_accepts_risk_reduction_with_small_negative_apr_edge():
    columns = pd.Index(["risky", "steady"])
    strategy = TurnoverAwareOptimizerStrategy(
        risk_aversion=0.20,
        credible_bound_z=0.0,
        estimated_slippage_bps=0.0,
        rebalance_threshold_multiplier=0.0,
        minimum_trade_turnover=0.0,
    )
    candidate = pd.Series({"risky": 0.0, "steady": 1.0})
    previous = pd.Series({"risky": 1.0, "steady": 0.0})
    forecast = pd.Series({"risky": 0.10, "steady": 0.09})
    covariance = pd.DataFrame([[1.0, 0.0], [0.0, 0.0]], index=columns, columns=columns)
    posterior_variance = pd.Series(0.0, index=columns)

    assert strategy._rebalance_is_worth_cost(candidate, previous, forecast, covariance, posterior_variance)


def test_utility_gate_rejects_utility_gain_below_execution_cost():
    columns = pd.Index(["a", "b"])
    strategy = TurnoverAwareOptimizerStrategy(
        risk_aversion=0.0,
        credible_bound_z=0.0,
        expected_holding_days=7.0,
        estimated_slippage_bps=20.0,
        rebalance_threshold_multiplier=1.0,
        minimum_trade_turnover=0.0,
    )
    candidate = pd.Series({"a": 0.0, "b": 1.0})
    previous = pd.Series({"a": 1.0, "b": 0.0})
    forecast = pd.Series({"a": 0.10, "b": 0.101})
    covariance = pd.DataFrame(0.0, index=columns, columns=columns)
    posterior_variance = pd.Series(0.0, index=columns)

    assert not strategy._rebalance_is_worth_cost(candidate, previous, forecast, covariance, posterior_variance)


def test_utility_gate_includes_soft_turnover_penalty():
    columns = pd.Index(["a", "b"])
    strategy = TurnoverAwareOptimizerStrategy(
        risk_aversion=0.0,
        credible_bound_z=0.0,
        turnover_penalty_apr=0.01,
        expected_holding_days=365.0,
        estimated_slippage_bps=0.0,
        rebalance_threshold_multiplier=0.0,
        minimum_trade_turnover=0.0,
    )
    candidate = pd.Series({"a": 0.0, "b": 1.0})
    previous = pd.Series({"a": 1.0, "b": 0.0})
    forecast = pd.Series({"a": 0.10, "b": 0.115})
    covariance = pd.DataFrame(0.0, index=columns, columns=columns)
    posterior_variance = pd.Series(0.0, index=columns)

    assert not strategy._rebalance_is_worth_cost(candidate, previous, forecast, covariance, posterior_variance)


def test_ewma_optimizer_forecast_matches_weighted_halflife_blend():
    hourly_apr = make_apr_frame(hours=48, apr=0.05)
    hourly_apr["USD1"] = np.linspace(0.08, 0.16, len(hourly_apr))
    strategy = EWMATurnoverAwareOptimizerStrategy(forecast_halflife_hours=(2, 4), forecast_weights=(0.25, 0.75))

    forecast = strategy.optimizer_forecast(hourly_apr)
    expected = (
        0.25 * hourly_apr.ewm(halflife=2, adjust=False).mean().iloc[-1]
        + 0.75 * hourly_apr.ewm(halflife=4, adjust=False).mean().iloc[-1]
    )
    expected.name = None

    pd.testing.assert_series_equal(forecast.mean, expected)
    assert (forecast.state_variance == 0.0).all()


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


def test_highest_recent_apr_preserves_non_string_column_labels():
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    history = pd.DataFrame({1: [0.01, 0.01], 2: [0.05, 0.05]}, index=index)
    strategy = HighestRecentAPRStrategy(lookback_hours=1, min_history_hours=1)

    weights = strategy.allocate(history)

    assert list(weights.index) == [1, 2]
    assert weights[2] == pytest.approx(1.0)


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


def test_turnover_timeseries_sorts_and_accumulates_turnover():
    rebalances = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-01-03", tz="UTC"),
                pd.Timestamp("2026-01-01", tz="UTC"),
                pd.Timestamp("2026-01-02", tz="UTC"),
            ],
            "turnover": [0.30, 0.10, 0.20],
        }
    )

    turnover = build_turnover_timeseries(rebalances)

    assert list(turnover["timestamp"]) == list(pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC"))
    assert list(turnover["cumulative_turnover"]) == pytest.approx([0.10, 0.30, 0.60])


def test_one_day_nav_shock_stress_reports_final_and_average_exposure():
    final_weights = pd.Series({"A": 0.50, "B": 0.50})
    rebalances = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=2, freq="D", tz="UTC"),
            "weight_A": [0.25, 0.75],
            "weight_B": [0.75, 0.25],
        }
    )

    stress = build_one_day_nav_shock_stress(
        final_weights=final_weights,
        rebalances=rebalances,
        initial_capital=100.0,
        final_portfolio_value=120.0,
        nav_shock=0.05,
    )

    assert set(stress["weight_type"]) == {"final", "average"}
    final_a = stress[(stress["reserve"] == "A") & (stress["weight_type"] == "final")].iloc[0]
    assert final_a["loss_dollars"] == pytest.approx(3.0)
    assert final_a["loss_pct_of_cumulative_yield"] == pytest.approx(0.15)


def test_prior_rolling_apr_volatility_excludes_current_timestamp():
    hourly_apr = pd.DataFrame(
        {"A": [0.0, 2.0, 100.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"),
    )

    volatility = compute_prior_rolling_apr_volatility(hourly_apr, lookback_hours=2)

    assert volatility["A"].iloc[2] == pytest.approx(1.0)


def test_event_window_signal_audit_uses_only_prior_model_inputs():
    index = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    hourly_apr = pd.DataFrame({"A": [0.0, 0.0, 1.0], "B": [0.1, 0.1, 0.1]}, index=index)
    rebalances = pd.DataFrame(
        {
            "timestamp": [index[2]],
            "weight_A": [0.0],
            "weight_B": [1.0],
        }
    )
    strategy = TurnoverAwareOptimizerStrategy(
        min_history_hours=1,
        risk_lookback_hours=2,
        credible_bound_z=0.0,
        max_weight=1.0,
    )

    audit = build_event_window_signal_audit(
        hourly_apr,
        rebalances,
        strategy,
        event_windows=(("test", "2026-01-01T00:00:00Z", "2026-01-01T23:00:00Z"),),
    )
    reserve_a = audit[audit["reserve"] == "A"].iloc[0]

    assert reserve_a["prior_apr_instability"] == pytest.approx(0.0)
    assert reserve_a["apr_variance"] == pytest.approx(0.0)


def test_wrong_way_audit_flags_higher_weight_in_high_volatility_periods():
    index = pd.date_range("2026-01-01", periods=16, freq="h", tz="UTC")
    hourly_apr = pd.DataFrame(
        {
            "A": [0.0, 0.0, 0.0, 0.0, 0.20, -0.20, 0.20, -0.20, 0.30, -0.30, 0.30, -0.30, 0.0, 0.0, 0.0, 0.0],
            "B": 0.01,
        },
        index=index,
    )
    rebalances = pd.DataFrame(
        {
            "timestamp": [index[4], index[8], index[12]],
            "weight_A": [0.10, 0.80, 0.90],
            "weight_B": [0.90, 0.20, 0.10],
        }
    )

    audit = build_wrong_way_apr_vol_audit(hourly_apr, rebalances, lookback_hours=4, material_weight_diff=0.05)
    reserve_a = audit[audit["reserve"] == "A"].iloc[0]

    assert reserve_a["average_weight_top_instability_quartile"] > reserve_a[
        "average_weight_bottom_instability_quartile"
    ]
    assert bool(reserve_a["wrong_way_flag"])
