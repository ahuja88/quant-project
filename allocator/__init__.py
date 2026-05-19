"""Stablecoin yield allocator package."""

from allocator.backtest import BacktestConfig, BacktestResult, run_fixed_weight_backtest, run_strategy_backtest
from allocator.data import RESERVES, load_hourly_apr
from allocator.diagnostics import (
    build_one_day_nav_shock_stress,
    build_one_day_nav_shock_stress_from_result,
    build_wrong_way_apr_vol_audit,
)
from allocator.strategy import (
    APRHeuristicGateBayesianStrategy,
    BayesianAPRForecast,
    BayesianKalmanAPRForecaster,
    EWMATurnoverAwareOptimizerStrategy,
    HighestRecentAPRStrategy,
    RiskAdjustedMomentumStrategy,
    TurnoverAwareOptimizerStrategy,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "APRHeuristicGateBayesianStrategy",
    "BayesianAPRForecast",
    "BayesianKalmanAPRForecaster",
    "build_one_day_nav_shock_stress",
    "build_one_day_nav_shock_stress_from_result",
    "build_wrong_way_apr_vol_audit",
    "EWMATurnoverAwareOptimizerStrategy",
    "RESERVES",
    "RiskAdjustedMomentumStrategy",
    "HighestRecentAPRStrategy",
    "TurnoverAwareOptimizerStrategy",
    "load_hourly_apr",
    "run_fixed_weight_backtest",
    "run_strategy_backtest",
]
