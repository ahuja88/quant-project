"""Stablecoin yield allocator package."""

from allocator.backtest import BacktestConfig, BacktestResult, run_fixed_weight_backtest, run_strategy_backtest
from allocator.data import RESERVES, load_hourly_apr
from allocator.strategy import HighestRecentAPRStrategy, RiskAdjustedMomentumStrategy, TurnoverAwareOptimizerStrategy

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "RESERVES",
    "RiskAdjustedMomentumStrategy",
    "HighestRecentAPRStrategy",
    "TurnoverAwareOptimizerStrategy",
    "load_hourly_apr",
    "run_fixed_weight_backtest",
    "run_strategy_backtest",
]
