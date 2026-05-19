from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "none")
os.environ.setdefault("GLOG_minloglevel", "2")

import pandas as pd

from allocator import (
    APRHeuristicGateBayesianStrategy,
    BacktestConfig,
    EWMATurnoverAwareOptimizerStrategy,
    HighestRecentAPRStrategy,
    RESERVES,
    RiskAdjustedMomentumStrategy,
    TurnoverAwareOptimizerStrategy,
    load_hourly_apr,
)
from allocator.backtest import run_fixed_weight_backtest, run_strategy_backtest
from allocator.diagnostics import (
    build_event_window_signal_audit,
    build_one_day_nav_shock_stress_from_result,
    build_wrong_way_apr_vol_audit,
    save_one_day_nav_shock_chart,
    save_wrong_way_apr_vol_chart,
    save_wrong_way_quartile_weight_chart,
)
from allocator.reporting import (
    build_comparison_curves,
    build_daily_reserve_yields,
    format_metrics,
    save_outputs,
    summarize_performance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stablecoin yield allocator backtest.")
    parser.add_argument("--data-path", default="data/hourly_apr.parquet", help="Path to hourly APR parquet data.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for CSV and chart outputs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for slippage draws.")
    parser.add_argument("--initial-capital", type=float, default=10_000_000.0, help="Initial portfolio value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hourly_apr = load_hourly_apr(args.data_path)
    config = BacktestConfig(initial_capital=args.initial_capital, seed=args.seed)
    strategy = TurnoverAwareOptimizerStrategy()
    no_slippage_config = BacktestConfig(
        initial_capital=args.initial_capital,
        seed=args.seed,
        slippage_bps_min=0.0,
        slippage_bps_max=0.0,
    )

    strategy_result = run_strategy_backtest(hourly_apr, strategy, config)
    gross_strategy_result = run_strategy_backtest(hourly_apr, strategy, no_slippage_config)

    ablation_strategies = {
        "highest_recent_apr": HighestRecentAPRStrategy(),
        "ewma_risk_turnover": EWMATurnoverAwareOptimizerStrategy(),
        "independent_bayesian_risk_turnover": APRHeuristicGateBayesianStrategy(),
        "bayesian_no_risk_aversion": TurnoverAwareOptimizerStrategy(risk_aversion=0.0),
        "bayesian_forecast_only_capped": TurnoverAwareOptimizerStrategy(
            risk_aversion=0.0,
            turnover_penalty_apr=0.0,
            rebalance_threshold_multiplier=0.0,
            max_weight=0.50,
        ),
        "bayesian_forecast_plus_risk": TurnoverAwareOptimizerStrategy(
            risk_aversion=0.05,
            turnover_penalty_apr=0.0,
            rebalance_threshold_multiplier=0.0,
            max_weight=0.50,
        ),
        "risk_adjusted_momentum": RiskAdjustedMomentumStrategy(),
    }
    ablation_results = {
        name: run_strategy_backtest(hourly_apr, ablation_strategy, config)
        for name, ablation_strategy in ablation_strategies.items()
    }

    equal_weights = pd.Series(1.0 / len(RESERVES), index=RESERVES)
    equal_curve = run_fixed_weight_backtest(
        hourly_apr,
        equal_weights,
        initial_capital=args.initial_capital,
        rebalance_daily=True,
        value_column="equal_weight_value",
    )

    single_curves = {
        reserve: run_fixed_weight_backtest(
            hourly_apr,
            pd.Series({reserve: 1.0}),
            initial_capital=args.initial_capital,
            rebalance_daily=False,
            value_column="best_single_value",
        )
        for reserve in RESERVES
    }
    best_reserve = max(single_curves, key=lambda reserve: single_curves[reserve]["best_single_value"].iloc[-1])
    best_single_curve = single_curves[best_reserve]

    risk_momentum_curve = ablation_results["risk_adjusted_momentum"].hourly_curve.rename(
        columns={"strategy_value": "risk_adjusted_momentum_value"}
    )
    reserve_history_curves = {
        f"reserve_{reserve}_value": curve["best_single_value"].rename(f"reserve_{reserve}_value")
        for reserve, curve in single_curves.items()
    }
    comparison_curves = build_comparison_curves(
        strategy_result.hourly_curve,
        equal_curve,
        best_single_curve,
        extra_curves={
            "risk_adjusted_momentum_value": risk_momentum_curve,
            **reserve_history_curves,
        },
    )
    metrics = summarize_performance(
        comparison_curves,
        strategy_result.rebalances,
        args.initial_capital,
        gross_curve=gross_strategy_result.hourly_curve,
    )
    method_comparison = build_method_comparison(
        {"bayesian_no_trade_credible_yield": (strategy_result.hourly_curve, strategy_result.rebalances)}
        | {name: (result.hourly_curve, result.rebalances) for name, result in ablation_results.items()},
        equal_curve,
        best_single_curve,
        args.initial_capital,
    )
    forecast_error_timeseries = build_forecast_error_timeseries(hourly_apr, strategy)
    forecast_error = build_forecast_error_summary(forecast_error_timeseries)
    daily_reserve_yields = build_daily_reserve_yields(hourly_apr, config.periods_per_year)
    cap_sensitivity = build_cap_sensitivity(hourly_apr, config)
    zero_slippage_addendum = build_zero_slippage_addendum(
        hourly_apr,
        config,
        no_slippage_config,
        equal_curve,
        best_single_curve,
        args.initial_capital,
        production_result=strategy_result,
        production_zero_execution_result=gross_strategy_result,
    )
    one_day_nav_stress = build_one_day_nav_shock_stress_from_result(
        strategy_result,
        initial_capital=args.initial_capital,
    )
    wrong_way_apr_vol_audit = build_wrong_way_apr_vol_audit(
        hourly_apr,
        strategy_result.rebalances,
        lookback_hours=strategy.risk_lookback_hours,
    )
    event_window_signal_audit = build_event_window_signal_audit(
        hourly_apr,
        strategy_result.rebalances,
        strategy,
    )
    output_path = Path(args.output_dir)
    save_outputs(
        output_path,
        comparison_curves,
        metrics,
        strategy_result.rebalances,
        best_reserve,
        method_comparison=method_comparison,
        daily_reserve_yields=daily_reserve_yields,
        forecast_error=forecast_error,
        forecast_error_timeseries=forecast_error_timeseries,
        cap_sensitivity=cap_sensitivity,
        zero_slippage_addendum=zero_slippage_addendum,
    )
    one_day_nav_stress.to_csv(output_path / "stress_one_day_nav_shock.csv", index=False)
    save_one_day_nav_shock_chart(one_day_nav_stress, output_path / "stress_one_day_nav_shock.png")
    wrong_way_apr_vol_audit.to_csv(output_path / "wrong_way_apr_vol_audit.csv", index=False)
    event_window_signal_audit.to_csv(output_path / "event_window_signal_audit.csv", index=False)
    save_wrong_way_quartile_weight_chart(
        wrong_way_apr_vol_audit,
        output_path / "wrong_way_apr_vol_quartile_weights.png",
    )
    save_wrong_way_apr_vol_chart(
        hourly_apr,
        strategy_result.rebalances,
        output_path / "wrong_way_apr_vol_audit.png",
        lookback_hours=strategy.risk_lookback_hours,
    )
    print("Stablecoin Yield Allocator Tear Sheet")
    print("=" * 40)
    print(f"Data: {args.data_path}")
    print(f"Period: {hourly_apr.index[0]} to {hourly_apr.index[-1]}")
    print("Selected strategy: Bayesian no-trade credible-yield allocator")
    print(f"Best single reserve in hindsight: {best_reserve}")
    print()
    print(format_metrics(metrics))
    print()
    print("Method comparison")
    print(method_comparison.to_string(index=False, formatters=_method_comparison_formatters()))
    print()
    print("Cap sensitivity")
    print(cap_sensitivity.to_string(index=False, formatters=_cap_sensitivity_formatters()))
    print()
    print("Zero-slippage addendum")
    print(zero_slippage_addendum.to_string(index=False, formatters=_zero_slippage_formatters()))
    print()
    print("One-day NAV stress")
    print(one_day_nav_stress.to_string(index=False, formatters=_one_day_nav_stress_formatters()))
    print()
    print("Wrong-way APR instability audit")
    print(wrong_way_apr_vol_audit.to_string(index=False, formatters=_wrong_way_formatters()))
    print()
    print(f"Outputs written to: {output_path.resolve()}")


def build_method_comparison(
    method_results: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    equal_curve: pd.DataFrame,
    best_single_curve: pd.DataFrame,
    initial_capital: float,
) -> pd.DataFrame:
    rows = [
        {
            "method": "equal_weight",
            "cumulative_yield_net": equal_curve["equal_weight_value"].iloc[-1] / initial_capital - 1.0,
            "annualized_yield_net": _annualized_from_curve(equal_curve["equal_weight_value"], initial_capital),
            "daily_sharpe": _daily_sharpe(equal_curve["equal_weight_value"]),
            "max_drawdown_vs_equal": 0.0,
            "total_turnover": 0.0,
            "average_daily_turnover": 0.0,
            "active_rebalance_days": 0,
            "slippage_cost_total": 0.0,
            "comment": "Naive baseline",
        }
    ]
    for method, (curve, rebalances) in method_results.items():
        curves = build_comparison_curves(curve, equal_curve, best_single_curve)
        metrics = summarize_performance(curves, rebalances, initial_capital)
        rows.append(
            {
                "method": method,
                "cumulative_yield_net": metrics["cumulative_yield_net"],
                "annualized_yield_net": metrics["annualized_yield_net"],
                "daily_sharpe": metrics["daily_sharpe"],
                "max_drawdown_vs_equal": metrics["max_drawdown_vs_equal"],
                "total_turnover": metrics["total_turnover"],
                "average_daily_turnover": metrics["average_daily_turnover"],
                "active_rebalance_days": int(metrics["active_rebalance_days"]),
                "slippage_cost_total": metrics["slippage_cost_total"],
                "comment": _method_comment(method),
            }
        )
    return pd.DataFrame(rows).sort_values("cumulative_yield_net", ascending=False)


def build_forecast_error_timeseries(hourly_apr: pd.DataFrame, strategy: TurnoverAwareOptimizerStrategy) -> pd.DataFrame:
    rows = []
    for idx, timestamp in enumerate(hourly_apr.index):
        if timestamp.hour != 0 or idx < strategy.min_history_hours:
            continue
        realized = hourly_apr.iloc[idx : idx + 24]
        if len(realized) < 24:
            continue
        history = hourly_apr.iloc[:idx]
        forecast = strategy.forecast_apr(history)
        realized_next_day = realized.mean()
        for reserve in hourly_apr.columns:
            rows.append(
                {
                    "timestamp": timestamp,
                    "reserve": reserve,
                    "forecast_apr": forecast[reserve],
                    "realized_next_day_apr": realized_next_day[reserve],
                    "error": realized_next_day[reserve] - forecast[reserve],
                }
            )
    return pd.DataFrame(rows)


def build_forecast_error_summary(forecast_error_timeseries: pd.DataFrame) -> pd.DataFrame:
    if forecast_error_timeseries.empty:
        return pd.DataFrame(columns=["reserve", "forecast_bias", "forecast_mae", "forecast_rmse"])
    return (
        forecast_error_timeseries.groupby("reserve")
        .agg(
            forecast_bias=("error", "mean"),
            forecast_mae=("error", lambda values: values.abs().mean()),
            forecast_rmse=("error", lambda values: (values.pow(2).mean()) ** 0.5),
        )
        .reset_index()
        .sort_values("forecast_rmse")
    )


def build_cap_sensitivity(hourly_apr: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    rows = []
    for max_weight in (0.25, 0.50, 0.75, 1.00):
        strategy = TurnoverAwareOptimizerStrategy(max_weight=max_weight)
        result = run_strategy_backtest(hourly_apr, strategy, config)
        weight_columns = [column for column in result.rebalances.columns if column.startswith("weight_")]
        average_weights = result.rebalances[weight_columns].mean()
        effective_number_reserves = 1.0 / float((average_weights**2).sum())
        rows.append(
            {
                "max_weight": max_weight,
                "cumulative_yield_net": result.hourly_curve["strategy_value"].iloc[-1] / config.initial_capital - 1.0,
                "total_turnover": result.rebalances["turnover"].sum(),
                "slippage_cost_total": result.rebalances["slippage_cost"].sum(),
                "effective_number_reserves": effective_number_reserves,
                "average_cash_weight": average_weights.get("weight_CASH", 0.0),
                "average_usd1_weight": average_weights.get("weight_USD1", 0.0),
            }
        )
    return pd.DataFrame(rows).sort_values("max_weight")


def build_zero_slippage_addendum(
    hourly_apr: pd.DataFrame,
    production_config: BacktestConfig,
    zero_slippage_config: BacktestConfig,
    equal_curve: pd.DataFrame,
    best_single_curve: pd.DataFrame,
    initial_capital: float,
    production_result=None,
    production_zero_execution_result=None,
) -> pd.DataFrame:
    """Compare the selected allocator to intentionally frictionless variants."""
    production_result = production_result or run_strategy_backtest(
        hourly_apr,
        TurnoverAwareOptimizerStrategy(),
        production_config,
    )
    production_zero_execution_result = production_zero_execution_result or run_strategy_backtest(
        hourly_apr,
        TurnoverAwareOptimizerStrategy(),
        zero_slippage_config,
    )
    zero_slippage_allocator_result = run_strategy_backtest(
        hourly_apr,
        TurnoverAwareOptimizerStrategy(estimated_slippage_bps=0.0),
        zero_slippage_config,
    )
    frictionless_optimizer_result = run_strategy_backtest(
        hourly_apr,
        TurnoverAwareOptimizerStrategy(
            estimated_slippage_bps=0.0,
            turnover_penalty_apr=0.0,
            rebalance_threshold_multiplier=0.0,
        ),
        zero_slippage_config,
    )
    apr_chaser_zero_slippage_result = run_strategy_backtest(
        hourly_apr,
        HighestRecentAPRStrategy(),
        zero_slippage_config,
    )

    rows = []
    for method, result, comment in [
        (
            "selected_actual_slippage",
            production_result,
            "Selected allocator with seeded 1-3 bps execution cost",
        ),
        (
            "selected_zero_execution",
            production_zero_execution_result,
            "Same selected allocator, but execution slippage set to zero",
        ),
        (
            "zero_slippage_allocator",
            zero_slippage_allocator_result,
            "Cost gate assumes 0 bps; turnover penalty still regularizes trading",
        ),
        (
            "frictionless_optimizer",
            frictionless_optimizer_result,
            "0 bps execution, no slippage hurdle, no turnover penalty",
        ),
        (
            "apr_chaser_zero_slippage",
            apr_chaser_zero_slippage_result,
            "Highest-recent-APR rule if trading were free",
        ),
    ]:
        curves = build_comparison_curves(result.hourly_curve, equal_curve, best_single_curve)
        metrics = summarize_performance(curves, result.rebalances, initial_capital)
        rows.append(
            {
                "method": method,
                "cumulative_yield_net": metrics["cumulative_yield_net"],
                "annualized_yield_net": metrics["annualized_yield_net"],
                "daily_sharpe": metrics["daily_sharpe"],
                "max_drawdown_vs_equal": metrics["max_drawdown_vs_equal"],
                "total_turnover": metrics["total_turnover"],
                "average_daily_turnover": metrics["average_daily_turnover"],
                "active_rebalance_days": int(metrics["active_rebalance_days"]),
                "slippage_cost_total": metrics["slippage_cost_total"],
                "comment": comment,
            }
        )
    return pd.DataFrame(rows)


def _method_comment(method: str) -> str:
    comments = {
        "bayesian_no_trade_credible_yield": "Bayesian credible-yield allocator with utility no-trade gate",
        "highest_recent_apr": "Naive APR chasing",
        "ewma_risk_turnover": "EWMA forecast with same risk, turnover, and gate controls",
        "independent_bayesian_risk_turnover": "Independent Bayesian optimizer with old APR-edge gate",
        "bayesian_no_risk_aversion": "Bayesian no-trade allocator with APR-process risk aversion set to zero",
        "bayesian_forecast_only_capped": "Bayesian credible-yield forecast with concentration cap",
        "bayesian_forecast_plus_risk": "Bayesian credible-yield forecast plus APR-process covariance penalty",
        "risk_adjusted_momentum": "Simple score-based allocator",
    }
    return comments.get(method, "")


def _annualized_from_curve(curve: pd.Series, initial_capital: float) -> float:
    elapsed = (curve.index[-1] - curve.index[0]) + pd.Timedelta(hours=1)
    days = max(elapsed / pd.Timedelta(days=1), 1.0 / 24.0)
    return float((curve.iloc[-1] / initial_capital) ** (365.0 / days) - 1.0)


def _daily_sharpe(curve: pd.Series) -> float:
    daily_returns = curve.resample("D").last().pct_change().dropna()
    volatility = daily_returns.std(ddof=1)
    if pd.isna(volatility) or volatility == 0:
        return float("nan")
    return float(daily_returns.mean() / volatility * (365.0 ** 0.5))


def _method_comparison_formatters() -> dict[str, object]:
    percent_columns = {
        "cumulative_yield_net",
        "annualized_yield_net",
        "max_drawdown_vs_equal",
        "total_turnover",
        "average_daily_turnover",
    }
    return {
        column: (lambda value: f"{value:.2%}")
        for column in percent_columns
    } | {
        "daily_sharpe": lambda value: f"{value:.2f}",
        "active_rebalance_days": lambda value: f"{int(value)}",
        "slippage_cost_total": lambda value: f"${value:,.2f}",
    }


def _cap_sensitivity_formatters() -> dict[str, object]:
    return {
        "max_weight": lambda value: f"{value:.0%}",
        "cumulative_yield_net": lambda value: f"{value:.2%}",
        "total_turnover": lambda value: f"{value:.2%}",
        "slippage_cost_total": lambda value: f"${value:,.2f}",
        "effective_number_reserves": lambda value: f"{value:.2f}",
        "average_cash_weight": lambda value: f"{value:.2%}",
        "average_usd1_weight": lambda value: f"{value:.2%}",
    }


def _zero_slippage_formatters() -> dict[str, object]:
    return _method_comparison_formatters()


def _one_day_nav_stress_formatters() -> dict[str, object]:
    return {
        "weight": lambda value: f"{value:.2%}",
        "nav_shock": lambda value: f"{value:.2%}",
        "loss_dollars": lambda value: f"${value:,.2f}",
        "loss_pct_of_cumulative_yield": lambda value: f"{value:.2%}",
    }


def _wrong_way_formatters() -> dict[str, object]:
    return {
        "average_weight": lambda value: f"{value:.2%}",
        "max_weight": lambda value: f"{value:.2%}",
        "average_rolling_apr_instability": lambda value: f"{value:.2%}",
        "weight_apr_instability_correlation": lambda value: f"{value:.3f}",
        "average_weight_top_instability_quartile": lambda value: f"{value:.2%}",
        "average_weight_bottom_instability_quartile": lambda value: f"{value:.2%}",
        "top_minus_bottom_quartile_weight": lambda value: f"{value:.2%}",
    }


if __name__ == "__main__":
    main()
