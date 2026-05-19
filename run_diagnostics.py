from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "none")
os.environ.setdefault("GLOG_minloglevel", "2")

import pandas as pd

from allocator import TurnoverAwareOptimizerStrategy, load_hourly_apr
from allocator.diagnostics import (
    DEFAULT_NAV_SHOCK,
    DEFAULT_RISK_LOOKBACK_HOURS,
    build_event_window_signal_audit,
    build_one_day_nav_shock_stress,
    build_wrong_way_apr_vol_audit,
    extract_weight_matrix,
    save_one_day_nav_shock_chart,
    save_wrong_way_apr_vol_chart,
    save_wrong_way_quartile_weight_chart,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run allocator stress and wrong-way diagnostics from saved artifacts.")
    parser.add_argument("--data-path", default="data/hourly_apr.parquet", help="Path to hourly APR parquet data.")
    parser.add_argument("--output-dir", default="outputs", help="Directory containing backtest artifacts.")
    parser.add_argument("--initial-capital", type=float, default=None, help="Initial capital; inferred when omitted.")
    parser.add_argument("--nav-shock", type=float, default=DEFAULT_NAV_SHOCK, help="Single-reserve NAV shock size.")
    parser.add_argument(
        "--risk-lookback-hours",
        type=int,
        default=DEFAULT_RISK_LOOKBACK_HOURS,
        help="Rolling APR-instability lookback in hours.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    hourly_apr = load_hourly_apr(args.data_path)
    rebalances = pd.read_csv(output_dir / "rebalances.csv")
    metrics = _load_summary_metrics(output_dir / "summary_metrics.csv")

    final_portfolio_value = _final_portfolio_value(metrics, output_dir / "equity_curve.csv")
    initial_capital = args.initial_capital or _infer_initial_capital(metrics, final_portfolio_value)
    final_weights = _saved_final_weights(rebalances)
    strategy = TurnoverAwareOptimizerStrategy(risk_lookback_hours=args.risk_lookback_hours)

    stress = build_one_day_nav_shock_stress(
        final_weights=final_weights,
        rebalances=rebalances,
        initial_capital=initial_capital,
        final_portfolio_value=final_portfolio_value,
        nav_shock=args.nav_shock,
    )
    wrong_way = build_wrong_way_apr_vol_audit(
        hourly_apr,
        rebalances,
        lookback_hours=args.risk_lookback_hours,
    )
    event_window_signal_audit = build_event_window_signal_audit(hourly_apr, rebalances, strategy)
    stress.to_csv(output_dir / "stress_one_day_nav_shock.csv", index=False)
    save_one_day_nav_shock_chart(stress, output_dir / "stress_one_day_nav_shock.png")
    wrong_way.to_csv(output_dir / "wrong_way_apr_vol_audit.csv", index=False)
    event_window_signal_audit.to_csv(output_dir / "event_window_signal_audit.csv", index=False)
    save_wrong_way_quartile_weight_chart(wrong_way, output_dir / "wrong_way_apr_vol_quartile_weights.png")
    save_wrong_way_apr_vol_chart(
        hourly_apr,
        rebalances,
        output_dir / "wrong_way_apr_vol_audit.png",
        lookback_hours=args.risk_lookback_hours,
    )

    print(f"Diagnostics written to: {output_dir.resolve()}")
    print("- stress_one_day_nav_shock.csv")
    print("- stress_one_day_nav_shock.png")
    print("- wrong_way_apr_vol_audit.csv")
    print("- wrong_way_apr_vol_audit.png")
    print("- wrong_way_apr_vol_quartile_weights.png")
    print("- event_window_signal_audit.csv")


def _load_summary_metrics(path: Path) -> pd.Series:
    metrics = pd.read_csv(path, index_col=0)["value"]
    return pd.to_numeric(metrics, errors="coerce")


def _final_portfolio_value(metrics: pd.Series, equity_curve_path: Path) -> float:
    if "final_portfolio_value" in metrics.index and pd.notna(metrics["final_portfolio_value"]):
        return float(metrics["final_portfolio_value"])
    equity_curve = pd.read_csv(equity_curve_path)
    return float(equity_curve["strategy_value"].iloc[-1])


def _infer_initial_capital(metrics: pd.Series, final_portfolio_value: float) -> float:
    if "cumulative_yield_net" not in metrics.index or pd.isna(metrics["cumulative_yield_net"]):
        raise ValueError("initial capital could not be inferred; pass --initial-capital")
    return final_portfolio_value / (1.0 + float(metrics["cumulative_yield_net"]))


def _saved_final_weights(rebalances: pd.DataFrame) -> pd.Series:
    weights = extract_weight_matrix(rebalances)
    if weights.empty:
        raise ValueError("rebalances.csv must include weight_* columns")
    return weights.iloc[-1]


if __name__ == "__main__":
    main()
