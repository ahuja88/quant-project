# Stablecoin Yield Allocator

This repository contains a daily rebalanced allocation strategy for a stablecoin treasury investing across six Kamino Maple reserves: USDC, PYUSD, USDG, CASH, USDS, and USD1.

The allocator forecasts persistent supply APR, penalizes unstable APR behavior, caps single-reserve concentration, and only trades when the expected benefit clears an estimated slippage hurdle.

## Run

```bash
pip install -r requirements.txt
python run_backtest.py
```

The backtest reads `data/hourly_apr.parquet` and writes charts plus CSV outputs to `outputs/`.

## Test

```bash
pytest -q
```

## Repository Layout

- `allocator/data.py` validates and pivots the provided hourly APR data.
- `allocator/strategy.py` contains the allocation strategies and optimizer.
- `allocator/backtest.py` simulates hourly accrual, daily rebalancing, and seeded slippage.
- `allocator/reporting.py` builds metrics, charts, and output files.
- `run_backtest.py` runs the selected strategy, ablations, diagnostics, and report generation.
- `tests/test_allocator.py` covers data validation, weight constraints, slippage accounting, and look-ahead checks.

## Selected Method

At each UTC day boundary, the strategy uses only prior hourly APRs to estimate next-period yield:

```text
forecast_apr = 0.6 * EWMA_24h + 0.3 * EWMA_7d + 0.1 * EWMA_30d
```

It then solves a long-only optimizer:

```text
maximize forecast yield
       - APR volatility penalty
       - turnover penalty
```

Weights sum to 1.0, shorts are disallowed, and each reserve is capped at 50%. Slippage is charged only on moved notional using a seeded 1-3 bps draw.

## Main Outputs

- `outputs/summary_metrics.csv`
- `outputs/equity_curve.csv`
- `outputs/rebalances.csv`
- `outputs/performance_chart.png`
- `outputs/method_comparison.png`
- `outputs/weights_heatmap.png`
- `outputs/tear_sheet.png`

The write-up is in `WRITEUP.md`.
