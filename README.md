# Stablecoin Yield Allocator — Take-Home Challenge

## Context

You are building a yield allocation engine for a DeFi treasury managing stablecoin deposits across multiple lending reserves on [Kamino Finance](https://kamino.finance)'s Maple market on Solana.

The Maple market offers supply-side yield on the following stablecoin reserves:

| Reserve | Description |
|---------|-------------|
| USDC | Circle USD |
| PYUSD | PayPal USD |
| USDG | Paxos Global Dollar |
| CASH | Wormhole-bridged stablecoin |
| USDS | Sky Dollar (formerly MakerDAO DAI successor) |
| USD1 | World Liberty Financial USD |

Historical hourly supply APR data for these six reserves is provided in `data/hourly_apr.parquet` (180 days, ~4,320 rows per reserve).

## Objective

Design and implement an allocation strategy that decides how to distribute a fixed notional ($10M USDC equivalent) across these six reserves to maximize risk-adjusted yield.

### Requirements

1. **Allocation logic**: Build a model that, given historical APR data up to time _t_, outputs target portfolio weights across the six reserves for the next period. Your strategy should rebalance at most once per day.

2. **Backtest framework**: Simulate your strategy over the full 180-day dataset. At each rebalance:
   - Swapping between any two assets incurs **1–3 bps slippage** (uniform random, seeded for reproducibility).
   - Slippage applies to the notional being moved, not the full portfolio.
   - No leverage. Weights must sum to 1.0, no shorts.

3. **Performance reporting**: Produce a tear sheet with at minimum:
   - Cumulative yield (net of slippage)
   - Annualized yield
   - Sharpe ratio (use daily yield as returns, risk-free rate = 0)
   - Max drawdown in yield vs. a naive equal-weight baseline
   - Turnover (total notional rebalanced / portfolio value)
   - A chart comparing your strategy vs. equal-weight vs. best single reserve (in hindsight)

4. **Write-up** (1 page max): Explain your approach, assumptions, what you would improve with more time, and any risks your strategy does _not_ address.

## What We Evaluate

| Criteria | Weight |
|----------|--------|
| Analytical thinking — is the strategy well-reasoned? |
| Code quality — clean, testable, well-structured |
| Backtest correctness — accurate P&L, slippage, no look-ahead bias |
| Communication — clear write-up, readable charts |

## Data

`data/hourly_apr.parquet` — schema:

| Column | Type | Description |
|--------|------|-------------|
| timestamp | datetime64[ns, UTC] | Hourly timestamp |
| reserve | str | One of: USDC, PYUSD, USDG, CASH, USDS, USD1 |
| supply_apr | float64 | Annualized supply APR (e.g., 0.05 = 5%) |

The data is synthetic but calibrated to realistic DeFi lending rate dynamics.

## Deliverables

1. Create your own repo with your solution and share the link with us.
2. Your solution should be runnable with:
   ```bash
   pip install -r requirements.txt
   python run_backtest.py
   ```
3. Include your write-up as `WRITEUP.md` in the repo root.

## Constraints

- Python 3.10+
- You may use any open-source libraries (pandas, numpy, scipy, etc.)
- No external data beyond what is provided
- Expected effort: **1–2 days**

## Questions?

If anything is unclear, email directly.