# Stablecoin Yield Allocator Write-up

## Executive Summary

I built the allocator as a small production-style research system rather than a rule that simply picks the highest APR. The final strategy forecasts persistent reserve yield, penalizes unstable APR behavior, applies concentration limits, and only rebalances when the expected improvement clears an estimated transaction-cost hurdle.

All features are computed using data strictly before each rebalance timestamp. APRs after the rebalance are used only for P&L.

## Final Method

At the start of each UTC day, the model estimates next-period APR with a blended EWMA forecast:

```text
forecast_apr = 0.6 * EWMA_24h + 0.3 * EWMA_7d + 0.1 * EWMA_30d
```

It then solves a long-only constrained optimization problem:

```text
maximize w.T @ forecast_apr
       - risk_aversion * sqrt(w.T @ apr_covariance @ w)
       - turnover_penalty * sum(abs(w - current_w))
```

Subject to:

```text
sum(w) = 1
0 <= w_i <= 50%
```

The 50% reserve cap is a simple proxy risk control because the dataset does not include issuer, liquidity, bridge, smart-contract, or depeg risk. After optimization, an active target change is accepted only if the expected seven-day edge clears a 1.5x estimated slippage hurdle and the proposed model-driven trade moves at least 10 bps of portfolio notional.

## Hyperparameter Rationale

I treated the parameters as conservative scale and policy choices, not as a grid search over final backtest return. The selected values were chosen to make the strategy robust to noisy hourly APRs and trading frictions:

| Parameter | Value | Rationale |
| --- | ---: | --- |
| Minimum history | 7 days | Gives the short and medium EWMA inputs enough observations before the optimizer is trusted; the warm-up period stays near equal weight. |
| Forecast halflives | 24h, 7d, 30d | Separates short-term rate persistence, weekly regime level, and a slower anchor. Lending APRs move quickly, so the 24h component receives the most weight, but the 7d and 30d terms reduce one-day noise chasing. |
| Forecast blend | 60% / 30% / 10% | A deliberately monotone recency blend: most weight on the newest persistent signal, with smaller stabilizers. I used forecast-error diagnostics as an audit, not as a parameter optimization loop. |
| Risk lookback | 14 days | Provides 336 hourly observations for a 6-reserve covariance estimate while still reflecting recent APR instability. |
| Risk aversion | 0.05 | Keeps the volatility penalty secondary to expected APR. The ablation shows forecast+risk behaves close to forecast-only, which is the intended role: reduce unstable allocations, not drive the whole model. |
| Turnover penalty | 0.001 APR units | A soft regularizer equal to roughly 10 bps annualized per unit of L1 weight movement; it discourages small reallocations without blocking trades with meaningful yield edge. |
| Estimated slippage | 2 bps | Midpoint of the required 1-3 bps execution-cost range. Realized slippage is still drawn from the seeded uniform distribution in the backtest. |
| Rebalance hurdle | 1.5x expected slippage | Requires expected edge to clear costs with a margin, so trades are not accepted simply because they barely exceed the average slippage estimate. |
| Expected holding horizon | 7 days | Matches the medium-term signal horizon: the allocator can rebalance daily, but a trade should make sense over a week rather than only over the next noisy hour. |
| Minimum trade size | 10 bps turnover | Operational materiality threshold for model-driven active target changes. The simulator still records each daily rebalance timestamp and may charge tiny drift-reset slippage below this level. |
| Max reserve weight | 50% | A portfolio-risk policy proxy in the absence of issuer, liquidity, depeg, bridge, and smart-contract risk inputs. I report lower-cap sensitivity instead of hiding the concentration tradeoff. |

## Method-by-Method Evaluation

| Method | Mechanics | What it tests |
| --- | --- | --- |
| Equal-weight | Holds one-sixth of capital in every reserve. | Baseline for whether active allocation adds value. |
| Highest recent APR | Allocates to the reserve with the highest trailing 24-hour APR. | Shows the cost of naive APR chasing. |
| Forecast-only capped | Uses EWMA APR forecasts with a 50% reserve cap. | Tests whether persistent yield forecasting alone is enough. |
| Forecast + risk | Adds a rolling APR covariance penalty. | Tests whether unstable APR behavior should reduce allocation size. |
| Risk-adjusted momentum | Scores reserves by trailing mean APR minus volatility. | Transparent non-optimizer benchmark. |
| Forecast + risk + turnover | Final optimizer with forecast, covariance penalty, turnover penalty, cap, and rebalance gate. | Best production-style balance of net yield, turnover, and risk control. |

## Backtest Assumptions

The portfolio starts with $10 million USDC-equivalent notional. Hourly APR is converted to hourly return as:

```text
hourly_return = APR / (365 * 24)
```

At each rebalance:

```text
turnover = 0.5 * sum(abs(target_weight - current_weight))
slippage_cost = portfolio_value * turnover * uniform(1, 3) / 10_000
```

Slippage is seeded for reproducibility and charged only on moved notional. The `rebalances.csv` file records each daily rebalance timestamp, including very small drift-reset trades caused by hourly accrual and weight normalization. I therefore treat `active_rebalance_days` as the count of material days with at least 10 bps turnover, while total turnover and slippage include all recorded moved notional. There is no leverage, no shorting, and weights sum to one. The best single reserve is reported as a hindsight oracle benchmark, not a feasible strategy.

## Results

The final optimizer produced:

| Metric | Value |
| --- | ---: |
| Net cumulative yield | 4.42% |
| Annualized yield | 9.16% |
| Daily Sharpe | 64.37 |
| Max drawdown vs equal-weight | 0.017% |
| Total turnover | 66.87% |
| Slippage paid | $1,687.72 |

The ablation table is the core evidence. Highest-recent-APR earned 4.36% net yield but required 2083% turnover and $45.6k of slippage. Forecast-only and forecast+risk both reached about 4.29% net yield but required roughly 767% turnover. The final optimizer earned the highest net yield with far lower turnover.

## Chart Guide

`outputs/performance_chart.png` compares cumulative net yield for the final optimizer, equal-weight, risk-adjusted momentum, and the best single reserve in hindsight. This chart answers whether the model adds value after slippage.

`outputs/method_comparison.png` is the most important diagnostic chart. It shows net yield, turnover, and slippage side by side for each method, making the cost of naive APR chasing visible.

`outputs/weights_heatmap.png` shows daily reserve weights. It makes the strategy auditable: after the warm-up period, the allocator concentrates in persistent high-yield reserves, mainly CASH and USD1, while respecting the 50% cap.

`outputs/forecast_error_by_reserve.png` shows next-day APR forecast error by reserve. It is included as an audit diagnostic for the EWMA forecast.

`outputs/cap_sensitivity.png` explores a next-step diversification control: lowering the max reserve cap from 50% to 40%, 35%, and 30%. This tests whether the CASH/USD1 concentration is a bug or a direct consequence of persistent ex-ante yield dominance plus the chosen concentration cap.

`outputs/zero_slippage_addendum.png` is a deliberately frictionless addendum. It shows how much performance changes if execution slippage is set to zero and if the allocator is allowed to behave as though trading were free.

## Additional Direction Explored: Diversification Controls

The final heatmap is highly concentrated because CASH and USD1 dominate the rolling forecasts and the max-weight cap is 50%. I explored lower max-weight caps as a risk-control direction:

| Max reserve cap | Interpretation |
| --- | --- |
| 50% | Selected model; strongest net result, but mainly two-reserve exposure. |
| 40% | Forces at least three reserves and introduces meaningful USDC/USDS exposure. |
| 35% | More balanced, but gives up additional yield. |
| 30% | Requires at least four reserves and is the most diversified tested cap. |

This is not treated as a bug fix because the allocation is explainable from ex-ante forecasts. It is a production policy choice: if issuer, liquidity, depeg, or smart-contract risk mattered more than marginal APR, I would lower the cap or add an entropy/diversification term:

```text
objective += diversification_weight * sum(log(w_i + epsilon))
```

I did not make this the selected model because the dataset does not include the risk inputs needed to calibrate the value of diversification. Instead, the cap-sensitivity output is included as an additional direction explored and a clear next step.

## Addendum: Zero-Slippage Allocator

I also ran a deliberately frictionless addendum to make the trading-cost dependence explicit. This is not the selected model; it is an upper-bound diagnostic for what would happen if execution slippage were zero and, in one variant, if the allocator stopped treating turnover as costly.

| Variant | Net cumulative yield | Total turnover | Slippage paid | Takeaway |
| --- | ---: | ---: | ---: | --- |
| Selected allocator, 1-3 bps | 4.42% | 66.87% | $1,687.72 | Production-style base case. |
| Selected allocator, 0 bps execution | 4.43% | 66.87% | $0 | Removing realized slippage adds only 1.8 bps of cumulative yield. |
| Zero-slippage allocator | 4.43% | 766.84% | $0 | Setting the cost gate to 0 bps creates much more trading but almost no extra return. |
| Frictionless optimizer | 4.45% | 766.83% | $0 | Also removing the turnover penalty adds less than 4 bps versus the selected production run. |
| Highest-recent-APR, 0 bps execution | 4.83% | 2083.33% | $0 | Looks best only in a free-trading world and requires over 20x notional turnover. |

The useful result is that the selected allocator is not fragile to the exact slippage draw: switching its realized execution cost from 1-3 bps to 0 bps changes cumulative yield from 4.42% to 4.43%. The more aggressive zero-slippage variants mostly convert the same forecast signal into much higher turnover. The APR-chasing rule is included only to show the unrealistic upper bound if all trading were free.

## Limitations

This backtest only models APR dynamics and simple rebalance slippage. It does not model reserve liquidity depth, issuer risk, smart-contract risk, stablecoin depeg risk, bridge risk, oracle risk, utilization shocks, withdrawal constraints, priority fees, transaction failure, custody constraints, or governance changes.

With more time, I would add liquidity-aware capacity constraints, reserve-level risk scores, depeg stress tests, gas and priority-fee modeling, Bayesian/shrinkage forecasts, entropy/diversification regularization, and walk-forward parameter selection.
