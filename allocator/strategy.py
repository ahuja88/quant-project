from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class RiskAdjustedMomentumStrategy:
    """Allocate to reserves with persistent high APR and lower APR volatility."""

    lookback_hours: int = 14 * 24
    min_history_hours: int = 7 * 24
    risk_aversion: float = 1.0
    max_weight: float = 0.40

    def allocate(self, history: pd.DataFrame) -> pd.Series:
        if history.empty or len(history) < self.min_history_hours:
            return equal_weights(history.columns)

        window = history.tail(self.lookback_hours)
        mean_apr = window.mean()
        apr_volatility = window.std(ddof=0).fillna(0.0)
        scores = (mean_apr - self.risk_aversion * apr_volatility).clip(lower=0.0)

        if float(scores.sum()) <= 0.0:
            return equal_weights(history.columns)

        raw_weights = scores / scores.sum()
        capped = cap_weights(raw_weights, self.max_weight)
        return capped.reindex(history.columns).fillna(0.0)


@dataclass(frozen=True)
class HighestRecentAPRStrategy:
    """Naive ablation: allocate to the reserve with the highest trailing APR."""

    lookback_hours: int = 24
    min_history_hours: int = 24
    max_weight: float = 1.0

    def allocate(self, history: pd.DataFrame) -> pd.Series:
        if history.empty or len(history) < self.min_history_hours:
            return equal_weights(history.columns)

        trailing_mean = history.tail(self.lookback_hours).mean()
        top_reserve = str(trailing_mean.idxmax())
        weights = pd.Series(0.0, index=history.columns, dtype=float)
        weights[top_reserve] = 1.0
        return cap_weights(weights, self.max_weight)


@dataclass(frozen=True)
class TurnoverAwareOptimizerStrategy:
    """Optimize forecast APR net of volatility and expected trading friction."""

    min_history_hours: int = 7 * 24
    forecast_halflife_hours: tuple[int, ...] = (24, 7 * 24, 30 * 24)
    forecast_weights: tuple[float, ...] = (0.60, 0.30, 0.10)
    risk_lookback_hours: int = 14 * 24
    risk_aversion: float = 0.05
    turnover_penalty_apr: float = 0.001
    rebalance_threshold_multiplier: float = 1.5
    expected_holding_days: float = 7.0
    estimated_slippage_bps: float = 2.0
    minimum_trade_turnover: float = 0.001
    max_weight: float = 0.50
    smooth_abs_epsilon: float = 1e-8

    def allocate(self, history: pd.DataFrame, current_weights: pd.Series | None = None) -> pd.Series:
        if history.empty or len(history) < self.min_history_hours:
            return equal_weights(history.columns)

        columns = history.columns
        if self.max_weight * len(columns) < 1.0 - 1e-12:
            raise ValueError("max_weight is infeasible for the number of assets")

        previous = normalize_weights(current_weights, columns) if current_weights is not None else equal_weights(columns)
        previous = cap_weights(previous, self.max_weight)

        forecast_apr = self.forecast_apr(history)
        covariance = self.apr_covariance(history)

        mu = forecast_apr.reindex(columns).astype(float).to_numpy()
        cov = covariance.reindex(index=columns, columns=columns).fillna(0.0).astype(float).to_numpy()
        prev = previous.reindex(columns).astype(float).to_numpy()

        def objective(weights: np.ndarray) -> float:
            expected_apr = float(np.dot(weights, mu))
            variance = max(float(weights @ cov @ weights), 0.0)
            volatility_penalty = self.risk_aversion * float(np.sqrt(variance))
            turnover_penalty = self.turnover_penalty_apr * float(
                np.sum(np.sqrt((weights - prev) ** 2 + self.smooth_abs_epsilon))
            )
            return -(expected_apr - volatility_penalty - turnover_penalty)

        constraints = {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}
        bounds = [(0.0, self.max_weight) for _ in columns]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = minimize(
                objective,
                prev,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 200, "disp": False},
            )

        if not result.success:
            apr_volatility = history.tail(self.risk_lookback_hours).std(ddof=0).fillna(0.0)
            scores = (forecast_apr - apr_volatility).clip(lower=0.0)
            if float(scores.sum()) <= 0.0:
                return previous
            return cap_weights(scores / scores.sum(), self.max_weight).reindex(columns).fillna(0.0)

        optimized = pd.Series(result.x, index=columns, dtype=float)
        candidate = cap_weights(optimized, self.max_weight).reindex(columns).fillna(0.0)
        if not self._rebalance_is_worth_cost(candidate, previous, forecast_apr):
            return previous
        return candidate

    def forecast_apr(self, history: pd.DataFrame) -> pd.Series:
        if len(self.forecast_halflife_hours) != len(self.forecast_weights):
            raise ValueError("forecast_halflife_hours and forecast_weights must have the same length")

        raw_weights = np.asarray(self.forecast_weights, dtype=float)
        raw_weights = raw_weights / raw_weights.sum()
        forecast = pd.Series(0.0, index=history.columns, dtype=float)
        for weight, halflife in zip(raw_weights, self.forecast_halflife_hours):
            forecast = forecast + weight * history.ewm(halflife=halflife, adjust=False).mean().iloc[-1]
        return forecast

    def apr_covariance(self, history: pd.DataFrame) -> pd.DataFrame:
        window = history.tail(self.risk_lookback_hours)
        covariance = window.cov(ddof=0)
        return covariance.reindex(index=history.columns, columns=history.columns).fillna(0.0)

    def _rebalance_is_worth_cost(
        self,
        candidate: pd.Series,
        previous: pd.Series,
        forecast_apr: pd.Series,
    ) -> bool:
        turnover = 0.5 * float(np.abs(candidate - previous).sum())
        if turnover < self.minimum_trade_turnover:
            return False

        annualized_edge = float(np.dot(candidate - previous, forecast_apr.reindex(candidate.index)))
        expected_horizon_edge = max(annualized_edge * self.expected_holding_days / 365.0, 0.0)
        expected_slippage_cost = turnover * (self.estimated_slippage_bps / 10_000.0)
        return expected_horizon_edge > self.rebalance_threshold_multiplier * expected_slippage_cost


def equal_weights(columns: pd.Index) -> pd.Series:
    if len(columns) == 0:
        raise ValueError("Cannot allocate with no reserves")
    return pd.Series(1.0 / len(columns), index=columns, dtype=float)


def normalize_weights(weights: pd.Series | None, columns: pd.Index) -> pd.Series:
    if weights is None:
        return equal_weights(columns)

    normalized = weights.reindex(columns).fillna(0.0).astype(float).clip(lower=0.0)
    total = float(normalized.sum())
    if total <= 0.0:
        return equal_weights(columns)
    return normalized / total


def cap_weights(weights: pd.Series, max_weight: float) -> pd.Series:
    """Cap normalized long-only weights and redistribute excess proportionally."""
    if max_weight <= 0:
        raise ValueError("max_weight must be positive")
    if max_weight * len(weights) < 1.0 - 1e-12:
        raise ValueError("max_weight is infeasible for the number of assets")

    raw = weights.astype(float).clip(lower=0.0)
    if float(raw.sum()) <= 0.0:
        return equal_weights(raw.index)

    raw = raw / raw.sum()
    capped = pd.Series(0.0, index=raw.index, dtype=float)
    active = pd.Series(True, index=raw.index)
    remaining = 1.0

    while active.any():
        active_raw = raw[active]
        if float(active_raw.sum()) <= 0.0:
            capped.loc[active] = remaining / int(active.sum())
            break

        provisional = active_raw / active_raw.sum() * remaining
        over_cap = provisional > max_weight + 1e-12
        if not over_cap.any():
            capped.loc[active] = provisional
            break

        capped_assets = provisional.index[over_cap]
        capped.loc[capped_assets] = max_weight
        active.loc[capped_assets] = False
        remaining = 1.0 - float(capped.loc[~active].sum())

    capped = capped.clip(lower=0.0)
    total = float(capped.sum())
    if not np.isclose(total, 1.0):
        capped = capped / total
    return capped
