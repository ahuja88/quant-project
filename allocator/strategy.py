from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BayesianAPRForecast:
    mean: pd.Series
    state_variance: pd.Series
    predictive_variance: pd.Series


@dataclass(frozen=True)
class BayesianKalmanAPRForecaster:
    """
    Bayesian APR forecaster using a per-reserve random-walk state-space model.

    Latent APR:
        theta_t = theta_{t-1} + process_noise

    Observed APR:
        y_t = theta_t + observation_noise

    Returns posterior predictive mean and uncertainty for each reserve.
    """

    lookback_hours: int = 30 * 24
    process_noise_ratio: float = 0.05
    prior_variance_multiplier: float = 4.0
    min_variance: float = 1e-10

    def forecast(self, history: pd.DataFrame) -> BayesianAPRForecast:
        if history.empty:
            raise ValueError("history cannot be empty")

        window = (
            history.tail(self.lookback_hours)
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )

        columns = window.columns

        pooled = window.stack().dropna()

        if pooled.empty:
            mean = pd.Series(0.0, index=columns, dtype=float)
            var = pd.Series(1.0, index=columns, dtype=float)
            return BayesianAPRForecast(
                mean=mean,
                state_variance=var,
                predictive_variance=var,
            )

        global_mean = float(pooled.mean())
        global_variance = max(float(pooled.var(ddof=0)), self.min_variance)

        forecast_mean = {}
        state_variance = {}
        predictive_variance = {}

        for col in columns:
            y = window[col].dropna().to_numpy(dtype=float)

            if len(y) == 0:
                forecast_mean[col] = global_mean
                state_variance[col] = global_variance
                predictive_variance[col] = global_variance
                continue

            # Observation noise: how noisy this reserve's APR observations are.
            # For very short histories, fall back to pooled variance.
            if len(y) >= 2:
                observation_variance = max(float(np.var(y, ddof=0)), self.min_variance)
            else:
                observation_variance = global_variance

            # Process noise: how quickly the latent APR can move.
            process_variance = max(
                self.process_noise_ratio * observation_variance,
                self.min_variance,
            )

            # Prior centered at global mean, with deliberately loose variance.
            m = global_mean
            p = self.prior_variance_multiplier * global_variance

            for obs in y:
                # Predict step:
                # theta_t | y_{1:t-1}
                p = p + process_variance

                # Update step:
                # theta_t | y_{1:t}
                kalman_gain = p / (p + observation_variance)
                m = m + kalman_gain * (obs - m)
                p = (1.0 - kalman_gain) * p

            # One-step-ahead state uncertainty.
            next_state_variance = p + process_variance

            forecast_mean[col] = m
            state_variance[col] = next_state_variance
            predictive_variance[col] = next_state_variance + observation_variance

        return BayesianAPRForecast(
            mean=pd.Series(forecast_mean, dtype=float).reindex(columns),
            state_variance=pd.Series(state_variance, dtype=float).reindex(columns),
            predictive_variance=pd.Series(predictive_variance, dtype=float).reindex(columns),
        )


@dataclass(frozen=True)
class RiskAdjustedMomentumStrategy:
    """Allocate to reserves with persistent high APR and lower APR-process instability."""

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
        top_reserve = trailing_mean.idxmax()
        weights = pd.Series(0.0, index=history.columns, dtype=float)
        weights[top_reserve] = 1.0
        return cap_weights(weights, self.max_weight)


@dataclass(frozen=True)
class TurnoverAwareOptimizerStrategy:
    """Optimize forecast APR net of APR-process dispersion and expected trading friction."""

    min_history_hours: int = 7 * 24
    forecaster: BayesianKalmanAPRForecaster = BayesianKalmanAPRForecaster()
    risk_lookback_hours: int = 14 * 24
    risk_aversion: float = 0.05
    credible_bound_z: float = 1.645
    turnover_penalty_apr: float = 0.001
    rebalance_threshold_multiplier: float = 1.5
    expected_holding_days: float = 7.0
    estimated_slippage_bps: float = 2.0
    minimum_trade_turnover: float = 0.001
    max_weight: float = 0.50

    def allocate(self, history: pd.DataFrame, current_weights: pd.Series | None = None) -> pd.Series:
        if history.empty or len(history) < self.min_history_hours:
            return equal_weights(history.columns)

        columns = history.columns
        if self.max_weight * len(columns) < 1.0 - 1e-12:
            raise ValueError("max_weight is infeasible for the number of assets")

        previous = normalize_weights(current_weights, columns) if current_weights is not None else equal_weights(columns)
        previous = cap_weights(previous, self.max_weight)

        bayes = self.optimizer_forecast(history)

        forecast_apr = bayes.mean.reindex(columns).fillna(0.0)
        posterior_variance = bayes.state_variance.reindex(columns).fillna(0.0)

        covariance = self.apr_covariance(history)

        mu = forecast_apr.astype(float).to_numpy()
        posterior_var = posterior_variance.astype(float).to_numpy()
        cov = covariance.reindex(index=columns, columns=columns).fillna(0.0).astype(float).to_numpy()
        prev = previous.reindex(columns).astype(float).to_numpy()

        solution = self._solve_socp(mu, cov, posterior_var, prev)
        if solution is None:
            scores = (forecast_apr - self.credible_bound_z * np.sqrt(posterior_variance)).clip(lower=0.0)
            if float(scores.sum()) <= 0.0:
                return previous
            fallback = cap_weights(scores / scores.sum(), self.max_weight).reindex(columns).fillna(0.0)
            if not self._rebalance_is_worth_cost(fallback, previous, forecast_apr, covariance, posterior_variance):
                return previous
            return fallback

        optimized = pd.Series(solution, index=columns, dtype=float)
        candidate = cap_weights(optimized, self.max_weight).reindex(columns).fillna(0.0)
        if not self._rebalance_is_worth_cost(candidate, previous, forecast_apr, covariance, posterior_variance):
            return previous
        return candidate

    def optimizer_forecast(self, history: pd.DataFrame) -> BayesianAPRForecast:
        return self.forecaster.forecast(history)

    def forecast_apr(self, history: pd.DataFrame) -> pd.Series:
        return self.optimizer_forecast(history).mean

    def apr_covariance(self, history: pd.DataFrame) -> pd.DataFrame:
        window = history.tail(self.risk_lookback_hours)
        covariance = window.cov(ddof=0)
        return covariance.reindex(index=history.columns, columns=history.columns).fillna(0.0)

    def _solve_socp(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        posterior_variance: np.ndarray,
        previous: np.ndarray,
    ) -> np.ndarray | None:
        n_assets = len(mean)
        weights = cp.Variable(n_assets)
        realized_risk = cp.Variable(nonneg=True)
        posterior_uncertainty = cp.Variable(nonneg=True)
        turnover_abs = cp.Variable(n_assets, nonneg=True)

        covariance_sqrt = _psd_sqrt(covariance)
        posterior_sqrt = np.diag(np.sqrt(np.clip(posterior_variance, 0.0, None)))

        objective = cp.Minimize(
            -mean @ weights
            + self.risk_aversion * realized_risk
            + self.credible_bound_z * posterior_uncertainty
            + self.turnover_penalty_apr * cp.sum(turnover_abs)
        )
        constraints = [
            cp.sum(weights) == 1.0,
            weights >= 0.0,
            weights <= self.max_weight,
            cp.norm(covariance_sqrt @ weights, 2) <= realized_risk,
            cp.norm(posterior_sqrt @ weights, 2) <= posterior_uncertainty,
            turnover_abs >= weights - previous,
            turnover_abs >= previous - weights,
        ]
        problem = cp.Problem(objective, constraints)

        try:
            installed_solvers = set(cp.installed_solvers())
            for solver in ("CLARABEL", "ECOS", "SCS"):
                if solver in installed_solvers:
                    problem.solve(solver=solver, verbose=False)
                    break
            else:
                problem.solve(verbose=False)
        except cp.SolverError:
            return None

        if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
            return None
        return np.asarray(weights.value, dtype=float)

    def _rebalance_is_worth_cost(
        self,
        candidate: pd.Series,
        previous: pd.Series,
        forecast_apr: pd.Series,
        covariance: pd.DataFrame,
        posterior_variance: pd.Series,
    ) -> bool:
        turnover = 0.5 * float(np.abs(candidate - previous).sum())
        if turnover < self.minimum_trade_turnover:
            return False

        candidate_utility = self._portfolio_utility(
            candidate,
            forecast_apr,
            covariance,
            posterior_variance,
            previous_weights=previous,
        )
        previous_utility = self._portfolio_utility(
            previous,
            forecast_apr,
            covariance,
            posterior_variance,
            previous_weights=previous,
        )
        expected_horizon_edge = (candidate_utility - previous_utility) * self.expected_holding_days / 365.0
        expected_slippage_cost = turnover * (self.estimated_slippage_bps / 10_000.0)
        return expected_horizon_edge > self.rebalance_threshold_multiplier * expected_slippage_cost

    def _portfolio_utility(
        self,
        weights: pd.Series,
        forecast_apr: pd.Series,
        covariance: pd.DataFrame,
        posterior_variance: pd.Series,
        previous_weights: pd.Series | None = None,
    ) -> float:
        columns = weights.index
        w = weights.reindex(columns).astype(float).to_numpy()
        mean = forecast_apr.reindex(columns).fillna(0.0).astype(float).to_numpy()
        cov = covariance.reindex(index=columns, columns=columns).fillna(0.0).astype(float).to_numpy()
        post_var = posterior_variance.reindex(columns).fillna(0.0).astype(float).to_numpy()

        expected_apr = float(np.dot(w, mean))
        realized_risk = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
        posterior_uncertainty = float(np.sqrt(max(float(np.sum((w**2) * post_var)), 0.0)))
        turnover_penalty = 0.0
        if previous_weights is not None:
            previous = previous_weights.reindex(columns).fillna(0.0).astype(float).to_numpy()
            turnover_penalty = self.turnover_penalty_apr * float(np.abs(w - previous).sum())
        return (
            expected_apr
            - self.risk_aversion * realized_risk
            - self.credible_bound_z * posterior_uncertainty
            - turnover_penalty
        )


@dataclass(frozen=True)
class APRHeuristicGateBayesianStrategy(TurnoverAwareOptimizerStrategy):
    """Bayesian optimizer ablation that keeps the older APR-edge rebalance gate."""

    def _rebalance_is_worth_cost(
        self,
        candidate: pd.Series,
        previous: pd.Series,
        forecast_apr: pd.Series,
        covariance: pd.DataFrame,
        posterior_variance: pd.Series,
    ) -> bool:
        turnover = 0.5 * float(np.abs(candidate - previous).sum())
        if turnover < self.minimum_trade_turnover:
            return False

        annualized_edge = float(np.dot(candidate - previous, forecast_apr.reindex(candidate.index)))
        expected_horizon_edge = max(annualized_edge * self.expected_holding_days / 365.0, 0.0)
        expected_slippage_cost = turnover * (self.estimated_slippage_bps / 10_000.0)
        return expected_horizon_edge > self.rebalance_threshold_multiplier * expected_slippage_cost


@dataclass(frozen=True)
class EWMATurnoverAwareOptimizerStrategy(TurnoverAwareOptimizerStrategy):
    """Deterministic EWMA forecast ablation using the same SOCP optimizer and gate."""

    forecast_halflife_hours: tuple[int, ...] = (24, 7 * 24, 30 * 24)
    forecast_weights: tuple[float, ...] = (0.60, 0.30, 0.10)

    def optimizer_forecast(self, history: pd.DataFrame) -> BayesianAPRForecast:
        if len(self.forecast_halflife_hours) != len(self.forecast_weights):
            raise ValueError("forecast_halflife_hours and forecast_weights must have the same length")

        raw_weights = np.asarray(self.forecast_weights, dtype=float)
        raw_weights = raw_weights / raw_weights.sum()
        forecast = pd.Series(0.0, index=history.columns, dtype=float)
        for weight, halflife in zip(raw_weights, self.forecast_halflife_hours):
            forecast = forecast + weight * history.ewm(halflife=halflife, adjust=False).mean().iloc[-1]
        zero_variance = pd.Series(0.0, index=history.columns, dtype=float)
        return BayesianAPRForecast(
            mean=forecast,
            state_variance=zero_variance,
            predictive_variance=zero_variance,
        )


def _psd_sqrt(matrix: np.ndarray, floor: float = 0.0) -> np.ndarray:
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.clip(eigenvalues, floor, None)
    return np.diag(np.sqrt(clipped)) @ eigenvectors.T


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
