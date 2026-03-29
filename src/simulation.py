"""
Monte Carlo simulation engine — multi-asset correlated system using
Cholesky decomposition of the covariance matrix.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict

from .portfolio import Portfolio


class MonteCarloSimulator:
    """Generate future portfolio value paths via correlated GBM per asset.

    Instead of collapsing the portfolio to a single (μ, σ) scalar, this
    engine preserves the full N-dimensional return structure:

        1. Estimate μ vector  (N,)  and covariance Σ  (N, N)
        2. Cholesky decompose  Σ = L Lᵀ
        3. Each day: draw z ~ N(0, I),  ε = L z  (correlated shocks)
        4. Per-asset log-return:  rᵢ = (μᵢ − ½σᵢ²) + εᵢ
        5. Portfolio value via weighted asset prices
    """

    def __init__(
        self,
        portfolio: Portfolio,
        returns: pd.DataFrame,
        n_simulations: int = 10_000,
        n_days: int = 252,
        initial_value: float = 100_000.0,
        seed: Optional[int] = None,
        regime_params: Optional[Dict] = None,
    ):
        self.portfolio = portfolio
        self.returns = returns[portfolio.tickers].dropna()
        self.n_simulations = n_simulations
        self.n_days = n_days
        self.initial_value = initial_value
        self.seed = seed
        self.regime_params = regime_params

        self.mu_vec = self.returns.mean().values
        self.cov_matrix = self.returns.cov().values
        self.cholesky_L = np.linalg.cholesky(self.cov_matrix)
        self.n_assets = len(portfolio.tickers)

    def _simulate_block(
        self,
        mu_vec: np.ndarray,
        cholesky_L: np.ndarray,
        n_sims: int,
        n_days: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate correlated asset log-returns for a block of days.

        Returns shape (n_sims, n_days, n_assets).
        """
        diag_var = np.diag(cholesky_L @ cholesky_L.T)
        drift = mu_vec - 0.5 * diag_var

        z = rng.standard_normal((n_sims, n_days, self.n_assets))
        correlated = z @ cholesky_L.T
        log_returns = drift + correlated
        return log_returns

    def run(self) -> np.ndarray:
        """Run the multi-asset correlated simulation.

        Returns
        -------
        np.ndarray
            Shape (n_simulations, n_days + 1). Portfolio value paths.
        """
        rng = np.random.default_rng(self.seed)
        weights = self.portfolio.weights

        if self.regime_params is not None:
            return self._run_regime_switching(rng, weights)

        log_ret = self._simulate_block(
            self.mu_vec, self.cholesky_L,
            self.n_simulations, self.n_days, rng,
        )

        cum_log = np.cumsum(log_ret, axis=1)
        cum_log = np.concatenate(
            [np.zeros((self.n_simulations, 1, self.n_assets)), cum_log], axis=1,
        )

        asset_prices = np.exp(cum_log)
        portfolio_values = (asset_prices * weights).sum(axis=2) * self.initial_value
        return portfolio_values

    def _run_regime_switching(
        self,
        rng: np.random.Generator,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Regime-switching simulation with Markov transitions."""
        rp = self.regime_params
        mu_bull, cov_bull = rp["bull"]["mu"], rp["bull"]["cov"]
        mu_bear, cov_bear = rp["bear"]["mu"], rp["bear"]["cov"]
        L_bull = np.linalg.cholesky(cov_bull)
        L_bear = np.linalg.cholesky(cov_bear)
        trans = rp["transition_matrix"]
        p_stay_bull = trans[0, 0]
        p_stay_bear = trans[1, 1]

        bull_pct = rp.get("bull_fraction", 0.7)
        in_bull = rng.random(self.n_simulations) < bull_pct

        all_log_returns = np.zeros((self.n_simulations, self.n_days, self.n_assets))

        diag_bull = np.diag(L_bull @ L_bull.T)
        diag_bear = np.diag(L_bear @ L_bear.T)
        drift_bull = mu_bull - 0.5 * diag_bull
        drift_bear = mu_bear - 0.5 * diag_bear

        for t in range(self.n_days):
            z = rng.standard_normal((self.n_simulations, self.n_assets))

            bull_mask = in_bull
            bear_mask = ~in_bull

            if bull_mask.any():
                eps = z[bull_mask] @ L_bull.T
                all_log_returns[bull_mask, t, :] = drift_bull + eps

            if bear_mask.any():
                eps = z[bear_mask] @ L_bear.T
                all_log_returns[bear_mask, t, :] = drift_bear + eps

            switches = rng.random(self.n_simulations)
            stay_bull = switches < p_stay_bull
            stay_bear = switches < p_stay_bear
            in_bull = np.where(in_bull, stay_bull, ~stay_bear)

        cum_log = np.cumsum(all_log_returns, axis=1)
        cum_log = np.concatenate(
            [np.zeros((self.n_simulations, 1, self.n_assets)), cum_log], axis=1,
        )
        asset_prices = np.exp(cum_log)
        portfolio_values = (asset_prices * weights).sum(axis=2) * self.initial_value
        return portfolio_values

    def run_asset_paths(self) -> np.ndarray:
        """Return individual asset price paths (for contribution analysis).

        Returns shape (n_simulations, n_days + 1, n_assets).
        """
        rng = np.random.default_rng(self.seed)
        log_ret = self._simulate_block(
            self.mu_vec, self.cholesky_L,
            self.n_simulations, self.n_days, rng,
        )
        cum_log = np.cumsum(log_ret, axis=1)
        cum_log = np.concatenate(
            [np.zeros((self.n_simulations, 1, self.n_assets)), cum_log], axis=1,
        )
        return np.exp(cum_log)

    def terminal_values(self, paths: Optional[np.ndarray] = None) -> np.ndarray:
        if paths is None:
            paths = self.run()
        return paths[:, -1]

    def summary(self, paths: Optional[np.ndarray] = None) -> dict:
        terminals = self.terminal_values(paths)
        return {
            "mean": float(np.mean(terminals)),
            "median": float(np.median(terminals)),
            "std": float(np.std(terminals)),
            "min": float(np.min(terminals)),
            "max": float(np.max(terminals)),
            "percentile_5": float(np.percentile(terminals, 5)),
            "percentile_25": float(np.percentile(terminals, 25)),
            "percentile_75": float(np.percentile(terminals, 75)),
            "percentile_95": float(np.percentile(terminals, 95)),
            "prob_loss": float(np.mean(terminals < self.initial_value)),
        }
