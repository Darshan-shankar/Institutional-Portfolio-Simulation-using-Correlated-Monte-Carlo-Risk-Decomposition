"""
Portfolio construction and weight management.
"""

import numpy as np
import pandas as pd
from typing import List, Optional


class Portfolio:
    """Holds asset universe, weights, and derived statistics."""

    def __init__(self, tickers: List[str], weights: Optional[np.ndarray] = None):
        self.tickers = list(tickers)
        self.n_assets = len(self.tickers)
        self.weights = self._validate_weights(weights)

    def _validate_weights(self, weights: Optional[np.ndarray]) -> np.ndarray:
        if weights is None:
            return np.ones(self.n_assets) / self.n_assets
        w = np.asarray(weights, dtype=float)
        if w.shape != (self.n_assets,):
            raise ValueError(f"Expected {self.n_assets} weights, got {w.shape}")
        if not np.isclose(w.sum(), 1.0):
            raise ValueError(f"Weights must sum to 1, got {w.sum():.6f}")
        return w

    def set_weights(self, weights: np.ndarray) -> None:
        self.weights = self._validate_weights(weights)

    def covariance_matrix(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Annualised covariance matrix."""
        return returns[self.tickers].cov() * 252

    def correlation_matrix(self, returns: pd.DataFrame) -> pd.DataFrame:
        return returns[self.tickers].corr()

    def expected_return(self, mean_returns: np.ndarray) -> float:
        return float(self.weights @ mean_returns)

    def expected_volatility(self, cov_matrix: np.ndarray) -> float:
        variance = self.weights @ cov_matrix @ self.weights
        return float(np.sqrt(variance))

    def risk_contribution(self, cov_matrix: np.ndarray) -> np.ndarray:
        """Marginal risk contribution of each asset (fraction of total variance).

        RC_i = w_i * (Σ w)_i  /  (wᵀ Σ w)
        """
        cov = np.asarray(cov_matrix)
        port_var = self.weights @ cov @ self.weights
        marginal = cov @ self.weights
        rc = self.weights * marginal / port_var
        return rc

    def portfolio_returns(self, returns: pd.DataFrame) -> pd.Series:
        """Compute the weighted daily return series."""
        aligned = returns[self.tickers]
        return (aligned * self.weights).sum(axis=1)

    def summary(self, returns: pd.DataFrame, trading_days: int = 252) -> dict:
        port_ret = self.portfolio_returns(returns)
        mean_daily = port_ret.mean()
        std_daily = port_ret.std()
        cov = self.covariance_matrix(returns).values
        rc = self.risk_contribution(cov)
        return {
            "tickers": self.tickers,
            "weights": dict(zip(self.tickers, self.weights.round(4))),
            "annual_return": round(mean_daily * trading_days, 6),
            "annual_volatility": round(std_daily * np.sqrt(trading_days), 6),
            "sharpe_ratio": round((mean_daily / std_daily) * np.sqrt(trading_days), 4) if std_daily else None,
            "risk_contribution": dict(zip(self.tickers, rc.round(4))),
        }

    def __repr__(self) -> str:
        pairs = ", ".join(f"{t}: {w:.2%}" for t, w in zip(self.tickers, self.weights))
        return f"Portfolio({pairs})"
