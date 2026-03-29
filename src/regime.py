"""
Regime detection — classify historical periods as bull or bear based on
rolling volatility, and estimate separate parameters for each regime.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional


class RegimeDetector:
    """Detect market regimes using rolling volatility threshold.

    Bull regime : rolling vol ≤  threshold  (calm markets)
    Bear regime : rolling vol >  threshold  (turbulent markets)
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        tickers: List[str],
        window: int = 60,
        quantile_threshold: float = 0.75,
    ):
        self.returns = returns[tickers].dropna()
        self.tickers = tickers
        self.window = window
        self.quantile_threshold = quantile_threshold

        self.port_returns = self.returns.mean(axis=1)
        self.rolling_vol = self.port_returns.rolling(window).std() * np.sqrt(252)
        self.rolling_vol.dropna(inplace=True)

        self.threshold = float(self.rolling_vol.quantile(quantile_threshold))
        self.regimes = self._classify()

    def _classify(self) -> pd.Series:
        """Return a Series with 'bull' or 'bear' labels aligned to dates."""
        labels = pd.Series("bull", index=self.rolling_vol.index)
        labels[self.rolling_vol > self.threshold] = "bear"
        return labels

    def regime_summary(self) -> dict:
        counts = self.regimes.value_counts()
        total = len(self.regimes)
        return {
            "threshold_annualised_vol": round(self.threshold, 4),
            "bull_days": int(counts.get("bull", 0)),
            "bear_days": int(counts.get("bear", 0)),
            "bull_fraction": round(counts.get("bull", 0) / total, 4),
            "bear_fraction": round(counts.get("bear", 0) / total, 4),
        }

    def estimate_regime_params(self) -> Dict:
        """Estimate μ vector and covariance Σ for each regime.

        Also estimates a 2×2 Markov transition matrix from the
        observed regime sequence.
        """
        aligned = self.returns.loc[self.regimes.index]

        bull_mask = self.regimes == "bull"
        bear_mask = self.regimes == "bear"

        bull_ret = aligned[bull_mask]
        bear_ret = aligned[bear_mask]

        bull_mu = bull_ret.mean().values
        bull_cov = bull_ret.cov().values

        bear_mu = bear_ret.mean().values
        bear_cov = bear_ret.cov().values

        bull_cov = self._ensure_positive_definite(bull_cov)
        bear_cov = self._ensure_positive_definite(bear_cov)

        transition = self._transition_matrix()

        summary = self.regime_summary()

        return {
            "bull": {"mu": bull_mu, "cov": bull_cov},
            "bear": {"mu": bear_mu, "cov": bear_cov},
            "transition_matrix": transition,
            "bull_fraction": summary["bull_fraction"],
            "summary": summary,
        }

    def _transition_matrix(self) -> np.ndarray:
        """Estimate 2×2 Markov transition matrix from observed labels.

        T[i, j] = P(state_t+1 = j | state_t = i)
        States: 0 = bull, 1 = bear
        """
        labels = (self.regimes == "bear").astype(int).values
        T = np.zeros((2, 2))
        for i in range(len(labels) - 1):
            T[labels[i], labels[i + 1]] += 1
        row_sums = T.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return T / row_sums

    @staticmethod
    def _ensure_positive_definite(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Nudge eigenvalues to ensure Cholesky will succeed."""
        eigvals = np.linalg.eigvalsh(matrix)
        if eigvals.min() < eps:
            matrix += np.eye(matrix.shape[0]) * (eps - eigvals.min())
        return matrix

    def rolling_vol_series(self) -> pd.Series:
        return self.rolling_vol

    def regime_series(self) -> pd.Series:
        return self.regimes
