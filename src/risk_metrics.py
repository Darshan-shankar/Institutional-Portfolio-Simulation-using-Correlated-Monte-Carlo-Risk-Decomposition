"""
Risk and performance metrics computed from simulation results,
plus portfolio-level factor insight generation.
"""

import numpy as np
import pandas as pd
from typing import List, Optional


def value_at_risk(
    terminal_values: np.ndarray,
    initial_value: float,
    confidence: float = 0.95,
) -> float:
    """Absolute VaR at the given confidence level.

    A positive number means a potential loss.
    """
    loss = initial_value - terminal_values
    return float(np.percentile(loss, confidence * 100))


def conditional_var(
    terminal_values: np.ndarray,
    initial_value: float,
    confidence: float = 0.95,
) -> float:
    """Expected Shortfall (CVaR) — mean loss beyond the VaR threshold."""
    loss = initial_value - terminal_values
    threshold = np.percentile(loss, confidence * 100)
    tail = loss[loss >= threshold]
    return float(tail.mean()) if len(tail) > 0 else 0.0


def max_drawdown(paths: np.ndarray) -> np.ndarray:
    """Per-simulation maximum drawdown (fractional).

    Parameters
    ----------
    paths : np.ndarray  shape (n_simulations, n_days + 1)

    Returns
    -------
    np.ndarray  shape (n_simulations,)
    """
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (running_max - paths) / running_max
    return drawdowns.max(axis=1)


def sharpe_ratio(
    terminal_values: np.ndarray,
    initial_value: float,
    n_years: float = 1.0,
    risk_free_rate: float = 0.04,
) -> float:
    """Annualised Sharpe ratio from terminal portfolio values."""
    total_returns = (terminal_values / initial_value) - 1.0
    annual_returns = (1 + total_returns) ** (1 / n_years) - 1
    excess = annual_returns - risk_free_rate
    return float(excess.mean() / excess.std()) if excess.std() > 0 else 0.0


def sortino_ratio(
    terminal_values: np.ndarray,
    initial_value: float,
    n_years: float = 1.0,
    risk_free_rate: float = 0.04,
) -> float:
    """Annualised Sortino ratio (downside deviation only)."""
    total_returns = (terminal_values / initial_value) - 1.0
    annual_returns = (1 + total_returns) ** (1 / n_years) - 1
    excess = annual_returns - risk_free_rate
    downside = excess[excess < 0]
    downside_std = np.sqrt(np.mean(downside ** 2)) if len(downside) > 0 else 0.0
    return float(excess.mean() / downside_std) if downside_std > 0 else 0.0


def risk_contribution(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    tickers: List[str],
) -> pd.DataFrame:
    """Marginal risk contribution of each asset.

    RC_i = w_i * (Σ w)_i  /  wᵀ Σ w

    Returns a DataFrame with columns [ticker, weight, marginal, pct_contribution].
    """
    cov = np.asarray(cov_matrix)
    port_var = weights @ cov @ weights
    marginal = cov @ weights
    rc = weights * marginal / port_var

    return pd.DataFrame({
        "ticker": tickers,
        "weight": np.round(weights, 4),
        "marginal_risk": np.round(marginal, 6),
        "pct_contribution": np.round(rc * 100, 2),
    })


def generate_insights(
    tickers: List[str],
    corr_matrix: np.ndarray,
    rc_df: pd.DataFrame,
    regime_summary: Optional[dict] = None,
) -> List[str]:
    """Generate human-readable portfolio insights from quantitative data."""
    insights = []

    top_rc = rc_df.sort_values("pct_contribution", ascending=False)
    dominant = top_rc.iloc[0]
    insights.append(
        f"Risk is dominated by {dominant['ticker']} "
        f"({dominant['pct_contribution']:.1f}% of total portfolio variance)."
    )

    if len(tickers) >= 2:
        upper = np.triu_indices_from(corr_matrix, k=1)
        corrs = corr_matrix[upper]
        names = []
        for i, j in zip(*upper):
            names.append((tickers[i], tickers[j], corr_matrix[i, j]))
        names.sort(key=lambda x: abs(x[2]), reverse=True)

        t1, t2, rho = names[0]
        insights.append(
            f"Strongest correlation: {t1}-{t2} (r = {rho:.2f}). "
            f"Drawdowns will cluster when these move together."
        )

        if abs(rho) > 0.7:
            insights.append(
                f"High correlation ({rho:.2f}) between {t1} and {t2} "
                f"reduces diversification benefit."
            )

        avg_corr = corrs.mean()
        if avg_corr > 0.6:
            insights.append(
                f"Average pairwise correlation is high ({avg_corr:.2f}); "
                f"consider adding uncorrelated assets for better diversification."
            )

    concentrated = rc_df[rc_df["pct_contribution"] > 40]
    if len(concentrated) > 0:
        names_str = ", ".join(concentrated["ticker"].tolist())
        insights.append(
            f"Concentration risk: {names_str} contributes "
            f">{40}% of portfolio risk despite its weight."
        )

    if regime_summary is not None:
        bear_pct = regime_summary.get("bear_fraction", 0)
        if bear_pct > 0.3:
            insights.append(
                f"Bear regime detected {bear_pct:.0%} of the time — "
                f"the market has been volatile. Regime-aware simulation recommended."
            )
        else:
            insights.append(
                f"Market has been calm (bear regime only {bear_pct:.0%} of days). "
                f"Regime switching will capture tail risk that static models miss."
            )

    return insights


def compute_all_metrics(
    paths: np.ndarray,
    initial_value: float,
    confidence: float = 0.95,
    n_years: float = 1.0,
    risk_free_rate: float = 0.04,
) -> dict:
    """Return a dictionary of all risk metrics."""
    terminals = paths[:, -1]
    dd = max_drawdown(paths)
    return {
        "VaR": round(value_at_risk(terminals, initial_value, confidence), 2),
        "CVaR": round(conditional_var(terminals, initial_value, confidence), 2),
        "Max_Drawdown_Mean": round(float(dd.mean()), 4),
        "Max_Drawdown_95th": round(float(np.percentile(dd, 95)), 4),
        "Sharpe": round(sharpe_ratio(terminals, initial_value, n_years, risk_free_rate), 4),
        "Sortino": round(sortino_ratio(terminals, initial_value, n_years, risk_free_rate), 4),
    }
