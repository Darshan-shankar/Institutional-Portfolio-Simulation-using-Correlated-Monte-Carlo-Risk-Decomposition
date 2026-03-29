"""
Plotting helpers for Monte Carlo simulation results,
including correlation heatmap, risk contribution, and regime charts.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional, List


DARK = "plotly_dark"


def plot_simulation_paths(
    paths: np.ndarray,
    n_display: int = 200,
    title: str = "Monte Carlo Simulated Portfolio Paths",
) -> go.Figure:
    """Fan chart of simulated paths with median and confidence bands."""
    fig = go.Figure()

    indices = np.linspace(0, paths.shape[0] - 1, min(n_display, paths.shape[0]), dtype=int)
    x = list(range(paths.shape[1]))

    for i in indices:
        fig.add_trace(go.Scatter(
            x=x, y=paths[i], mode="lines",
            line=dict(width=0.3, color="rgba(100,149,237,0.15)"),
            showlegend=False,
        ))

    p5 = np.percentile(paths, 5, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p95 = np.percentile(paths, 95, axis=0)

    fig.add_trace(go.Scatter(x=x, y=p5, mode="lines", name="5th percentile",
                             line=dict(dash="dash", color="orangered")))
    fig.add_trace(go.Scatter(x=x, y=p50, mode="lines", name="Median",
                             line=dict(color="white", width=2)))
    fig.add_trace(go.Scatter(x=x, y=p95, mode="lines", name="95th percentile",
                             line=dict(dash="dash", color="limegreen")))

    fig.update_layout(
        title=title, xaxis_title="Trading Days", yaxis_title="Portfolio Value ($)",
        template=DARK, height=500,
    )
    return fig


def plot_terminal_distribution(
    terminal_values: np.ndarray,
    initial_value: float,
    var_value: Optional[float] = None,
    title: str = "Distribution of Terminal Portfolio Values",
) -> go.Figure:
    """Histogram of terminal values with optional VaR line."""
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=terminal_values, nbinsx=100,
        marker_color="cornflowerblue", opacity=0.75, name="Terminal Values",
    ))

    fig.add_vline(x=initial_value, line_dash="dash", line_color="white",
                  annotation_text="Initial", annotation_position="top left")

    if var_value is not None:
        var_line = initial_value - var_value
        fig.add_vline(x=var_line, line_dash="dot", line_color="red",
                      annotation_text=f"VaR 95%: ${var_value:,.0f}", annotation_position="top right")

    fig.update_layout(
        title=title, xaxis_title="Portfolio Value ($)", yaxis_title="Frequency",
        template=DARK, height=400,
    )
    return fig


def plot_drawdown_distribution(
    drawdowns: np.ndarray,
    title: str = "Maximum Drawdown Distribution",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=drawdowns * 100, nbinsx=80,
        marker_color="salmon", opacity=0.75, name="Max Drawdown %",
    ))
    fig.update_layout(
        title=title, xaxis_title="Max Drawdown (%)", yaxis_title="Frequency",
        template=DARK, height=400,
    )
    return fig


def plot_risk_summary(metrics: dict) -> go.Figure:
    """Horizontal bar chart of key risk metrics."""
    labels = list(metrics.keys())
    values = list(metrics.values())

    n = len(labels)
    colors = ["#ef5350", "#ef5350", "#ffa726", "#ffa726", "#66bb6a", "#66bb6a"]
    if n > len(colors):
        colors = colors + ["#42a5f5"] * (n - len(colors))

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=colors[:n],
    ))
    fig.update_layout(
        title="Risk Metrics Summary", template=DARK, height=350,
        xaxis_title="Value", yaxis=dict(autorange="reversed"),
    )
    return fig


# ── Upgrade #2: Factor Insight charts ─────────────────────────────────

def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Asset Correlation Matrix",
) -> go.Figure:
    """Annotated heatmap of pairwise asset correlations."""
    tickers = list(corr_matrix.columns)
    z = corr_matrix.values

    text = [[f"{z[i][j]:.2f}" for j in range(len(tickers))] for i in range(len(tickers))]

    fig = go.Figure(go.Heatmap(
        z=z, x=tickers, y=tickers,
        text=text, texttemplate="%{text}",
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        colorbar=dict(title="ρ"),
    ))
    fig.update_layout(
        title=title, template=DARK, height=450,
        xaxis=dict(side="bottom"), yaxis=dict(autorange="reversed"),
    )
    return fig


def plot_risk_contribution(
    rc_df: pd.DataFrame,
    title: str = "Risk Contribution by Asset",
) -> go.Figure:
    """Donut + bar combo showing each asset's % risk contribution."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=rc_df["ticker"],
        y=rc_df["pct_contribution"],
        marker_color=px.colors.qualitative.Set2[:len(rc_df)],
        text=[f"{v:.1f}%" for v in rc_df["pct_contribution"]],
        textposition="outside",
        name="Risk %",
    ))

    fig.add_trace(go.Bar(
        x=rc_df["ticker"],
        y=rc_df["weight"] * 100,
        marker_color="rgba(255,255,255,0.3)",
        text=[f"{v:.1f}%" for v in rc_df["weight"] * 100],
        textposition="outside",
        name="Weight %",
    ))

    fig.update_layout(
        title=title, template=DARK, height=400,
        barmode="group",
        yaxis_title="Percentage (%)",
        xaxis_title="Asset",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── Upgrade #3: Regime charts ────────────────────────────────────────

def plot_regime_history(
    rolling_vol: pd.Series,
    regimes: pd.Series,
    threshold: float,
    title: str = "Historical Regime Classification",
) -> go.Figure:
    """Rolling volatility with bull/bear shading."""
    fig = go.Figure()

    bull_vol = rolling_vol.copy()
    bear_vol = rolling_vol.copy()
    bull_vol[regimes == "bear"] = np.nan
    bear_vol[regimes == "bull"] = np.nan

    fig.add_trace(go.Scatter(
        x=bull_vol.index, y=bull_vol.values,
        mode="lines", name="Bull regime",
        line=dict(color="limegreen", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=bear_vol.index, y=bear_vol.values,
        mode="lines", name="Bear regime",
        line=dict(color="orangered", width=1),
    ))

    fig.add_hline(
        y=threshold, line_dash="dash", line_color="yellow",
        annotation_text=f"Threshold: {threshold:.2%}",
        annotation_position="top left",
    )

    fig.update_layout(
        title=title, template=DARK, height=350,
        xaxis_title="Date", yaxis_title="Annualised Rolling Volatility",
        yaxis_tickformat=".0%",
    )
    return fig


def plot_regime_comparison(
    regime_params: dict,
    tickers: List[str],
    title: str = "Bull vs Bear — Daily Mean Return by Asset",
) -> go.Figure:
    """Grouped bar chart comparing bull vs bear mean returns."""
    bull_mu = regime_params["bull"]["mu"] * 252 * 100
    bear_mu = regime_params["bear"]["mu"] * 252 * 100

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=tickers, y=bull_mu, name="Bull (annualised %)",
        marker_color="limegreen",
    ))
    fig.add_trace(go.Bar(
        x=tickers, y=bear_mu, name="Bear (annualised %)",
        marker_color="orangered",
    ))
    fig.update_layout(
        title=title, template=DARK, height=380,
        barmode="group", yaxis_title="Annualised Return (%)",
    )
    return fig
