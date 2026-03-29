"""
Interactive Streamlit dashboard for the Monte Carlo portfolio simulator.

Upgrades:
  1. Multi-asset correlated simulation (Cholesky decomposition)
  2. Factor insight layer (correlation heatmap, risk contribution, text insights)
  3. Regime awareness (bull / bear detection with Markov-switching simulation)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
from pandas.tseries.offsets import BDay

from src.data_loader import fetch_stock_data, compute_returns
from src.portfolio import Portfolio
from src.simulation import MonteCarloSimulator
from src.risk_metrics import (
    compute_all_metrics, max_drawdown, value_at_risk,
    risk_contribution, generate_insights,
)
from src.visualization import (
    plot_simulation_paths,
    plot_terminal_distribution,
    plot_drawdown_distribution,
    plot_risk_summary,
    plot_correlation_heatmap,
    plot_risk_contribution,
    plot_regime_history,
    plot_regime_comparison,
)
from src.regime import RegimeDetector

st.set_page_config(page_title="Monte Carlo Portfolio Simulator", layout="wide")
st.title("Monte Carlo Portfolio Simulator")

# ── Sidebar controls ──────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")

    tickers_input = st.text_input(
        "Tickers (comma-separated)", "AAPL, MSFT, GOOG, AMZN",
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    period = st.selectbox("Historical period", ["1y", "2y", "3y", "5y", "10y"], index=3)

    st.subheader("Portfolio Weights")
    weights_mode = st.radio("Weight scheme", ["Equal weight", "Custom"])
    custom_weights = None
    if weights_mode == "Custom":
        raw = st.text_input(
            "Weights (comma-separated, must sum to 1)",
            ", ".join([f"{1/len(tickers):.4f}"] * len(tickers)),
        )
        try:
            custom_weights = np.array([float(w) for w in raw.split(",")])
        except ValueError:
            st.error("Enter numeric weights separated by commas.")

    st.subheader("Simulation Parameters")
    n_simulations = st.slider("Number of simulations", 500, 50_000, 10_000, step=500)
    n_days = st.slider("Forecast horizon (trading days)", 21, 756, 252)
    initial_value = st.number_input("Initial portfolio value ($)", value=100_000, step=10_000)
    seed = st.number_input("Random seed (0 = random)", value=42, step=1)

    st.subheader("Regime Switching")
    enable_regime = st.toggle("Enable regime-aware simulation", value=False)
    regime_window = st.slider("Rolling vol window (days)", 20, 120, 60, disabled=not enable_regime)
    regime_quantile = st.slider("Bear threshold quantile", 0.5, 0.95, 0.75, 0.05, disabled=not enable_regime)

    run = st.button("Run Simulation", type="primary", use_container_width=True)

# ── Main area ─────────────────────────────────────────────────────────
if run:
    with st.spinner("Fetching market data..."):
        prices = fetch_stock_data(tickers, period=period)
        returns = compute_returns(prices)

    portfolio = Portfolio(tickers, custom_weights)
    st.success(f"Portfolio: {portfolio}")

    # ── Regime detection ──────────────────────────────────────────────
    regime_params = None
    detector = None
    if enable_regime:
        with st.spinner("Detecting market regimes..."):
            detector = RegimeDetector(
                returns, tickers,
                window=regime_window,
                quantile_threshold=regime_quantile,
            )
            regime_params = detector.estimate_regime_params()

    # ── Run simulation ────────────────────────────────────────────────
    sim = MonteCarloSimulator(
        portfolio=portfolio,
        returns=returns,
        n_simulations=n_simulations,
        n_days=n_days,
        initial_value=initial_value,
        seed=seed if seed != 0 else None,
        regime_params=regime_params,
    )

    with st.spinner(f"Running {n_simulations:,} correlated simulations..."):
        paths = sim.run()

    last_data_date = prices.index[-1]
    forecast_end_date = last_data_date + BDay(n_days)

    # ── Top-level metrics ─────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    sim_summary = sim.summary(paths)
    col1.metric("Mean Terminal Value", f"${sim_summary['mean']:,.0f}")
    col2.metric("Median Terminal Value", f"${sim_summary['median']:,.0f}")
    col3.metric(
        f"Probability of Loss by {forecast_end_date.strftime('%b %d, %Y')}",
        f"{sim_summary['prob_loss']:.1%}",
    )

    mode_label = "Regime-switching (Cholesky)" if enable_regime else "Correlated GBM (Cholesky)"
    st.caption(
        f"**Model:** {mode_label} · "
        f"Data through **{last_data_date.strftime('%b %d, %Y')}** · "
        f"Forecast: **{n_days}** trading days → ~**{forecast_end_date.strftime('%b %d, %Y')}**"
    )

    # ── Simulation paths ──────────────────────────────────────────────
    st.plotly_chart(plot_simulation_paths(paths), use_container_width=True)

    metrics = compute_all_metrics(paths, initial_value, n_years=n_days / 252)
    left, right = st.columns(2)

    with left:
        var_val = value_at_risk(paths[:, -1], initial_value)
        st.plotly_chart(
            plot_terminal_distribution(paths[:, -1], initial_value, var_val),
            use_container_width=True,
        )
    with right:
        dd = max_drawdown(paths)
        st.plotly_chart(plot_drawdown_distribution(dd), use_container_width=True)

    st.subheader("Risk Metrics")
    st.plotly_chart(plot_risk_summary(metrics), use_container_width=True)

    # ── Factor Insight Layer ──────────────────────────────────────────
    st.divider()
    st.subheader("Portfolio Factor Insights")

    corr_df = portfolio.correlation_matrix(returns)
    cov_ann = portfolio.covariance_matrix(returns)
    rc_df = risk_contribution(portfolio.weights, cov_ann.values, tickers)

    col_corr, col_rc = st.columns(2)
    with col_corr:
        st.plotly_chart(plot_correlation_heatmap(corr_df), use_container_width=True)
    with col_rc:
        st.plotly_chart(plot_risk_contribution(rc_df), use_container_width=True)

    regime_sum = detector.regime_summary() if detector else None
    insights = generate_insights(
        tickers, corr_df.values, rc_df, regime_summary=regime_sum,
    )

    st.subheader("Key Insights")
    for insight in insights:
        st.markdown(f"- {insight}")

    # ── Regime Analysis ───────────────────────────────────────────────
    if detector is not None:
        st.divider()
        st.subheader("Regime Analysis")

        r_summary = detector.regime_summary()
        c1, c2, c3 = st.columns(3)
        c1.metric("Volatility Threshold", f"{r_summary['threshold_annualised_vol']:.2%}")
        c2.metric("Bull Days", f"{r_summary['bull_days']} ({r_summary['bull_fraction']:.0%})")
        c3.metric("Bear Days", f"{r_summary['bear_days']} ({r_summary['bear_fraction']:.0%})")

        st.plotly_chart(
            plot_regime_history(
                detector.rolling_vol_series(),
                detector.regime_series(),
                detector.threshold,
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_regime_comparison(regime_params, tickers),
            use_container_width=True,
        )

        with st.expander("Markov Transition Matrix"):
            tm = regime_params["transition_matrix"]
            st.markdown(
                f"| | → Bull | → Bear |\n"
                f"|---|---|---|\n"
                f"| **Bull** | {tm[0,0]:.3f} | {tm[0,1]:.3f} |\n"
                f"| **Bear** | {tm[1,0]:.3f} | {tm[1,1]:.3f} |"
            )

    # ── Raw data ──────────────────────────────────────────────────────
    with st.expander("Raw metrics"):
        st.json(metrics)
        st.json(sim_summary)
        if detector:
            st.json(detector.regime_summary())

else:
    st.info("Configure the parameters on the sidebar and click **Run Simulation**.")
