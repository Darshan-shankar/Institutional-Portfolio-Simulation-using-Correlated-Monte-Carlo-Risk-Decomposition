"""
CLI entry-point: run a correlated multi-asset Monte Carlo simulation
with optional regime-switching, and print results + insights.
"""

import argparse
import numpy as np

from src.data_loader import fetch_stock_data, compute_returns, save_prices
from src.portfolio import Portfolio
from src.simulation import MonteCarloSimulator
from src.risk_metrics import compute_all_metrics, risk_contribution, generate_insights
from src.regime import RegimeDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monte Carlo Portfolio Simulator")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOG", "AMZN"])
    parser.add_argument("--weights", nargs="+", type=float, default=None,
                        help="Portfolio weights (must sum to 1). Defaults to equal weight.")
    parser.add_argument("--period", default="5y", help="Historical look-back period (yfinance format)")
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--days", type=int, default=252, help="Forecast horizon in trading days")
    parser.add_argument("--initial-value", type=float, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", action="store_true", help="Cache downloaded prices to data/")
    parser.add_argument("--regime", action="store_true", help="Enable regime-switching simulation")
    parser.add_argument("--regime-window", type=int, default=60, help="Rolling vol window for regime detection")
    parser.add_argument("--regime-quantile", type=float, default=0.75, help="Bear threshold quantile")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Fetching data for {args.tickers} over {args.period}...")
    prices = fetch_stock_data(args.tickers, period=args.period)

    if args.save:
        path = save_prices(prices)
        print(f"Prices saved to {path}")

    returns = compute_returns(prices)

    weights = np.array(args.weights) if args.weights else None
    portfolio = Portfolio(args.tickers, weights)
    port_summary = portfolio.summary(returns)
    print(f"\n{portfolio}")
    print(f"  Annualised return : {port_summary['annual_return']:.4%}")
    print(f"  Annualised vol    : {port_summary['annual_volatility']:.4%}")

    # ── Correlation matrix ────────────────────────────────────────────
    corr = portfolio.correlation_matrix(returns)
    print("\n-- Correlation Matrix --")
    print(corr.round(3).to_string())

    # ── Risk contribution ─────────────────────────────────────────────
    cov_ann = portfolio.covariance_matrix(returns)
    rc_df = risk_contribution(portfolio.weights, cov_ann.values, args.tickers)
    print("\n-- Risk Contribution --")
    for _, row in rc_df.iterrows():
        print(f"  {row['ticker']:>6s}  weight={row['weight']:.2%}  risk_contribution={row['pct_contribution']:.1f}%")

    # ── Regime detection ──────────────────────────────────────────────
    regime_params = None
    regime_sum = None
    if args.regime:
        print(f"\n-- Regime Detection (window={args.regime_window}, q={args.regime_quantile}) --")
        detector = RegimeDetector(
            returns, args.tickers,
            window=args.regime_window,
            quantile_threshold=args.regime_quantile,
        )
        regime_params = detector.estimate_regime_params()
        regime_sum = detector.regime_summary()
        for k, v in regime_sum.items():
            print(f"  {k:>30s}: {v}")
        print(f"\n  Transition matrix:")
        tm = regime_params["transition_matrix"]
        print(f"    Bull->Bull: {tm[0,0]:.3f}   Bull->Bear: {tm[0,1]:.3f}")
        print(f"    Bear->Bull: {tm[1,0]:.3f}   Bear->Bear: {tm[1,1]:.3f}")

    # ── Simulation ────────────────────────────────────────────────────
    mode = "regime-switching" if args.regime else "correlated GBM"
    sim = MonteCarloSimulator(
        portfolio=portfolio,
        returns=returns,
        n_simulations=args.simulations,
        n_days=args.days,
        initial_value=args.initial_value,
        seed=args.seed,
        regime_params=regime_params,
    )

    print(f"\nRunning {args.simulations:,} {mode} simulations over {args.days} days (Cholesky)...")
    paths = sim.run()

    sim_summary = sim.summary(paths)
    print("\n-- Simulation Summary --")
    for k, v in sim_summary.items():
        print(f"  {k:>18s}: {v:>14,.2f}" if isinstance(v, float) else f"  {k:>18s}: {v}")

    metrics = compute_all_metrics(paths, args.initial_value, n_years=args.days / 252)
    print("\n-- Risk Metrics --")
    for k, v in metrics.items():
        print(f"  {k:>20s}: {v:>14,.4f}" if isinstance(v, float) else f"  {k:>20s}: {v}")

    # ── Insights ──────────────────────────────────────────────────────
    insights = generate_insights(
        args.tickers, corr.values, rc_df, regime_summary=regime_sum,
    )
    print("\n-- Key Insights --")
    for i, insight in enumerate(insights, 1):
        print(f"  {i}. {insight}")


if __name__ == "__main__":
    main()
