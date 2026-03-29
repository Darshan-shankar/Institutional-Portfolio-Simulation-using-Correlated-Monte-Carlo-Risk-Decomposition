# Quant Monte Carlo -- Portfolio Simulator

Multi-asset Monte Carlo simulation engine for equity portfolio risk analysis,
featuring **Cholesky-correlated GBM**, **factor insights**, and **regime-switching**.

## Project Structure

```
quant-monte-carlo/
|-- data/                  # Cached price CSVs
|-- src/
|   |-- data_loader.py     # Fetch & cache market data (yfinance)
|   |-- portfolio.py       # Portfolio weights, covariance, risk contribution
|   |-- simulation.py      # Multi-asset correlated Monte Carlo (Cholesky)
|   |-- risk_metrics.py    # VaR, CVaR, drawdown, Sharpe, Sortino, insights
|   |-- regime.py          # Bull/bear regime detection & Markov transitions
|   |-- visualization.py   # Plotly charts (fan, heatmap, regime, contribution)
|-- dashboard/
|   |-- app.py             # Streamlit interactive dashboard
|-- main.py                # CLI entry-point
|-- requirements.txt
|-- DOCUMENTATION.md       # Full technical documentation
|-- README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# CLI -- correlated simulation
python main.py --tickers AAPL MSFT GOOG --simulations 10000

# CLI -- regime-switching simulation
python main.py --tickers AAPL MSFT GOOG AMZN --regime

# Interactive dashboard
python -m streamlit run dashboard/app.py
```

## Key Features

- **Multi-asset correlated simulation** -- Cholesky decomposition of the covariance matrix preserves pairwise asset correlations
- **Regime-switching** -- detects bull/bear periods via rolling volatility, estimates separate parameters per regime, and simulates with Markov state transitions
- **Factor insights** -- correlation heatmap, per-asset risk contribution, auto-generated text insights
- **Risk metrics** -- VaR, CVaR (Expected Shortfall), max drawdown, Sharpe ratio, Sortino ratio
- **Any Yahoo Finance ticker** -- US stocks, ETFs, international equities, crypto, indices

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--tickers` | AAPL MSFT GOOG AMZN | Space-separated ticker symbols |
| `--weights` | equal | Space-separated weights (must sum to 1) |
| `--period` | 5y | Historical look-back period |
| `--simulations` | 10,000 | Number of Monte Carlo paths |
| `--days` | 252 | Forecast horizon (trading days) |
| `--initial-value` | 100,000 | Starting portfolio value ($) |
| `--seed` | 42 | Random seed (reproducibility) |
| `--save` | off | Cache downloaded prices to `data/` |
| `--regime` | off | Enable regime-switching simulation |
| `--regime-window` | 60 | Rolling volatility window (days) |
| `--regime-quantile` | 0.75 | Bear threshold quantile |

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md) for complete technical documentation including algorithms, mathematical formulas, and file-by-file breakdowns.
