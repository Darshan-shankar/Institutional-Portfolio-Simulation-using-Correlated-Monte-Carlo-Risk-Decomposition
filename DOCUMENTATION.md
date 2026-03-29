# Quant Monte Carlo -- Complete Project Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture & Data Flow](#2-architecture--data-flow)
3. [File-by-File Breakdown](#3-file-by-file-breakdown)
   - 3.1 [src/data_loader.py](#31-srcdataloaderpy--market-data-pipeline)
   - 3.2 [src/portfolio.py](#32-srcportfoliopy--portfolio-construction)
   - 3.3 [src/simulation.py](#33-srcsimulationpy--monte-carlo-engine-cholesky)
   - 3.4 [src/risk_metrics.py](#34-srcriskmetricspy--risk--performance-metrics)
   - 3.5 [src/regime.py](#35-srcregimepy--regime-detection)
   - 3.6 [src/visualization.py](#36-srcvisualizationpy--chart-generation)
   - 3.7 [dashboard/app.py](#37-dashboardapppy--streamlit-web-dashboard)
   - 3.8 [main.py](#38-mainpy--command-line-interface)
4. [Algorithms & Mathematical Foundations](#4-algorithms--mathematical-foundations)
   - 4.1 [Geometric Brownian Motion (GBM)](#41-geometric-brownian-motion-gbm)
   - 4.2 [Cholesky Decomposition for Correlated Assets](#42-cholesky-decomposition-for-correlated-assets)
   - 4.3 [Regime-Switching via Markov Chains](#43-regime-switching-via-markov-chains)
   - 4.4 [Risk Metrics Formulas](#44-risk-metrics-formulas)
5. [Dashboard Features](#5-dashboard-features)
6. [CLI Reference](#6-cli-reference)
7. [Dependencies](#7-dependencies)

---

## 1. Project Overview

This project is a **quantitative Monte Carlo simulation engine** for equity portfolio risk analysis. It downloads real historical stock data, constructs a weighted multi-asset portfolio, and simulates thousands of possible future price paths using **correlated Geometric Brownian Motion** with **Cholesky decomposition**.

The simulator supports two modes:

- **Correlated GBM** -- assets are simulated jointly using the full covariance structure
- **Regime-switching GBM** -- market regimes (bull/bear) are detected from history and the simulation draws from different parameter sets depending on the current regime, with Markov-chain state transitions

The project provides both a **CLI** (`main.py`) and an **interactive Streamlit dashboard** (`dashboard/app.py`).

### Project Structure

```
quant-monte-carlo/
|-- data/                  # Cached price CSVs
|-- src/
|   |-- __init__.py        # Package exports
|   |-- data_loader.py     # Fetch & cache market data (yfinance)
|   |-- portfolio.py       # Portfolio weights, covariance, risk contribution
|   |-- simulation.py      # Multi-asset correlated Monte Carlo engine (Cholesky)
|   |-- risk_metrics.py    # VaR, CVaR, drawdown, Sharpe, Sortino, insights
|   |-- regime.py          # Bull/bear regime detection & Markov transitions
|   |-- visualization.py   # Plotly charts (fan, heatmap, regime, risk contrib)
|-- dashboard/
|   |-- app.py             # Streamlit interactive dashboard
|-- main.py                # CLI entry-point
|-- requirements.txt
|-- README.md
|-- DOCUMENTATION.md       # This file
```

---

## 2. Architecture & Data Flow

```
Yahoo Finance API
       |
       v
  data_loader.py     Fetch prices --> compute log returns
       |
       +-----------------------------+
       |                             |
       v                             v
  portfolio.py               regime.py (optional)
  - Weights                  - Rolling volatility
  - Covariance matrix        - Bull/bear classification
  - Correlation matrix       - Per-regime mu, cov
  - Risk contribution        - Markov transition matrix
       |                             |
       +-------------+---------------+
                     |
                     v
             simulation.py
             - mu vector (N,)
             - Covariance matrix (N, N)
             - Cholesky decomposition: cov = L * L^T
             - Correlated GBM per asset
             - Optional regime switching
                     |
                     v
            risk_metrics.py
            - VaR, CVaR
            - Max drawdown
            - Sharpe, Sortino
            - Risk contribution table
            - Auto-generated text insights
                     |
                     v
           visualization.py
           - Fan chart of paths
           - Terminal value histogram
           - Drawdown distribution
           - Correlation heatmap
           - Risk contribution bar chart
           - Regime history chart
           - Bull vs bear comparison
                     |
                     v
      dashboard/app.py  OR  main.py
      (present results to user)
```

---

## 3. File-by-File Breakdown

### 3.1 `src/data_loader.py` -- Market Data Pipeline

**Purpose:** Fetch, transform, cache, and reload historical stock price data.

| Function | What It Does | Algorithm / Technique |
|---|---|---|
| `fetch_stock_data()` | Downloads adjusted close prices from Yahoo Finance for any list of valid tickers over a configurable period (1y, 2y, 5y, custom dates, etc.) | Yahoo Finance REST API via the `yfinance` library (`yf.download`). Handles both single-ticker and multi-ticker MultiIndex responses. |
| `compute_returns()` | Converts a price DataFrame into a returns DataFrame | **Log returns (default):** `r_t = ln(P_t / P_{t-1})` -- preferred because they are time-additive and approximately normally distributed. Also supports **simple returns:** `r_t = (P_t - P_{t-1}) / P_{t-1}` |
| `save_prices()` | Caches price data to a CSV file in the `data/` directory | Pandas CSV serialisation |
| `load_prices()` | Reloads previously cached CSV data | Pandas CSV reader with datetime index parsing |

**Why log returns?**
Log returns are the mathematical foundation for GBM. They are:
- Additive over time (you can sum daily log returns to get the total period return)
- Better approximate a normal distribution (the core assumption of the simulation)
- Prevent prices from going negative (since exp(x) > 0 for all x)

---

### 3.2 `src/portfolio.py` -- Portfolio Construction

**Purpose:** Define which assets are in the portfolio, how they are weighted, and compute portfolio-level statistics.

| Method | What It Does | Formula |
|---|---|---|
| `__init__()` | Accepts tickers and optional weights. Defaults to **equal weighting** (1/N) | `w_i = 1/N` |
| `_validate_weights()` | Ensures weights have the correct shape and sum to 1.0 | Validation with `np.isclose` |
| `covariance_matrix()` | Computes annualised covariance matrix from daily returns | `Cov_annual = Cov_daily * 252` |
| `correlation_matrix()` | Computes pairwise Pearson correlation matrix | Standard pandas `.corr()` |
| `expected_return()` | Portfolio expected return from mean asset returns | `mu_p = w^T * mu` |
| `expected_volatility()` | Portfolio standard deviation from covariance matrix | `sigma_p = sqrt(w^T * Sigma * w)` |
| `risk_contribution()` | Marginal risk contribution of each asset as a fraction of total variance | `RC_i = w_i * (Sigma * w)_i / (w^T * Sigma * w)` |
| `portfolio_returns()` | Computes the daily weighted-sum return series | `R_p(t) = sum(w_i * R_i(t))` |
| `summary()` | Annualises return and volatility, computes Sharpe ratio and risk contributions | See formulas above |

---

### 3.3 `src/simulation.py` -- Monte Carlo Engine (Cholesky)

**Purpose:** The core engine. Generates thousands of simulated future portfolio value paths using **multi-asset correlated Geometric Brownian Motion**.

#### Class: `MonteCarloSimulator`

**Constructor (`__init__`):**
- Extracts the mean return vector `mu_vec` (N,) from historical returns
- Computes the full covariance matrix `cov_matrix` (N, N)
- Performs **Cholesky decomposition**: `cov = L * L^T` where L is lower-triangular
- Accepts optional `regime_params` dict for regime-switching mode

**Core Method: `run()`**

Standard correlated GBM mode:

1. Draw independent standard normals: `z ~ N(0, I)` with shape `(n_sims, n_days, n_assets)`
2. Correlate them: `epsilon = z @ L^T` (matrix multiply by Cholesky factor)
3. Per-asset drift-adjusted log-return: `r_i = (mu_i - 0.5 * sigma_i^2) + epsilon_i`
4. Cumulate log returns over days: `cumsum` along time axis
5. Convert to prices: `asset_prices = exp(cumulative_log_returns)`
6. Apply portfolio weights: `portfolio_value = sum(w_i * asset_price_i) * initial_value`

Returns shape `(n_simulations, n_days + 1)`.

**Regime-Switching Mode: `_run_regime_switching()`**

When `regime_params` is provided:

1. Compute separate Cholesky factors: `L_bull` from bull covariance, `L_bear` from bear covariance
2. Initialise each simulation's state (bull or bear) based on historical regime proportions
3. For each trading day:
   - Draw random normals for all simulations
   - Apply `L_bull` to bull-state simulations, `L_bear` to bear-state simulations
   - Use the appropriate drift (bull or bear mu)
   - Transition states using Markov probabilities: `P(stay_bull)`, `P(stay_bear)`
4. Accumulate and exponentiate as in standard mode

| Method | What It Does |
|---|---|
| `_simulate_block()` | Generate correlated log-returns for a block of (sims x days x assets) |
| `run()` | Full simulation -- dispatches to standard or regime-switching |
| `_run_regime_switching()` | Day-by-day simulation with Markov regime transitions |
| `run_asset_paths()` | Return individual asset price paths (for contribution analysis) |
| `terminal_values()` | Extract the final-day portfolio value from each simulation |
| `summary()` | Compute mean, median, std, min, max, percentiles (5/25/75/95), probability of loss |

---

### 3.4 `src/risk_metrics.py` -- Risk & Performance Metrics

**Purpose:** Quantify the risk profile of simulated outcomes and generate human-readable insights.

#### Risk Metric Functions

| Function | Metric | Formula / Technique |
|---|---|---|
| `value_at_risk()` | **VaR (95%)** | Compute `loss = initial - terminal` for each simulation, take the 95th percentile. "We are 95% confident the loss will not exceed this amount." |
| `conditional_var()` | **CVaR / Expected Shortfall** | Mean of all losses that exceed the VaR threshold. "If things go really bad, how bad on average?" |
| `max_drawdown()` | **Maximum Drawdown** | Running max via `np.maximum.accumulate`, then `(peak - current) / peak`. Largest peak-to-trough decline per path. |
| `sharpe_ratio()` | **Sharpe Ratio** | `Sharpe = E[R_p - R_f] / std(R_p - R_f)`, annualised from terminal values. Higher = better risk-adjusted return. |
| `sortino_ratio()` | **Sortino Ratio** | Like Sharpe but denominator uses only negative excess returns: `sqrt(E[min(excess, 0)^2])`. More favourable for strategies with asymmetric upside. |
| `compute_all_metrics()` | All of the above in one dictionary | Convenience wrapper |

#### Factor Insight Functions

| Function | What It Does |
|---|---|
| `risk_contribution()` | Computes `RC_i = w_i * (Sigma * w)_i / (w^T * Sigma * w)` for each asset. Returns a DataFrame with ticker, weight, marginal risk, and percentage contribution. |
| `generate_insights()` | Auto-generates plain-English insights by analysing: (1) which asset dominates risk, (2) strongest pairwise correlation and whether it is dangerously high, (3) average correlation level, (4) concentration risk, (5) regime characteristics. |

**Example generated insights:**
- "Risk is dominated by AMZN (30.4% of total portfolio variance)."
- "Strongest correlation: MSFT-AMZN (r = 0.64). Drawdowns will cluster when these move together."
- "Market has been calm (bear regime only 25% of days). Regime switching will capture tail risk that static models miss."

---

### 3.5 `src/regime.py` -- Regime Detection

**Purpose:** Classify historical market periods as **bull** or **bear** based on rolling volatility, estimate separate statistical parameters for each regime, and compute Markov transition probabilities.

#### Class: `RegimeDetector`

**Constructor:**
1. Computes the equal-weighted average daily return across all assets
2. Calculates rolling annualised volatility: `rolling_std * sqrt(252)` over a configurable window (default 60 days)
3. Sets the bear threshold at the `quantile_threshold` (default 75th percentile) of the rolling vol distribution
4. Classifies each day: `bull` if vol <= threshold, `bear` if vol > threshold

| Method | What It Does |
|---|---|
| `_classify()` | Assign "bull" or "bear" label to each date based on the rolling vol vs threshold |
| `regime_summary()` | Return dict with threshold value, bull/bear day counts and fractions |
| `estimate_regime_params()` | Compute separate mu vector and covariance matrix for bull days and bear days. Also estimates the Markov transition matrix. |
| `_transition_matrix()` | Count observed regime transitions to estimate 2x2 matrix: `T[i,j] = P(state_{t+1} = j | state_t = i)` where 0 = bull, 1 = bear |
| `_ensure_positive_definite()` | Nudge eigenvalues of covariance matrices to guarantee Cholesky decomposition will succeed (necessary when regime subsamples are small) |
| `rolling_vol_series()` | Return the rolling volatility pandas Series for plotting |
| `regime_series()` | Return the bull/bear label pandas Series for plotting |

**Transition Matrix Example:**
```
              -> Bull    -> Bear
Bull ->       0.998      0.002
Bear ->       0.007      0.993
```
Interpretation: Once in a bull market, there is a 99.8% chance of staying in bull the next day. Bear markets are also "sticky" (99.3% stay). Transitions are rare but impactful.

---

### 3.6 `src/visualization.py` -- Chart Generation

**Purpose:** Produce interactive Plotly charts for the dashboard and analysis.

All charts use the `plotly_dark` theme.

#### Original Charts

| Function | Chart Type | What It Shows |
|---|---|---|
| `plot_simulation_paths()` | Fan chart (line plot) | Up to 200 individual simulated portfolio paths as faint blue lines, overlaid with 5th percentile (red dashed), median (white solid), and 95th percentile (green dashed) bands |
| `plot_terminal_distribution()` | Histogram | Distribution of final portfolio values. White dashed line = initial value. Red dotted line = 95% VaR boundary. |
| `plot_drawdown_distribution()` | Histogram | Distribution of maximum drawdown percentages across all simulations |
| `plot_risk_summary()` | Horizontal bar chart | All 6 risk metrics colour-coded: red (VaR/CVaR), orange (drawdown), green (Sharpe/Sortino) |

#### Factor Insight Charts (Upgrade #2)

| Function | Chart Type | What It Shows |
|---|---|---|
| `plot_correlation_heatmap()` | Annotated heatmap | Pairwise asset correlation matrix with colour scale from -1 (blue) to +1 (red). Each cell displays the correlation value. |
| `plot_risk_contribution()` | Grouped bar chart | Side-by-side comparison of each asset's portfolio weight % vs its risk contribution %. Reveals when an asset contributes more risk than its weight suggests. |

#### Regime Charts (Upgrade #3)

| Function | Chart Type | What It Shows |
|---|---|---|
| `plot_regime_history()` | Time series with colour coding | Rolling annualised volatility plotted over time. Green = bull periods, red = bear periods. Yellow dashed line = detection threshold. |
| `plot_regime_comparison()` | Grouped bar chart | Bull vs bear annualised mean return for each asset. Shows how dramatically returns differ between regimes. |

---

### 3.7 `dashboard/app.py` -- Streamlit Web Dashboard

**Purpose:** Interactive browser-based UI that ties all modules together.

#### Sidebar Controls

| Control | Description |
|---|---|
| Tickers | Any Yahoo Finance symbol, comma-separated |
| Historical period | 1y, 2y, 3y, 5y, 10y |
| Weight scheme | Equal weight or custom (must sum to 1) |
| Number of simulations | 500 to 50,000 (slider) |
| Forecast horizon | 21 to 756 trading days |
| Initial portfolio value | Dollar amount |
| Random seed | For reproducibility (0 = random) |
| Regime switching toggle | Enable/disable regime-aware simulation |
| Rolling vol window | 20-120 days (for regime detection) |
| Bear threshold quantile | 0.50-0.95 (higher = fewer bear days) |

#### Dashboard Sections (top to bottom)

1. **Top Metrics** -- Mean terminal value, median terminal value, probability of loss (with forecast end date)
2. **Model Caption** -- Shows which model is active (Correlated GBM or Regime-switching), data range, and forecast target date
3. **Simulation Fan Chart** -- 200 sample paths with percentile bands
4. **Terminal Distribution + Drawdown** -- Side-by-side histograms
5. **Risk Metrics Summary** -- Horizontal bar chart of VaR, CVaR, drawdown, Sharpe, Sortino
6. **Portfolio Factor Insights** -- Correlation heatmap + risk contribution chart + auto-generated text insights
7. **Regime Analysis** (if enabled) -- Volatility threshold metric, bull/bear day counts, regime history chart, bull vs bear return comparison, Markov transition matrix
8. **Raw Metrics** -- Expandable JSON of all computed values

---

### 3.8 `main.py` -- Command-Line Interface

**Purpose:** Run everything from the terminal without a browser.

**Pipeline:**
1. Fetch prices from Yahoo Finance
2. Compute log returns
3. Build portfolio (equal or custom weights)
4. Print annualised return and volatility
5. Print full correlation matrix
6. Print risk contribution per asset
7. (Optional) Detect regimes and print regime summary + transition matrix
8. Run Monte Carlo simulation (correlated GBM or regime-switching)
9. Print simulation summary (mean, median, percentiles, prob of loss)
10. Print risk metrics (VaR, CVaR, drawdown, Sharpe, Sortino)
11. Print auto-generated key insights

---

## 4. Algorithms & Mathematical Foundations

### 4.1 Geometric Brownian Motion (GBM)

The standard model for equity price dynamics. Each asset's price follows:

```
S(t) = S(0) * exp[(mu - sigma^2/2) * t + sigma * W(t)]
```

Where:
- `S(0)` = initial price
- `mu` = expected daily log return (drift)
- `sigma` = daily standard deviation of log returns (volatility)
- `W(t)` = Wiener process (cumulative standard normal random walk)
- `mu - sigma^2/2` = Ito-corrected drift (ensures E[S(t)] = S(0) * exp(mu * t))

**Discretised (daily steps):**
```
ln(S(t+1)/S(t)) = (mu - sigma^2/2) + sigma * z,    z ~ N(0, 1)
```

### 4.2 Cholesky Decomposition for Correlated Assets

**The problem:** If you simulate each asset independently, you lose the correlation structure. AAPL and MSFT crashing together during a tech selloff would never be captured.

**The solution:** Use the full covariance matrix and Cholesky decomposition.

Given N assets with covariance matrix Sigma (N x N), the Cholesky decomposition finds a lower-triangular matrix L such that:

```
Sigma = L * L^T
```

To generate correlated returns:

1. Draw N independent standard normals: `z ~ N(0, I_N)`
2. Transform: `epsilon = L * z`
3. Now `epsilon` has covariance `E[epsilon * epsilon^T] = L * I * L^T = Sigma`

Each asset's daily log return becomes:
```
r_i = (mu_i - 0.5 * sigma_i^2) + epsilon_i
```

where `epsilon_i` is the i-th component of the correlated shock vector.

**Why this matters for interviews:**

> "How do you handle correlation between assets?"
>
> "We estimate the full N x N covariance matrix from historical returns, Cholesky-decompose
> it into L * L^T, and generate correlated multivariate normal shocks by multiplying independent
> standard normals by L. This preserves the exact pairwise correlation structure during simulation."

### 4.3 Regime-Switching via Markov Chains

**The problem:** Markets alternate between calm (bull) and volatile (bear) periods. A constant mu and Sigma averages over both, underestimating tail risk.

**The solution:** Two-state Markov-switching model.

**Step 1 -- Detection:**
- Compute rolling annualised volatility over a window (default 60 days)
- Set threshold at the 75th percentile of the rolling vol distribution
- Days with vol > threshold are classified as "bear"; the rest as "bull"

**Step 2 -- Parameter Estimation:**
- Estimate separate `mu_bull`, `Sigma_bull` from bull-period returns
- Estimate separate `mu_bear`, `Sigma_bear` from bear-period returns
- Count transitions between states to build a 2x2 transition matrix:

```
T[i, j] = P(state_{t+1} = j | state_t = i)

         -> Bull    -> Bear
Bull ->   p_bb      1 - p_bb
Bear ->   1 - p_rr  p_rr
```

**Step 3 -- Simulation:**
- Each simulation starts in bull or bear (proportional to historical frequencies)
- Each day:
  - Draw correlated shocks using the current regime's Cholesky factor
  - Apply the current regime's drift
  - Transition to the next state with probability from the Markov matrix

**Effect on results:** Regime-switching produces fatter tails, higher VaR/CVaR, and more realistic drawdown distributions compared to static parameter models.

### 4.4 Risk Metrics Formulas

**Value at Risk (VaR) at confidence level alpha:**
```
VaR_alpha = Percentile(loss, alpha * 100)
where loss = initial_value - terminal_value
```
Interpretation: "There is an alpha% probability that the loss will not exceed VaR."

**Conditional VaR (CVaR) / Expected Shortfall:**
```
CVaR_alpha = E[loss | loss >= VaR_alpha]
```
Interpretation: "If we are in the worst (1-alpha)% of scenarios, the average loss is CVaR."

**Maximum Drawdown:**
```
running_max(t) = max(S(0), S(1), ..., S(t))
drawdown(t)    = (running_max(t) - S(t)) / running_max(t)
max_drawdown   = max(drawdown(t)) over all t
```

**Sharpe Ratio (annualised):**
```
Sharpe = E[R_p - R_f] / std(R_p - R_f)
```
where R_f = risk-free rate (default 4%)

**Sortino Ratio (annualised):**
```
Sortino = E[R_p - R_f] / downside_std
downside_std = sqrt(E[min(R_p - R_f, 0)^2])
```
Only penalises downside volatility, ignoring upside variance.

**Marginal Risk Contribution:**
```
RC_i = w_i * (Sigma * w)_i / (w^T * Sigma * w)

Sum of all RC_i = 1.0 (100% of portfolio risk)
```
Reveals which assets contribute disproportionately to overall portfolio risk relative to their weight.

---

## 5. Dashboard Features

| Section | Description |
|---|---|
| Top Metrics | Mean/median terminal value, probability of loss with target date |
| Fan Chart | 200 sampled simulation paths with 5th/50th/95th percentile overlay |
| Terminal Distribution | Histogram with initial value line and VaR boundary |
| Drawdown Distribution | Histogram of max drawdown across all simulations |
| Risk Metrics Bar | Horizontal colour-coded bar chart of all 6 metrics |
| Correlation Heatmap | NxN annotated heatmap of pairwise asset correlations |
| Risk Contribution | Grouped bar chart: weight % vs risk contribution % per asset |
| Key Insights | Auto-generated bullet points about risk drivers and diversification |
| Regime History | Rolling vol chart with bull (green) / bear (red) colouring |
| Regime Comparison | Bull vs bear annualised returns per asset |
| Transition Matrix | 2x2 Markov matrix showing regime persistence probabilities |

---

## 6. CLI Reference

```
python main.py [OPTIONS]
```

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
| `--regime-quantile` | 0.75 | Bear threshold quantile (0.5-0.95) |

**Example runs:**

```bash
# Standard correlated simulation
python main.py --tickers AAPL MSFT GOOG --simulations 10000

# Regime-switching with custom parameters
python main.py --tickers AAPL MSFT GOOG AMZN --regime --regime-window 90 --regime-quantile 0.8

# Custom weights with data caching
python main.py --tickers AAPL MSFT --weights 0.6 0.4 --save
```

---

## 7. Dependencies

| Package | Version | Purpose |
|---|---|---|
| `numpy` | >= 1.24 | Array operations, Cholesky decomposition, random number generation |
| `pandas` | >= 2.0 | DataFrames for prices, returns, and covariance matrices |
| `scipy` | >= 1.11 | Scientific computing support |
| `yfinance` | >= 0.2.31 | Yahoo Finance API for historical price data |
| `plotly` | >= 5.18 | Interactive charts (fan chart, heatmap, histograms, bar charts) |
| `streamlit` | >= 1.30 | Web dashboard framework |

Install all dependencies:
```bash
pip install -r requirements.txt
```
