"""
Data loading utilities for fetching and caching historical market data.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import List, Optional
from datetime import datetime, timedelta


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fetch_stock_data(
    tickers: List[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    period: str = "5y",
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : list[str]
        Stock symbols, e.g. ["AAPL", "MSFT", "GOOG"].
    start, end : str or None
        Date strings (YYYY-MM-DD). If both are None, *period* is used instead.
    period : str
        Shorthand period understood by yfinance (default "5y").

    Returns
    -------
    pd.DataFrame
        Columns = tickers, index = DatetimeIndex of trading days.
    """
    kwargs = {"period": period} if start is None else {"start": start, "end": end or datetime.today().strftime("%Y-%m-%d")}
    data = yf.download(tickers, **kwargs, auto_adjust=True, progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(how="all")
    return prices


def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """Convert a price DataFrame to returns.

    Parameters
    ----------
    method : {"log", "simple"}
    """
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()


def save_prices(prices: pd.DataFrame, filename: str = "prices.csv") -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    prices.to_csv(path)
    return path


def load_prices(filename: str = "prices.csv") -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"No cached data at {path}. Run fetch_stock_data first.")
    return pd.read_csv(path, index_col=0, parse_dates=True)
