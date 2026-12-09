"""Shared, cached price-history fetcher for all agents.

Before this, the price, technical and ML agents each downloaded the same
6-month history separately, on every Streamlit rerun. That burst of requests
gets throttled by Yahoo Finance. Here each ticker is fetched once and reused
for CACHE_SECONDS, with retries and backoff when Yahoo rate-limits.
"""

import threading
import time
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

FETCH_PERIOD  = "6mo"
CACHE_SECONDS = 300
RETRIES       = 3

_cache = {}                 # symbol -> (fetched_at, DataFrame)
_lock = threading.Lock()


class MarketDataError(RuntimeError):
    pass


def _download(symbol):
    """One attempt: Ticker.history, then yf.download as a fallback."""
    last_err = None
    try:
        hist = yf.Ticker(symbol).history(period=FETCH_PERIOD)
        if hist is not None and not hist.empty:
            return hist, None
    except YFRateLimitError:
        raise
    except Exception as e:
        last_err = e
    try:
        end = datetime.now()
        hist = yf.download(symbol, start=end - timedelta(days=180), end=end,
                           progress=False, auto_adjust=True)
        if hist is not None and not hist.empty:
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            return hist, None
    except YFRateLimitError:
        raise
    except Exception as e:
        last_err = e
    return None, last_err


def get_history(symbol: str) -> pd.DataFrame:
    """Return ~6 months of daily OHLCV for symbol. Raises MarketDataError with the real cause."""
    symbol = symbol.upper().strip()
    with _lock:
        hit = _cache.get(symbol)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1].copy()

        last_err = None
        for attempt in range(RETRIES):
            try:
                hist, last_err = _download(symbol)
            except YFRateLimitError as e:
                hist, last_err = None, e
            if hist is not None:
                _cache[symbol] = (time.time(), hist)
                return hist.copy()
            if attempt < RETRIES - 1:
                time.sleep(2 * (attempt + 1))   # 2s, 4s backoff

        if hit:  # serve stale data rather than fail
            return hit[1].copy()

    if isinstance(last_err, YFRateLimitError):
        raise MarketDataError("Yahoo Finance is rate-limiting requests. Wait a minute and press R to rerun.")
    if last_err is not None:
        raise MarketDataError(f"Could not fetch {symbol} from Yahoo Finance: {type(last_err).__name__}: {last_err}")
    raise MarketDataError(f"No price data for '{symbol}'. Check the ticker symbol, or Yahoo Finance may be temporarily unavailable.")
