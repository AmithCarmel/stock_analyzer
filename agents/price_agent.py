import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Always fetch enough history for indicators, then trim for display
FETCH_PERIOD = '6mo'

DISPLAY_DAYS = {
    '1D': 5, '5D': 5, '1M': 30,
    '3M': 90, '6M': 180, '1Y': 365, '5Y': 1825
}

class PriceAgent:
    def __init__(self):
        self.name = "Price Monitoring Agent"
        self.cache = {}
        self.cache_duration = 120

    def analyze(self, symbol, timeframe='3M'):
        cache_key = f"{symbol}_{timeframe}"
        if cache_key in self.cache:
            cached_time, cached_data = self.cache[cache_key]
            if (datetime.now() - cached_time).seconds < self.cache_duration:
                return cached_data

        hist = self._fetch(symbol)

        if hist is None or hist.empty:
            raise ValueError(f"No data for {symbol}")

        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)

        hist = hist.dropna(subset=['Close']).sort_index()

        if hist.empty:
            raise ValueError(f"No valid price data for {symbol}")

        # Trim to display window
        n = DISPLAY_DAYS.get(timeframe, 90)
        display_hist = hist.tail(n).copy()

        current_price = float(display_hist['Close'].iloc[-1])
        prev_close    = float(display_hist['Close'].iloc[-2]) if len(display_hist) > 1 else current_price
        change        = current_price - prev_close
        change_pct    = (change / prev_close) * 100 if prev_close else 0

        avg_vol   = float(hist['Volume'].mean()) if 'Volume' in hist.columns else 1
        cur_vol   = float(display_hist['Volume'].iloc[-1]) if 'Volume' in hist.columns else 0
        vol_ratio = cur_vol / avg_vol if avg_vol else 1

        if vol_ratio > 1.5:   vol_status = "HIGH"
        elif vol_ratio < 0.5: vol_status = "LOW"
        else:                 vol_status = "NORMAL"

        if change_pct > 2 and vol_ratio > 1.2:    signal = "BUY"
        elif change_pct < -2 and vol_ratio > 1.2: signal = "SELL"
        else:                                      signal = "HOLD"

        result = {
            'symbol':          symbol,
            'current_price':   current_price,
            'change':          change,
            'change_percent':  change_pct,
            'volume':          cur_vol,
            'avg_volume':      avg_vol,
            'volume_ratio':    vol_ratio,
            'volume_status':   vol_status,
            'signal':          signal,
            'historical_data': display_hist,
            'timestamp':       datetime.now()
        }
        self.cache[cache_key] = (datetime.now(), result)
        return result

    def _fetch(self, symbol):
        # Method 1: yfinance history
        try:
            hist = yf.Ticker(symbol).history(period=FETCH_PERIOD)
            if not hist.empty:
                return hist
        except Exception:
            pass
        # Method 2: yfinance download
        try:
            end   = datetime.now()
            start = end - timedelta(days=180)
            hist  = yf.download(symbol, start=start, end=end,
                                progress=False, auto_adjust=True)
            if not hist.empty:
                return hist
        except Exception:
            pass
        return None