import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

FETCH_PERIOD = '6mo'

DISPLAY_DAYS = {
    '1D': 5, '5D': 5, '1M': 30,
    '3M': 90, '6M': 180, '1Y': 365, '5Y': 1825
}

class TechnicalAgent:
    def __init__(self):
        self.name = "Technical Analysis Agent"

    def analyze(self, symbol, timeframe='3M'):
        # Always fetch 6 months so indicators have enough data
        hist = self._fetch(symbol)

        if hist is None or hist.empty:
            raise ValueError(f"No data for {symbol}")

        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)

        hist = hist.dropna(subset=['Close']).sort_index()

        if len(hist) < 30:
            raise ValueError(f"Only {len(hist)} rows — need at least 30")

        df = hist.copy()
        close = df['Close'].astype(float)

        # ── Indicators (calculated on full 6-month data) ──────────────────
        df['SMA_20'] = close.rolling(20).mean()
        df['SMA_50'] = close.rolling(min(50, len(df))).mean()
        df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
        df['EMA_26'] = close.ewm(span=26, adjust=False).mean()

        delta = close.diff()
        gain  = delta.where(delta > 0, 0).rolling(14).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        df['RSI'] = 100 - (100 / (1 + rs))

        df['MACD']        = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist']   = df['MACD'] - df['MACD_Signal']

        df['BB_Mid']   = close.rolling(20).mean()
        bb_std         = close.rolling(20).std()
        df['BB_Upper'] = df['BB_Mid'] + bb_std * 2
        df['BB_Lower'] = df['BB_Mid'] - bb_std * 2

        df = df.dropna(subset=['RSI', 'MACD', 'SMA_20'])

        if df.empty:
            raise ValueError("Not enough data after indicator calculation")

        # ── Signals (from latest values, before trimming) ─────────────────
        cur_price = float(df['Close'].iloc[-1])
        cur_rsi   = float(df['RSI'].iloc[-1])
        cur_macd  = float(df['MACD'].iloc[-1])
        cur_sig   = float(df['MACD_Signal'].iloc[-1])
        sma20     = float(df['SMA_20'].iloc[-1])
        sma50     = float(df['SMA_50'].iloc[-1])
        bb_upper  = float(df['BB_Upper'].iloc[-1])
        bb_lower  = float(df['BB_Lower'].iloc[-1])

        score = 0
        if cur_rsi < 30:    score += 20
        elif cur_rsi > 70:  score -= 20
        if cur_macd > cur_sig: score += 25
        else:               score -= 25
        if sma20 > sma50 and cur_price > sma20: score += 25
        elif sma20 < sma50 and cur_price < sma20: score -= 25
        if cur_price < bb_lower:   score += 15
        elif cur_price > bb_upper: score -= 15

        if score > 30:    overall = "BUY"
        elif score < -30: overall = "SELL"
        else:             overall = "HOLD"

        # ── Trim to display window AFTER calculating indicators ────────────
        n = DISPLAY_DAYS.get(timeframe, 90)
        df = df.tail(n)

        return {
            'symbol':          symbol,
            'rsi':             df['RSI'].values,
            'macd':            df['MACD'].values,
            'macd_signal':     df['MACD_Signal'].values,
            'macd_hist':       df['MACD_Hist'].values,
            'sma_20':          df['SMA_20'].values,
            'sma_50':          df['SMA_50'].values,
            'bb_upper':        df['BB_Upper'].values,
            'bb_lower':        df['BB_Lower'].values,
            'bb_middle':       df['BB_Mid'].values,
            'overall_signal':  overall,
            'signal_strength': min(100, max(0, 50 + score)),
            'df':              df
        }

    def _fetch(self, symbol):
        try:
            hist = yf.Ticker(symbol).history(period=FETCH_PERIOD)
            if not hist.empty:
                return hist
        except Exception:
            pass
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