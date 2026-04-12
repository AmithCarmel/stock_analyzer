import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

class MLAgent:
    def __init__(self):
        self.name = "ML Prediction Agent"

    def predict(self, symbol, timeframe='1M'):
        try:
            hist = self._fetch(symbol)
            if hist is None or hist.empty:
                raise ValueError("No data")

            # Flatten multi-level columns
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            hist = hist.dropna(subset=['Close'])

            if len(hist) < 20:
                raise ValueError("Insufficient data")

            close = hist['Close'].astype(float)
            vol   = hist['Volume'].astype(float) if 'Volume' in hist.columns else pd.Series([1]*len(hist))

            cur_price = float(close.iloc[-1])
            ma5       = float(close.tail(5).mean())
            ma20      = float(close.tail(20).mean())
            n50       = min(50, len(close))
            ma50      = float(close.tail(n50).mean())
            n10       = min(10, len(close) - 1)
            momentum  = float(((cur_price - close.iloc[-n10-1]) / close.iloc[-n10-1]) * 100)

            # RSI
            delta = close.diff()
            gain  = delta.where(delta > 0, 0).rolling(14).mean()
            loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs    = gain / loss.replace(0, np.nan)
            rsi_series = 100 - (100 / (1 + rs))
            rsi   = float(rsi_series.dropna().iloc[-1]) if not rsi_series.dropna().empty else 50

            returns    = close.pct_change().dropna()
            volatility = float(returns.tail(20).std()) * np.sqrt(252) if len(returns) >= 20 else 0.2

            vol_avg   = float(vol.tail(20).mean())
            vol_trend = float(vol.tail(5).mean()) / vol_avg if vol_avg else 1

            # Scoring
            score   = 0
            reasons = []

            if momentum > 5:
                score += 25; reasons.append("Strong positive momentum")
            elif momentum > 2:
                score += 10; reasons.append("Mild positive momentum")
            elif momentum < -5:
                score -= 25; reasons.append("Strong negative momentum")
            elif momentum < -2:
                score -= 10; reasons.append("Mild negative momentum")

            if rsi < 30:
                score += 20; reasons.append("RSI oversold — potential bounce")
            elif rsi > 70:
                score -= 20; reasons.append("RSI overbought — potential pullback")

            if cur_price > ma20 and ma20 > ma50:
                score += 20; reasons.append("Price above MA20 & MA50")
            elif cur_price < ma20 and ma20 < ma50:
                score -= 20; reasons.append("Price below MA20 & MA50")

            if vol_trend > 1.3:
                score += 10; reasons.append("Rising volume confirms trend")

            if volatility < 0.25:
                score += 5; reasons.append("Low volatility — stable trend")

            if score >= 25:
                direction = "UP";      confidence = min(95, 50 + score); target = cur_price * 1.05; exp_ret = 5.0
            elif score <= -25:
                direction = "DOWN";    confidence = min(95, 50 + abs(score)); target = cur_price * 0.95; exp_ret = -5.0
            else:
                direction = "SIDEWAYS"; confidence = max(40, 60 - abs(score)); target = cur_price; exp_ret = 0.0

            return {
                'symbol': symbol,
                'direction': direction,
                'confidence': confidence,
                'target_price': target,
                'current_price': cur_price,
                'expected_return': exp_ret,
                'model_date': datetime.now().strftime('%Y-%m-%d'),
                'reasons': reasons,
                'features': {
                    'momentum': round(momentum, 2),
                    'rsi': round(rsi, 2),
                    'volatility': round(volatility * 100, 2),
                    'volume_trend': round(vol_trend, 2),
                    'ma_alignment': f"Price {'above' if cur_price > ma20 else 'below'} MA20"
                }
            }
        except Exception as e:
            return {
                'symbol': symbol, 'direction': 'SIDEWAYS', 'confidence': 50,
                'target_price': 0, 'current_price': 0, 'expected_return': 0,
                'model_date': datetime.now().strftime('%Y-%m-%d'),
                'reasons': [f"Error: {str(e)}"], 'features': {}
            }

    def _fetch(self, symbol):
        try:
            hist = yf.Ticker(symbol).history(period='6mo')
            if not hist.empty:
                return hist
        except Exception:
            pass
        try:
            end   = datetime.now()
            start = end - timedelta(days=180)
            hist  = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
            if not hist.empty:
                return hist
        except Exception:
            pass
        return None