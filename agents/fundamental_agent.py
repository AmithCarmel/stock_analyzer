import yfinance as yf
import pandas as pd

def _f(info, key):
    """Read a numeric field from yfinance; missing or None becomes 0.0."""
    v = info.get(key)
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


class FundamentalAgent:
    """Agent for fundamental analysis"""

    def __init__(self):
        self.name = "Fundamental Analysis Agent"

    def analyze(self, symbol):
        """
        Perform fundamental analysis
        Returns: dict with fundamental metrics
        """
        try:
            stock = yf.Ticker(symbol)
            info = stock.info

            # Extract key metrics
            market_cap = _f(info, 'marketCap')
            pe_ratio = _f(info, 'trailingPE')
            forward_pe = _f(info, 'forwardPE')
            peg_ratio = _f(info, 'pegRatio')
            price_to_book = _f(info, 'priceToBook')

            eps = _f(info, 'trailingEps')
            revenue = _f(info, 'totalRevenue')
            profit_margin = _f(info, 'profitMargins')

            # Yield = annual dividend / price. Computed directly because yfinance has
            # changed the units of its 'dividendYield' field between versions.
            current_price = _f(info, 'currentPrice')
            dividend_rate = _f(info, 'dividendRate')
            dividend_yield = (dividend_rate / current_price * 100) if current_price > 0 else 0.0

            # 52-week metrics
            fifty_two_week_high = _f(info, 'fiftyTwoWeekHigh')
            fifty_two_week_low = _f(info, 'fiftyTwoWeekLow')

            if fifty_two_week_high > 0:
                percent_from_high = ((current_price - fifty_two_week_high) / fifty_two_week_high) * 100
            else:
                percent_from_high = 0

            # Financial health
            # yfinance reports debt/equity as a percentage (84.3 means 0.84x); convert to a ratio.
            # None for many banks, whose balance sheets make D/E not meaningful.
            de_raw = info.get('debtToEquity')
            debt_to_equity = float(de_raw) / 100 if de_raw is not None else None
            current_ratio = _f(info, 'currentRatio')
            roe = _f(info, 'returnOnEquity')
            roa = _f(info, 'returnOnAssets')

            # Growth metrics
            revenue_growth = _f(info, 'revenueGrowth')
            earnings_growth = _f(info, 'earningsGrowth')

            # Analyst recommendations
            recommendation = info.get('recommendationKey', 'hold')
            target_price = _f(info, 'targetMeanPrice') or current_price

            # Valuation assessment
            sector_pe = 20  # Industry average (simplified)
            if pe_ratio > 0:
                if pe_ratio < sector_pe * 0.8:
                    valuation = "Undervalued"
                elif pe_ratio > sector_pe * 1.2:
                    valuation = "Overvalued"
                else:
                    valuation = "Fair Value"
            else:
                valuation = "N/A"

            # Generate signal
            score = 0

            # P/E based signal
            if pe_ratio > 0 and pe_ratio < sector_pe:
                score += 2
            elif pe_ratio > sector_pe * 1.5:
                score -= 2

            # Growth signal
            if revenue_growth > 0.1:
                score += 1
            if earnings_growth > 0.1:
                score += 1

            # Profitability signal
            if profit_margin > 0.15:
                score += 1

            # Dividend signal
            if dividend_yield > 2:
                score += 1

            # Financial health
            if current_ratio > 1.5:
                score += 1
            if debt_to_equity is not None and debt_to_equity < 1:
                score += 1

            if score >= 4:
                signal = "BUY"
            elif score <= -2:
                signal = "SELL"
            else:
                signal = "HOLD"

            return {
                'symbol': symbol,
                'market_cap': market_cap,
                'pe_ratio': pe_ratio if pe_ratio else 0,
                'forward_pe': forward_pe if forward_pe else 0,
                'peg_ratio': peg_ratio if peg_ratio else 0,
                'price_to_book': price_to_book if price_to_book else 0,
                'eps': eps,
                'revenue': revenue,
                'profit_margin': profit_margin * 100 if profit_margin else 0,
                'dividend_yield': dividend_yield,
                'dividend_rate': dividend_rate,
                'fifty_two_week_high': fifty_two_week_high,
                'fifty_two_week_low': fifty_two_week_low,
                'percent_from_high': percent_from_high,
                'debt_to_equity': debt_to_equity,
                'current_ratio': current_ratio,
                'roe': roe * 100 if roe else 0,
                'roa': roa * 100 if roa else 0,
                'revenue_growth': revenue_growth * 100 if revenue_growth else 0,
                'earnings_growth': earnings_growth * 100 if earnings_growth else 0,
                'recommendation': recommendation,
                'target_price': target_price,
                'valuation': valuation,
                'signal': signal,
                'fundamental_score': score
            }

        except Exception as e:
            raise Exception(f"Fundamental Agent Error: {str(e)}")