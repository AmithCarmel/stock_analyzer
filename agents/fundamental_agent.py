import yfinance as yf
import pandas as pd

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
            market_cap = info.get('marketCap', 0)
            pe_ratio = info.get('trailingPE', 0)
            forward_pe = info.get('forwardPE', 0)
            peg_ratio = info.get('pegRatio', 0)
            price_to_book = info.get('priceToBook', 0)

            eps = info.get('trailingEps', 0)
            revenue = info.get('totalRevenue', 0)
            profit_margin = info.get('profitMargins', 0)

            dividend_yield = info.get('dividendYield', 0) * 100 if info.get('dividendYield') else 0
            dividend_rate = info.get('dividendRate', 0)

            # 52-week metrics
            fifty_two_week_high = info.get('fiftyTwoWeekHigh', 0)
            fifty_two_week_low = info.get('fiftyTwoWeekLow', 0)
            current_price = info.get('currentPrice', 0)

            if fifty_two_week_high > 0:
                percent_from_high = ((current_price - fifty_two_week_high) / fifty_two_week_high) * 100
            else:
                percent_from_high = 0

            # Financial health
            debt_to_equity = info.get('debtToEquity', 0)
            current_ratio = info.get('currentRatio', 0)
            roe = info.get('returnOnEquity', 0)
            roa = info.get('returnOnAssets', 0)

            # Growth metrics
            revenue_growth = info.get('revenueGrowth', 0)
            earnings_growth = info.get('earningsGrowth', 0)

            # Analyst recommendations
            recommendation = info.get('recommendationKey', 'hold')
            target_price = info.get('targetMeanPrice', current_price)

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
            if debt_to_equity < 1:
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