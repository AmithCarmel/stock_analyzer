import time
from typing import NamedTuple

import streamlit as st

from agents.fundamental_agent import FundamentalAgent
from agents.llm_agent import LLMAnalystAgent
from agents.ml_agent import MLAgent
from agents.price_agent import PriceAgent
from agents.sentiment_agent import SentimentAgent
from agents.technical_agent import TechnicalAgent
from ui import views
from ui.components import agent_list, brand, html, side_label
from ui.theme import CSS

st.set_page_config(page_title="StockAI · Equity Research", page_icon="assets/favicon.svg",
                   layout="wide", initial_sidebar_state="expanded")
html(CSS)


class Agents(NamedTuple):
    price: PriceAgent
    technical: TechnicalAgent
    fundamental: FundamentalAgent
    sentiment: SentimentAgent
    momentum: MLAgent
    llm: LLMAnalystAgent


@st.cache_resource
def load_agents() -> Agents:
    return Agents(PriceAgent(), TechnicalAgent(), FundamentalAgent(), SentimentAgent(), MLAgent(), LLMAnalystAgent())


def sidebar():
    with st.sidebar:
        brand()
        mode = st.radio("Mode", ["Single stock", "Screener"], horizontal=True)

        side_label("Symbols")
        if mode == "Single stock":
            symbols = [st.text_input("Ticker", "AAPL", help="e.g. AAPL, MSFT, JPM").upper().strip()]
        else:
            raw = st.text_area("Tickers (comma separated)", "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA, META, JPM")
            symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

        side_label("Settings")
        timeframe = st.select_slider("Timeframe", options=["1D", "5D", "1M", "3M", "6M", "1Y"], value="3M")
        auto_refresh = st.toggle("Auto-refresh every 60 s", value=False)

        side_label("Agents")
        agent_list(["Price monitor", "Technical analysis", "Fundamentals", "FinBERT sentiment",
                    "Momentum model", "LLM analyst"])
    return mode, [s for s in symbols if s], timeframe, auto_refresh


def main():
    agents = load_agents()
    mode, symbols, timeframe, auto_refresh = sidebar()
    if not symbols:
        st.info("Enter at least one ticker symbol in the sidebar.")
        return

    if mode == "Single stock":
        views.single_stock(agents, symbols[0], timeframe)
    else:
        views.screener(agents, symbols, timeframe)

    if auto_refresh:
        time.sleep(60)
        st.rerun()


main()
