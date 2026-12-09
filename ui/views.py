from datetime import datetime

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import (divider, headline_list, html, investment_memo, kpi_grid,
                           page_header, stat_card, status, tone, verdict, vote_table)
from ui.theme import MUTED, NEGATIVE, POSITIVE, SIGNAL_COLORS, SURFACE

DIRECTION_TO_SIGNAL = {"UP": "BUY", "DOWN": "SELL"}


def format_market_cap(value) -> str:
    if not value:
        return "n/a"
    return f"${value / 1e12:,.2f}T" if value >= 1e12 else f"${value / 1e9:,.1f}B"


def collect_signals(price, tech, fund, sent, ml) -> dict:
    signals = {
        "Price": price["signal"],
        "Technical": tech["overall_signal"],
        "Fundamental": fund["signal"],
        "Momentum model": DIRECTION_TO_SIGNAL.get(ml["direction"], "HOLD"),
    }
    # Synthetic demo headlines carry no information, so they don't get a vote.
    if not sent.get("is_demo"):
        signals["Sentiment"] = sent["signal"]
    return signals


def consensus(signals: dict):
    votes = list(signals.values())
    counts = {s: votes.count(s) for s in ("BUY", "SELL", "HOLD")}
    top = max(counts, key=counts.get)
    # A tie between the leading calls is treated as no consensus.
    if list(counts.values()).count(counts[top]) > 1:
        return "HOLD", counts["HOLD"], len(votes)
    return top, counts[top], len(votes)


def analyze(agents, symbol: str, timeframe: str) -> dict:
    return {
        "price": agents.price.analyze(symbol, timeframe),
        "tech": agents.technical.analyze(symbol, timeframe),
        "fund": agents.fundamental.analyze(symbol),
        "sent": agents.sentiment.analyze(symbol),
        "ml": agents.momentum.predict(symbol, timeframe),
    }


def single_stock(agents, symbol: str, timeframe: str) -> None:
    with st.spinner(f"Analyzing {symbol}..."):
        try:
            data = analyze(agents, symbol, timeframe)
        except Exception as exc:
            page_header("Analysis", symbol)
            status(f"Could not analyze {symbol}: {exc}", ok=False)
            return
    price, tech, fund, sent, ml = data["price"], data["tech"], data["fund"], data["sent"], data["ml"]

    page_header(symbol, "", [
        f"Timeframe {timeframe} · Data from Yahoo Finance",
        f"Updated {datetime.now():%Y-%m-%d %H:%M}",
    ])
    kpi_grid([
        ("Last price", f"${price['current_price']:,.2f}", f"{price['change_percent']:+.2f}% today",
         tone(price["change_percent"])),
        ("Technical", tech["overall_signal"], f"Strength {tech['signal_strength']}/100", None),
        ("Momentum model", ml["direction"], f"{ml['confidence']:.0f}% confidence", None),
        ("Sentiment", sent["label"], f"Score {sent['score']:+.2f}" + (" · demo data" if sent.get("is_demo") else ""), None),
        ("Volume", price["volume_status"].title(), f"{price['volume']:,.0f} shares", None),
    ])

    st.plotly_chart(charts.price_chart(price["historical_data"], tech), use_container_width=True)
    divider()

    tabs = st.tabs(["Technical", "Fundamentals", "Sentiment", "Momentum model", "Consensus", "LLM analyst"])
    with tabs[0]:
        technical_tab(price, tech)
    with tabs[1]:
        fundamentals_tab(fund)
    with tabs[2]:
        sentiment_tab(sent)
    with tabs[3]:
        momentum_tab(ml)
    with tabs[4]:
        consensus_tab(collect_signals(price, tech, fund, sent, ml), sent)
    with tabs[5]:
        llm_tab(agents, symbol, timeframe, data)


def technical_tab(price, tech) -> None:
    rsi, macd, signal = float(tech["rsi"][-1]), float(tech["macd"][-1]), float(tech["macd_signal"][-1])
    sma20, sma50, last = float(tech["sma_20"][-1]), float(tech["sma_50"][-1]), price["current_price"]
    rsi_state = ("Oversold", POSITIVE) if rsi < 30 else ("Overbought", NEGATIVE) if rsi > 70 else ("Neutral", MUTED)

    left, right = st.columns(2, gap="large")
    with left:
        stat_card("Oscillators", "activity", [
            ("RSI (14)", f"{rsi:.1f}", *rsi_state),
            ("MACD", f"{macd:.3f}", *(("Bullish", POSITIVE) if macd > signal else ("Bearish", NEGATIVE))),
            ("Signal line", f"{signal:.3f}"),
        ])
    with right:
        stat_card("Trend", "trending-up", [
            ("SMA 20", f"${sma20:,.2f}", *(("Price above", POSITIVE) if last > sma20 else ("Price below", NEGATIVE))),
            ("SMA 50", f"${sma50:,.2f}", *(("Price above", POSITIVE) if last > sma50 else ("Price below", NEGATIVE))),
            ("20/50 crossover", "Golden cross" if sma20 > sma50 else "Death cross"),
            ("Bollinger upper", f"${float(tech['bb_upper'][-1]):,.2f}"),
            ("Bollinger lower", f"${float(tech['bb_lower'][-1]):,.2f}"),
        ])


def fundamentals_tab(fund) -> None:
    valuation_color = {"Undervalued": POSITIVE, "Overvalued": NEGATIVE}.get(fund["valuation"], MUTED)
    de = fund["debt_to_equity"]
    left, right = st.columns(2, gap="large")
    with left:
        stat_card("Valuation", "bar-chart", [
            ("Market cap", format_market_cap(fund["market_cap"])),
            ("P/E (trailing)", f"{fund['pe_ratio']:.1f}x" if fund["pe_ratio"] else "n/a"),
            ("P/E (forward)", f"{fund['forward_pe']:.1f}x" if fund["forward_pe"] else "n/a"),
            ("PEG ratio", f"{fund['peg_ratio']:.2f}" if fund["peg_ratio"] else "n/a"),
            ("EPS", f"${fund['eps']:.2f}"),
            ("Assessment", fund["valuation"], fund["valuation"], valuation_color),
            ("Analyst target", f"${fund['target_price']:,.2f}"),
        ])
    with right:
        stat_card("Financial health", "shield", [
            ("Profit margin", f"{fund['profit_margin']:.1f}%"),
            ("Return on equity", f"{fund['roe']:.1f}%"),
            ("Revenue growth", f"{fund['revenue_growth']:+.1f}%"),
            ("Earnings growth", f"{fund['earnings_growth']:+.1f}%"),
            ("Debt / equity", f"{de:.2f}x" if de is not None else "n/a"),
            ("Current ratio", f"{fund['current_ratio']:.2f}" if fund["current_ratio"] else "n/a"),
            ("Dividend yield", f"{fund['dividend_yield']:.2f}%"),
            ("52-week range", f"${fund['fifty_two_week_low']:,.0f} – ${fund['fifty_two_week_high']:,.0f}"),
        ])


def sentiment_tab(sent) -> None:
    kpi_grid([
        ("Average score", f"{sent['score']:+.2f}", "Range -1 to +1", None),
        ("Label", sent["label"], f"Signal {sent['signal']}", None),
        ("Articles", str(sent["num_articles"]), sent.get("news_source", ""), None),
        ("Model", sent.get("model", "n/a"), "Financial-domain BERT", None),
        ("Status", "Demo data" if sent.get("is_demo") else "Live", "Excluded from vote" if sent.get("is_demo") else "Counts in vote", None),
    ])
    if sent.get("is_demo"):
        status("No live news was available, so these are synthetic demo headlines. "
               "They are excluded from the consensus vote and hidden from the LLM.", ok=False)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.plotly_chart(charts.sentiment_distribution(sent["distribution"]), use_container_width=True)
    with right:
        headline_list(sent["headlines"][:8])


def momentum_tab(ml) -> None:
    left, right = st.columns(2, gap="large")
    color = SIGNAL_COLORS.get(ml["direction"], MUTED)
    with left:
        stat_card("Prediction", "cpu", [
            ("Direction", ml["direction"], ml["direction"].title(), color),
            ("Confidence", f"{ml['confidence']:.0f}%"),
            ("Current price", f"${ml['current_price']:,.2f}"),
            ("Model target", f"${ml['target_price']:,.2f}"),
            ("Expected return", f"{ml['expected_return']:+.1f}%"),
        ])
        stat_card("Drivers", "list", [(reason, "") for reason in ml["reasons"]] or [("No strong drivers", "")])
    with right:
        if ml.get("features"):
            st.plotly_chart(charts.feature_profile(ml["features"]), use_container_width=True)
        st.caption("Rule-based scoring of momentum, RSI, moving-average alignment, volume and volatility.")


def consensus_tab(signals: dict, sent) -> None:
    call, agree, total = consensus(signals)
    verdict("Multi-agent consensus", call, [("Agreement", f"{agree} of {total} agents")])
    left, right = st.columns([3, 2], gap="large")
    with left:
        vote_table(signals)
    with right:
        votes = list(signals.values())
        stat_card("Vote count", "bar-chart", [
            ("Buy", str(votes.count("BUY"))), ("Hold", str(votes.count("HOLD"))), ("Sell", str(votes.count("SELL"))),
        ])
        if sent.get("is_demo"):
            st.caption("Sentiment is excluded from the vote because its headlines are demo data.")


def llm_tab(agents, symbol: str, timeframe: str, data: dict) -> None:
    llm = agents.llm
    html(f'<p class="muted" style="font-size:.88rem">The LLM analyst reads every agent\'s output and writes a '
         f'structured investment memo. Backend: <b>{llm.backend_name}</b>. Educational use only, not investment advice.</p>')

    key = f"memo:{symbol}:{timeframe}"
    if st.button("Generate investment memo", key=f"run:{key}"):
        with st.spinner("The analyst is reviewing the agents' outputs. This takes about a minute on CPU."):
            st.session_state[key] = llm.analyze(symbol, data["price"], data["tech"], data["fund"],
                                                data["sent"], data["ml"])

    result = st.session_state.get(key)
    if result is None:
        return
    if not result["ok"]:
        status(result["error"], ok=False)
        return
    investment_memo(result)


def screener(agents, symbols, timeframe: str) -> None:
    page_header("Screener", "", [f"{len(symbols)} symbols · Timeframe {timeframe}",
                                 f"Updated {datetime.now():%Y-%m-%d %H:%M}"])
    rows, failed = [], []
    progress = st.progress(0.0, text="Starting...")
    for i, symbol in enumerate(symbols, start=1):
        progress.progress(i / len(symbols), text=f"Analyzing {symbol} ({i}/{len(symbols)})")
        try:
            d = analyze(agents, symbol, timeframe)
        except Exception:
            failed.append(symbol)
            continue
        call, _, _ = consensus(collect_signals(d["price"], d["tech"], d["fund"], d["sent"], d["ml"]))
        rows.append({
            "Symbol": symbol,
            "Price": d["price"]["current_price"],
            "Change %": round(d["price"]["change_percent"], 2),
            "Volume": int(d["price"]["volume"]),
            "RSI": round(float(d["tech"]["rsi"][-1]), 1),
            "Technical": d["tech"]["overall_signal"],
            "Momentum": d["ml"]["direction"],
            "Confidence %": round(d["ml"]["confidence"]),
            "Sentiment": d["sent"]["label"],
            "P/E": round(d["fund"]["pe_ratio"], 1),
            "Valuation": d["fund"]["valuation"],
            "Consensus": call,
        })
    progress.empty()
    if failed:
        status(f"Could not fetch: {', '.join(failed)}", ok=False)
    if not rows:
        return

    df = pd.DataFrame(rows)
    c1, c2, c3 = st.columns(3)
    calls = c1.multiselect("Consensus", ["BUY", "HOLD", "SELL"], default=["BUY", "HOLD", "SELL"])
    rsi_range = c2.slider("RSI range", 0, 100, (0, 100))
    directions = c3.multiselect("Momentum", ["UP", "SIDEWAYS", "DOWN"], default=["UP", "SIDEWAYS", "DOWN"])
    view = df[df["Consensus"].isin(calls) & df["RSI"].between(*rsi_range) & df["Momentum"].isin(directions)]

    signal_style = lambda v: f"color:{SIGNAL_COLORS.get(v, MUTED)};font-weight:600"
    styled = (view.style
              .format({"Price": "${:,.2f}", "Change %": "{:+.2f}%", "Volume": "{:,.0f}", "RSI": "{:.1f}",
                       "P/E": "{:.1f}x", "Confidence %": "{:.0f}%"})
              .map(signal_style, subset=["Technical", "Momentum", "Consensus"])
              .map(lambda v: f"color:{POSITIVE if v >= 0 else NEGATIVE}", subset=["Change %"])
              .set_properties(**{"background-color": SURFACE}))
    st.dataframe(styled, use_container_width=True, hide_index=True, height=min(520, 40 + 35 * len(view)))

    if view.empty:
        return
    kpi_grid([
        ("Average change", f"{view['Change %'].mean():+.2f}%", "Across filtered symbols", tone(view["Change %"].mean())),
        ("Advancers", f"{(view['Change %'] > 0).sum()} / {len(view)}", "Positive today", None),
        ("Average RSI", f"{view['RSI'].mean():.1f}", "14-day", None),
        ("Momentum up", f"{(view['Momentum'] == 'UP').sum()} / {len(view)}", "Model direction", None),
        ("Buy consensus", f"{(view['Consensus'] == 'BUY').sum()} / {len(view)}", "Multi-agent", None),
    ])
    st.plotly_chart(charts.change_by_symbol(view), use_container_width=True)
