import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime

st.set_page_config(
    page_title="StockAI — Multi-Agent Analyzer",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');
html, body, [class*="css"] { background-color: #080c14 !important; color: #c8d8e8 !important; font-family: 'Syne', sans-serif !important; }
section[data-testid="stSidebar"] { background: #0d1520 !important; border-right: 1px solid #1e3a5f !important; }
.hero { background: linear-gradient(135deg, #0d1520 0%, #0a2240 50%, #0d1520 100%); border: 1px solid #1e3a5f; border-radius: 12px; padding: 2rem 2.5rem; margin-bottom: 1.5rem; position: relative; overflow: hidden; }
.hero::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px; background: linear-gradient(90deg, transparent, #00d4ff, #00ff88, transparent); }
.hero h1 { font-family: 'Space Mono', monospace !important; font-size: 2rem !important; font-weight: 700 !important; color: #e0f0ff !important; letter-spacing: -1px; margin: 0 !important; }
.hero p { color: #5a8ab0 !important; font-family: 'Space Mono', monospace; font-size: 0.75rem; margin-top: 0.4rem !important; letter-spacing: 2px; text-transform: uppercase; }
.agent-pill { display: inline-block; background: #0d2035; border: 1px solid #00d4ff; border-radius: 6px; padding: 0.3rem 0.8rem; margin: 0.2rem; font-family: 'Space Mono', monospace; font-size: 0.7rem; color: #00d4ff; }
.agent-pill::before { content: '● '; color: #00ff88; }
.panel { background: #0d1a2a; border: 1px solid #1e3a5f; border-radius: 10px; padding: 1.5rem; margin-bottom: 1rem; }
.panel-title { font-family: 'Space Mono', monospace; font-size: 0.7rem; color: #00d4ff; text-transform: uppercase; letter-spacing: 3px; margin-bottom: 1rem; border-bottom: 1px solid #1e3a5f; padding-bottom: 0.5rem; }
div[data-testid="metric-container"] { background: #0d1a2a; border: 1px solid #1e3a5f; border-radius: 10px; padding: 1rem; }
div[data-testid="metric-container"] label { color: #4a7090 !important; font-family: 'Space Mono', monospace !important; font-size: 0.65rem !important; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color: #e0f0ff !important; font-family: 'Space Mono', monospace !important; }
.stButton > button { background: linear-gradient(135deg, #0a3060, #0a5090) !important; color: #00d4ff !important; border: 1px solid #00d4ff !important; border-radius: 8px !important; font-family: 'Space Mono', monospace !important; font-size: 0.75rem !important; }
.stTabs [data-baseweb="tab"] { font-family: 'Space Mono', monospace !important; font-size: 0.7rem !important; color: #4a7090 !important; letter-spacing: 2px; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: #00d4ff !important; }
</style>
""", unsafe_allow_html=True)

# ── Load agents ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_agents():
    from agents.price_agent       import PriceAgent
    from agents.technical_agent   import TechnicalAgent
    from agents.fundamental_agent import FundamentalAgent
    from agents.sentiment_agent   import SentimentAgent
    from agents.ml_agent          import MLAgent
    from agents.llm_agent         import LLMAnalystAgent
    return PriceAgent(), TechnicalAgent(), FundamentalAgent(), SentimentAgent(), MLAgent(), LLMAnalystAgent()

price_a, tech_a, fund_a, sent_a, ml_a, llm_a = load_agents()

# ── Helpers ──────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,26,42,1)',
    font=dict(family='Space Mono', color='#8ab0c8', size=11),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#8ab0c8')),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor='#1e3a5f', zerolinecolor='#1e3a5f'),
    yaxis=dict(gridcolor='#1e3a5f', zerolinecolor='#1e3a5f'),
    hovermode='x unified'
)

def get_consensus(signals: dict):
    vals  = list(signals.values())
    buys  = vals.count('BUY')
    sells = vals.count('SELL')
    holds = vals.count('HOLD')
    if buys > sells and buys > holds:   return 'BUY',  buys
    if sells > buys and sells > holds:  return 'SELL', sells
    return 'HOLD', holds

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0;">
      <div style="font-family:'Space Mono',monospace;font-size:1.1rem;color:#00d4ff;letter-spacing:3px;">📡 STOCKAI</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.6rem;color:#4a7090;letter-spacing:4px;margin-top:4px;">MULTI-AGENT SYSTEM</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    mode = st.radio("Mode", ["🔍 Single Stock", "📋 Screener"], label_visibility="collapsed")
    st.markdown("---")

    if "Single" in mode:
        symbol  = st.text_input("TICKER SYMBOL", "AAPL", help="e.g. AAPL, TSLA, MSFT").upper().strip()
        symbols = [symbol]
    else:
        raw     = st.text_area("TICKER SYMBOLS", "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA, META, NFLX")
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

    timeframe    = st.select_slider("TIMEFRAME", options=["1D","5D","1M","3M","6M","1Y"], value="3M")
    auto_refresh = st.checkbox("Auto-refresh (60s)", value=False)
    st.markdown("---")
    st.markdown("**ACTIVE AGENTS**")
    for lbl in ["Price Monitor","Technical TA","Fundamental","FinBERT Sentiment","ML Predictor","LLM Analyst"]:
        st.markdown(f'<div class="agent-pill">{lbl}</div>', unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <h1>📡 StockAI — Multi-Agent Analyzer</h1>
  <p>Real-time intelligence · 5 quant agents + LLM analyst · {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE STOCK MODE
# ══════════════════════════════════════════════════════════════════════════════
if "Single" in mode:
    sym = symbols[0]
    with st.spinner(f"🤖 All agents analyzing {sym}…"):
        try:
            pd_ = price_a.analyze(sym, timeframe)
            td_ = tech_a.analyze(sym, timeframe)
            fd_ = fund_a.analyze(sym)
            sd_ = sent_a.analyze(sym)
            ml_ = ml_a.predict(sym, timeframe)
        except Exception as e:
            st.error(f" Error analyzing **{sym}**: {e}")
            st.stop()

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.metric("PRICE",       f"${pd_['current_price']:.2f}", f"{pd_['change_percent']:+.2f}%")
    with c2: st.metric("TECH SIGNAL", td_['overall_signal'],          f"Strength {td_['signal_strength']}/100", delta_color="off")
    with c3: st.metric("ML PREDICT",  ml_['direction'],                f"{ml_['confidence']:.0f}% confident", delta_color="off")
    with c4: st.metric("SENTIMENT",   sd_['label'],                   f"Score {sd_['score']:+.2f}", delta_color="off")
    with c5: st.metric("VOLUME",      pd_['volume_status'],            f"{pd_['volume']:,.0f}", delta_color="off")

    st.markdown("---")

    # ── Chart ──────────────────────────────────────────────────────────────
    df_hist = pd_['historical_data']
    # Flatten MultiIndex columns if present
    if isinstance(df_hist.columns, pd.MultiIndex):
        df_hist.columns = df_hist.columns.get_level_values(0)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.04,
                        subplot_titles=("Price & MAs", "RSI (14)", "MACD"))

    fig.add_trace(go.Candlestick(
        x=df_hist.index,
        open=df_hist['Open'], high=df_hist['High'],
        low=df_hist['Low'],   close=df_hist['Close'],
        increasing_line_color='#00ff88', decreasing_line_color='#ff4466', name='Price'
    ), row=1, col=1)

    # Align indicator arrays to chart index length
    n = len(df_hist)
    def tail_align(arr):
        arr = arr[~np.isnan(arr)] if hasattr(arr, '__len__') else arr
        return arr[-n:] if len(arr) >= n else arr

    idx = df_hist.index

    def safe_trace(y_arr, name, color, row, mode='lines', fill=None, fillcolor=None):
        y = tail_align(y_arr)
        x = idx[-len(y):]
        kwargs = dict(x=x, y=y, name=name, line=dict(color=color, width=1.5))
        if fill:      kwargs['fill'] = fill
        if fillcolor: kwargs['fillcolor'] = fillcolor
        fig.add_trace(go.Scatter(**kwargs), row=row, col=1)

    safe_trace(td_['bb_upper'], 'BB Upper', '#1e5070', 1)
    safe_trace(td_['bb_lower'], 'BB Lower', '#1e5070', 1, fill='tonexty', fillcolor='rgba(0,100,150,0.05)')
    safe_trace(td_['sma_20'],   'SMA 20',   '#ffaa00', 1)
    safe_trace(td_['sma_50'],   'SMA 50',   '#00d4ff', 1)
    safe_trace(td_['rsi'],      'RSI',      '#cc88ff', 2)
    fig.add_hline(y=70, line_dash="dash", line_color="#ff4466", line_width=1, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#00ff88", line_width=1, row=2, col=1)

    macd_y = tail_align(td_['macd_hist'])
    macd_x = idx[-len(macd_y):]
    fig.add_trace(go.Bar(x=macd_x, y=macd_y, name='Histogram',
        marker_color=['#00ff88' if v >= 0 else '#ff4466' for v in macd_y], opacity=0.6), row=3, col=1)
    safe_trace(td_['macd'],        'MACD',   '#00d4ff', 3)
    safe_trace(td_['macd_signal'], 'Signal', '#ffaa00', 3)

    fig.update_layout(height=750, xaxis_rangeslider_visible=False, **PLOT_LAYOUT)
    for i in range(1, 4):
        fig.update_xaxes(gridcolor='#1e3a5f', row=i, col=1)
        fig.update_yaxes(gridcolor='#1e3a5f', row=i, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # ── Tabs ───────────────────────────────────────────────────────────────
    st.markdown("---")
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📐 Technical","💰 Fundamental","📰 Sentiment","🤖 ML Detail","🎯 Consensus","🧠 LLM Analyst"])

    with tab1:
        col1, col2 = st.columns(2)
        cur_rsi  = float(td_['rsi'][-1])
        cur_macd = float(td_['macd'][-1])
        cur_sig  = float(td_['macd_signal'][-1])
        sma20    = float(td_['sma_20'][-1])
        sma50    = float(td_['sma_50'][-1])
        cur      = pd_['current_price']

        rsi_label = "OVERSOLD ▲" if cur_rsi < 30 else "OVERBOUGHT ▼" if cur_rsi > 70 else "NEUTRAL ◆"
        rsi_color = "#00ff88" if cur_rsi < 30 else "#ff4466" if cur_rsi > 70 else "#ffaa00"

        with col1:
            st.markdown(f"""<div class="panel"><div class="panel-title">Oscillators</div>
            <table style="width:100%;font-family:'Space Mono',monospace;font-size:0.8rem;">
            <tr><td style="color:#4a7090;padding:4px 0;">RSI (14)</td>
                <td style="text-align:right;color:#e0f0ff;">{cur_rsi:.1f}</td>
                <td style="text-align:right;color:{rsi_color};padding-left:1rem;">{rsi_label}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">MACD</td>
                <td style="text-align:right;color:#e0f0ff;">{cur_macd:.3f}</td>
                <td style="text-align:right;color:{'#00ff88' if cur_macd > cur_sig else '#ff4466'};padding-left:1rem;">
                {'BULLISH' if cur_macd > cur_sig else 'BEARISH'}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Signal Line</td>
                <td style="text-align:right;color:#e0f0ff;" colspan="2">{cur_sig:.3f}</td></tr>
            </table></div>""", unsafe_allow_html=True)

        with col2:
            st.markdown(f"""<div class="panel"><div class="panel-title">Moving Averages</div>
            <table style="width:100%;font-family:'Space Mono',monospace;font-size:0.8rem;">
            <tr><td style="color:#4a7090;padding:4px 0;">SMA 20</td>
                <td style="text-align:right;color:#ffaa00;">${sma20:.2f}</td>
                <td style="text-align:right;color:{'#00ff88' if cur > sma20 else '#ff4466'};padding-left:1rem;">
                {'Above ▲' if cur > sma20 else 'Below ▼'}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">SMA 50</td>
                <td style="text-align:right;color:#00d4ff;">${sma50:.2f}</td>
                <td style="text-align:right;color:{'#00ff88' if cur > sma50 else '#ff4466'};padding-left:1rem;">
                {'Above ▲' if cur > sma50 else 'Below ▼'}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Cross</td>
                <td colspan="2" style="text-align:right;color:{'#00ff88' if sma20 > sma50 else '#ff4466'};">
                {'Golden Cross ✓' if sma20 > sma50 else 'Death Cross ✗'}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">BB Upper</td>
                <td colspan="2" style="text-align:right;color:#e0f0ff;">${float(td_['bb_upper'][-1]):.2f}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">BB Lower</td>
                <td colspan="2" style="text-align:right;color:#e0f0ff;">${float(td_['bb_lower'][-1]):.2f}</td></tr>
            </table></div>""", unsafe_allow_html=True)

    with tab2:
        col1, col2 = st.columns(2)
        mcap_b = fd_['market_cap'] / 1e9 if fd_['market_cap'] else 0
        with col1:
            st.markdown(f"""<div class="panel"><div class="panel-title">Valuation</div>
            <table style="width:100%;font-family:'Space Mono',monospace;font-size:0.8rem;">
            <tr><td style="color:#4a7090;padding:4px 0;">Market Cap</td><td style="text-align:right;color:#e0f0ff;">${mcap_b:.1f}B</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">P/E Ratio</td><td style="text-align:right;color:#e0f0ff;">{fd_['pe_ratio']:.1f}x</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Forward P/E</td><td style="text-align:right;color:#e0f0ff;">{fd_['forward_pe']:.1f}x</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">EPS</td><td style="text-align:right;color:#e0f0ff;">${fd_['eps']:.2f}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Valuation</td>
                <td style="text-align:right;color:{'#00ff88' if fd_['valuation']=='Undervalued' else '#ff4466' if fd_['valuation']=='Overvalued' else '#ffaa00'};">
                {fd_['valuation']}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Target Price</td><td style="text-align:right;color:#00d4ff;">${fd_['target_price']:.2f}</td></tr>
            </table></div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="panel"><div class="panel-title">Financials & Health</div>
            <table style="width:100%;font-family:'Space Mono',monospace;font-size:0.8rem;">
            <tr><td style="color:#4a7090;padding:4px 0;">Profit Margin</td><td style="text-align:right;color:#e0f0ff;">{fd_['profit_margin']:.1f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">ROE</td><td style="text-align:right;color:#e0f0ff;">{fd_['roe']:.1f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Revenue Growth</td>
                <td style="text-align:right;color:{'#00ff88' if fd_['revenue_growth']>0 else '#ff4466'};">{fd_['revenue_growth']:.1f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Earnings Growth</td>
                <td style="text-align:right;color:{'#00ff88' if fd_['earnings_growth']>0 else '#ff4466'};">{fd_['earnings_growth']:.1f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Dividend Yield</td><td style="text-align:right;color:#e0f0ff;">{fd_['dividend_yield']:.2f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">52W Range</td>
                <td style="text-align:right;color:#e0f0ff;">${fd_['fifty_two_week_low']:.0f} – ${fd_['fifty_two_week_high']:.0f}</td></tr>
            </table></div>""", unsafe_allow_html=True)

    with tab3:
        c1, c2, c3 = st.columns(3)
        c1.metric("Sentiment Score", f"{sd_['score']:.2f}")
        c2.metric("Label", sd_['label'])
        c3.metric("Articles", sd_['num_articles'])
        st.caption(f"Model: {sd_.get('model','?')} · News source: {sd_.get('news_source','?')}")
        if sd_.get('is_demo'):
            st.warning("No live news available, so these are synthetic demo headlines. They are excluded from the consensus vote.")

        dist = sd_['distribution']
        fig_sent = go.Figure(go.Bar(
            x=[dist['positive'], dist['neutral'], dist['negative']],
            y=['Positive', 'Neutral', 'Negative'], orientation='h',
            marker_color=['#00ff88', '#ffaa00', '#ff4466'],
            text=[f"{v} articles" for v in [dist['positive'], dist['neutral'], dist['negative']]],
            textposition='inside'
        ))
        fig_sent.update_layout(height=200, title="Sentiment Distribution",
                               paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,26,42,1)',
                               font=dict(family='Space Mono', color='#8ab0c8', size=11),
                               legend=dict(bgcolor='rgba(0,0,0,0)'),
                               hovermode='x unified',
                               margin=dict(l=80,r=20,t=40,b=20))
        st.plotly_chart(fig_sent, use_container_width=True)

        for h in sd_['headlines'][:8]:
            sc  = h['sentiment']
            dot = "🟢" if sc > 0.1 else "🔴" if sc < -0.1 else "🟡"
            st.markdown(f"{dot} **{h['title'][:90]}...**")
            st.caption(f"  {h['source']}  ·  {h['date']}  ·  Score: {sc:.2f}")

    with tab4:
        col1, col2 = st.columns(2)
        dir_color = "#00ff88" if ml_['direction']=='UP' else "#ff4466" if ml_['direction']=='DOWN' else "#ffaa00"
        with col1:
            st.markdown(f"""<div class="panel"><div class="panel-title">ML Prediction Details</div>
            <table style="width:100%;font-family:'Space Mono',monospace;font-size:0.8rem;">
            <tr><td style="color:#4a7090;padding:4px 0;">Direction</td>
                <td style="text-align:right;color:{dir_color};font-size:1rem;">
                {'▲' if ml_['direction']=='UP' else '▼' if ml_['direction']=='DOWN' else '◆'} {ml_['direction']}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Confidence</td><td style="text-align:right;color:#e0f0ff;">{ml_['confidence']:.0f}%</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Current Price</td><td style="text-align:right;color:#e0f0ff;">${ml_['current_price']:.2f}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">7-Day Target</td><td style="text-align:right;color:#00d4ff;">${ml_['target_price']:.2f}</td></tr>
            <tr><td style="color:#4a7090;padding:4px 0;">Expected Return</td>
                <td style="text-align:right;color:{dir_color};">{ml_['expected_return']:+.1f}%</td></tr>
            </table></div>""", unsafe_allow_html=True)

            st.markdown('<div class="panel"><div class="panel-title">Reasons</div>', unsafe_allow_html=True)
            for r in ml_['reasons']:
                st.markdown(f"<span style=\"font-family:'Space Mono',monospace;font-size:0.75rem;color:#8ab0c8;\">→ {r}</span>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            feats = ml_.get('features', {})
            if feats:
                radar_vals = [
                    min(100, max(0, 50 + feats.get('momentum', 0) * 5)),
                    feats.get('rsi', 50),
                    max(0, 100 - feats.get('volatility', 20) * 2),
                    min(100, feats.get('volume_trend', 1) * 50),
                ]
                radar_cats = ['Momentum', 'RSI Pos', 'Low Volat', 'Volume']
                fig_radar = go.Figure(go.Scatterpolar(
                    r=radar_vals + [radar_vals[0]], theta=radar_cats + [radar_cats[0]],
                    fill='toself', line_color='#00d4ff', fillcolor='rgba(0,212,255,0.1)'
                ))
                fig_radar.update_layout(
                    polar=dict(bgcolor='rgba(13,26,42,1)',
                               radialaxis=dict(visible=True, range=[0,100], color='#4a7090', gridcolor='#1e3a5f'),
                               angularaxis=dict(color='#8ab0c8', gridcolor='#1e3a5f')),
                    height=300,
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Space Mono', color='#8ab0c8'),
                    title="Feature Strength",
                    margin=dict(l=40,r=40,t=60,b=40)
                )
                st.plotly_chart(fig_radar, use_container_width=True)

    with tab5:
        agent_signals = {
            'Price Agent':       pd_['signal'],
            'Technical Agent':   td_['overall_signal'],
            'Fundamental Agent': fd_['signal'],
            'Sentiment Agent':   sd_['signal'],
            'ML Agent':          'BUY' if ml_['direction']=='UP' else ('SELL' if ml_['direction']=='DOWN' else 'HOLD'),
        }
        final_sig, votes = get_consensus(agent_signals)
        sig_color = "#00ff88" if final_sig=="BUY" else "#ff4466" if final_sig=="SELL" else "#ffaa00"
        vals = list(agent_signals.values())
        buys = vals.count('BUY'); sells = vals.count('SELL'); holds = vals.count('HOLD')

        st.markdown(f"""
        <div style="text-align:center;padding:2rem;background:#0d1a2a;border:2px solid {sig_color};
                    border-radius:12px;margin-bottom:1.5rem;">
          <div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:#4a7090;letter-spacing:4px;text-transform:uppercase;">Multi-Agent Consensus</div>
          <div style="font-family:'Space Mono',monospace;font-size:3rem;color:{sig_color};font-weight:700;margin:0.5rem 0;">
          {'▲' if final_sig=='BUY' else '▼' if final_sig=='SELL' else '◆'} {final_sig}</div>
          <div style="font-family:'Space Mono',monospace;font-size:0.8rem;color:#8ab0c8;">{votes}/5 agents agree</div>
        </div>""", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 BUY votes", buys)
        c2.metric("🔴 SELL votes", sells)
        c3.metric("🟡 HOLD votes", holds)

        st.markdown("**Individual Agent Signals**")
        for agent, sig in agent_signals.items():
            sc = "#00ff88" if sig=="BUY" else "#ff4466" if sig=="SELL" else "#ffaa00"
            ic = "▲" if sig=="BUY" else "▼" if sig=="SELL" else "◆"
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:0.6rem 1rem;margin:0.3rem 0;background:#0d1a2a;
                        border:1px solid #1e3a5f;border-radius:8px;">
              <span style="font-family:'Space Mono',monospace;font-size:0.8rem;color:#8ab0c8;">{agent}</span>
              <span style="font-family:'Space Mono',monospace;font-size:0.85rem;color:{sc};font-weight:700;">{ic} {sig}</span>
            </div>""", unsafe_allow_html=True)

    with tab6:
        st.markdown("**LLM Analyst Agent** — Claude reads all five agents' outputs and writes a structured investment memo.")
        st.caption(f"Backend: {llm_a.backend_name} · runs on demand · educational tool, not investment advice.")

        memo_key = f"llm_memo_{sym}_{timeframe}"
        if st.button("🧠 Generate investment memo", key=f"btn_{memo_key}"):
            with st.spinner("LLM analyst is reviewing the agents' outputs…"):
                st.session_state[memo_key] = llm_a.analyze(sym, pd_, td_, fd_, sd_, ml_)

        result = st.session_state.get(memo_key)
        if result is None:
            st.info("Press the button to generate a memo for this ticker.")
        elif not result['ok']:
            st.error(result['error'])
        else:
            memo = result['memo']
            esc = lambda x: x.replace("$", r"\$")   # "$" pairs would render as LaTeX math
            mc = "#00ff88" if memo.recommendation=="BUY" else "#ff4466" if memo.recommendation=="SELL" else "#ffaa00"
            st.markdown(f"""
            <div style="text-align:center;padding:1.5rem;background:#0d1a2a;border:2px solid {mc};border-radius:12px;margin-bottom:1rem;">
              <div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:#4a7090;letter-spacing:4px;">LLM RECOMMENDATION</div>
              <div style="font-family:'Space Mono',monospace;font-size:2.4rem;color:{mc};font-weight:700;">{memo.recommendation}</div>
              <div style="font-family:'Space Mono',monospace;font-size:0.8rem;color:#8ab0c8;">
                Conviction: {memo.conviction} · Horizon: {memo.time_horizon.replace('_',' ').title()}</div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"**Executive summary.** {esc(memo.summary)}")

            b1, b2 = st.columns(2)
            with b1:
                st.markdown("#### 🟢 Bull case")
                for x in memo.bull_case: st.markdown(f"- {esc(x)}")
            with b2:
                st.markdown("#### 🔴 Bear case")
                for x in memo.bear_case: st.markdown(f"- {esc(x)}")

            st.markdown("#### ⚠️ Key risks")
            for x in memo.key_risks: st.markdown(f"- {esc(x)}")
            st.markdown("#### ⚖️ Where the agents disagree")
            for x in memo.agent_conflicts: st.markdown(f"- {esc(x)}")
            if memo.data_quality_notes:
                st.markdown("#### 🧪 Data-quality notes")
                for x in memo.data_quality_notes: st.markdown(f"- {esc(x)}")

            if result.get('missing_sections'):
                st.warning(f"The model left these sections short: {', '.join(result['missing_sections'])}. "
                           "A larger model (e.g. qwen2.5:7b) follows the format more reliably.")
            unsupported = result.get('unsupported_numbers', [])
            if unsupported:
                st.warning("🔎 Fact-check: these numbers in the memo do not appear in the input data "
                           f"and may be hallucinated: {', '.join(unsupported)}")
            else:
                st.success("🔎 Fact-check: every number in the memo matches the input data.")

            u = result['usage']
            st.caption(f"Model: {result['model']} · {u['input_tokens']:,} input / {u['output_tokens']:,} output tokens")
            with st.expander("Input sent to the LLM"):
                st.json(result['snapshot'])

# ══════════════════════════════════════════════════════════════════════════════
#  SCREENER MODE
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("### 📋 Multi-Stock Screener")
    st.caption(f"Analyzing {len(symbols)} stocks · {datetime.now().strftime('%H:%M:%S')}")

    results = []
    prog   = st.progress(0)
    status = st.empty()

    for i, sym in enumerate(symbols):
        status.markdown(f"<span style=\"font-family:'Space Mono',monospace;font-size:0.8rem;color:#00d4ff;\">🤖 Analyzing {sym}… ({i+1}/{len(symbols)})</span>", unsafe_allow_html=True)
        try:
            pd_ = price_a.analyze(sym, timeframe)
            td_ = tech_a.analyze(sym, timeframe)
            fd_ = fund_a.analyze(sym)
            sd_ = sent_a.analyze(sym)
            ml_ = ml_a.predict(sym, timeframe)

            sigs = {
                'price': pd_['signal'], 'tech': td_['overall_signal'],
                'fund':  fd_['signal'], 'sent': sd_['signal'],
                'ml':    'BUY' if ml_['direction']=='UP' else ('SELL' if ml_['direction']=='DOWN' else 'HOLD')
            }
            final_sig, _ = get_consensus(sigs)

            results.append({
                'Symbol':      sym,
                'Price':       pd_['current_price'],
                'Change%':     round(pd_['change_percent'], 2),
                'Volume':      int(pd_['volume']),
                'RSI':         round(float(td_['rsi'][-1]), 1),
                'Tech Signal': td_['overall_signal'],
                'ML':          ml_['direction'],
                'ML Conf%':    round(ml_['confidence'], 0),
                'Sentiment':   sd_['label'],
                'PE':          round(fd_['pe_ratio'], 1),
                'Valuation':   fd_['valuation'],
                'Consensus':   final_sig,
            })
        except Exception as e:
            results.append({
                'Symbol': sym, 'Price': 0, 'Change%': 0, 'Volume': 0,
                'RSI': 0, 'Tech Signal': 'ERR', 'ML': 'ERR', 'ML Conf%': 0,
                'Sentiment': 'ERR', 'PE': 0, 'Valuation': 'ERR', 'Consensus': 'ERR'
            })
        prog.progress((i + 1) / len(symbols))

    prog.empty(); status.empty()

    df_res = pd.DataFrame(results)

    # ── Filters ────────────────────────────────────────────────────────────
    st.markdown("#### 🔍 Filters")
    fc1, fc2, fc3 = st.columns(3)
    with fc1: sig_filter = st.multiselect("Consensus",     ["BUY","SELL","HOLD"],          default=["BUY","SELL","HOLD"])
    with fc2: rsi_range  = st.slider("RSI Range",          0, 100, (0, 100))
    with fc3: ml_filter  = st.multiselect("ML Direction",  ["UP","DOWN","SIDEWAYS"],        default=["UP","DOWN","SIDEWAYS"])

    valid = df_res['Consensus'].isin(['BUY','SELL','HOLD'])
    df_res = df_res[valid].copy()

    mask = (
        df_res['Consensus'].isin(sig_filter) &
        df_res['RSI'].between(rsi_range[0], rsi_range[1]) &
        df_res['ML'].isin(ml_filter)
    )
    df_show = df_res[mask].copy()

    # Style
    def color_row(row):
        c = '#0d1a2a'
        if row['Consensus'] == 'BUY':  c = '#0a2a15'
        elif row['Consensus'] == 'SELL': c = '#2a0a0f'
        return [f'background-color:{c}'] * len(row)

    styled = (df_show.style
        .apply(color_row, axis=1)
        .format({'Price':'${:.2f}','Change%':'{:+.2f}%','Volume':'{:,.0f}',
                 'RSI':'{:.1f}','PE':'{:.1f}x','ML Conf%':'{:.0f}%'})
        .map(lambda v: 'color:#00ff88;font-weight:bold' if v in ('BUY','UP') else
                       'color:#ff4466;font-weight:bold' if v in ('SELL','DOWN') else
                       'color:#ffaa00', subset=['Tech Signal','ML','Consensus'])
        .map(lambda v: f'color:{"#00ff88" if v > 0 else "#ff4466"}', subset=['Change%']))

    st.dataframe(styled, use_container_width=True, height=500)

    # Summary
    st.markdown("---")
    st.markdown("#### 📊 Summary")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Avg Change",     f"{df_show['Change%'].mean():+.2f}%")
    s2.metric("Bullish Stocks", f"{(df_show['Change%'] > 0).sum()}/{len(df_show)}")
    s3.metric("Avg RSI",        f"{df_show['RSI'].mean():.1f}")
    s4.metric("ML Bullish",     f"{(df_show['ML']=='UP').sum()}/{len(df_show)}")

    if not df_show.empty:
        fig_bar = go.Figure(go.Bar(
            x=df_show['Symbol'], y=df_show['Change%'],
            marker_color=['#00ff88' if v >= 0 else '#ff4466' for v in df_show['Change%']],
            text=[f"{v:+.2f}%" for v in df_show['Change%']], textposition='outside'
        ))
        fig_bar.update_layout(title="Price Change % by Stock", height=350, **PLOT_LAYOUT,
                              yaxis_title="Change %", xaxis_title="Symbol")
        st.plotly_chart(fig_bar, use_container_width=True)

if auto_refresh:
    time.sleep(60)
    st.rerun()