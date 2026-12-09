import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui.theme import ACCENT, GRID, MUTED, NEGATIVE, PLOT_LAYOUT, POSITIVE, SURFACE, WARNING

SMA20_COLOR = WARNING
SMA50_COLOR = ACCENT
BAND_COLOR = "#3a4656"


def _tail(values, n):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return values[-n:]


def price_chart(history: pd.DataFrame, tech: dict) -> go.Figure:
    if isinstance(history.columns, pd.MultiIndex):
        history.columns = history.columns.get_level_values(0)
    idx, n = history.index, len(history)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.05, subplot_titles=("Price", "RSI (14)", "MACD"))

    def line(values, name, color, row, **extra):
        y = _tail(values, n)
        fig.add_trace(go.Scatter(x=idx[-len(y):], y=y, name=name, line=dict(color=color, width=1.4), **extra),
                      row=row, col=1)

    line(tech["bb_upper"], "Bollinger upper", BAND_COLOR, 1, showlegend=False)
    line(tech["bb_lower"], "Bollinger bands", BAND_COLOR, 1, fill="tonexty", fillcolor="rgba(79,140,255,0.05)")
    fig.add_trace(go.Candlestick(x=idx, open=history["Open"], high=history["High"], low=history["Low"],
                                 close=history["Close"], name="Price",
                                 increasing_line_color=POSITIVE, decreasing_line_color=NEGATIVE),
                  row=1, col=1)
    line(tech["sma_20"], "SMA 20", SMA20_COLOR, 1)
    line(tech["sma_50"], "SMA 50", SMA50_COLOR, 1)

    line(tech["rsi"], "RSI", "#a78bfa", 2, showlegend=False)
    for level, color in ((70, NEGATIVE), (30, POSITIVE)):
        fig.add_hline(y=level, line_dash="dot", line_color=color, line_width=1, row=2, col=1)

    hist = _tail(tech["macd_hist"], n)
    fig.add_trace(go.Bar(x=idx[-len(hist):], y=hist, name="Histogram", showlegend=False, opacity=0.55,
                         marker_color=[POSITIVE if v >= 0 else NEGATIVE for v in hist]), row=3, col=1)
    line(tech["macd"], "MACD", ACCENT, 3, showlegend=False)
    line(tech["macd_signal"], "Signal", WARNING, 3, showlegend=False)

    fig.update_layout(height=720, xaxis_rangeslider_visible=False, **PLOT_LAYOUT)
    fig.update_annotations(font=dict(size=12, color=MUTED), x=0, xanchor="left")
    fig.update_xaxes(**GRID)
    fig.update_yaxes(**GRID)
    return fig


def sentiment_distribution(dist: dict) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    values = [dist["positive"], dist["neutral"], dist["negative"]]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", text=values, textposition="outside",
                           marker_color=[POSITIVE, MUTED, NEGATIVE]))
    fig.update_layout(**{**PLOT_LAYOUT, "height": 190, "margin": dict(l=70, r=30, t=10, b=20),
                         "showlegend": False, "hovermode": False})
    fig.update_xaxes(**GRID, title=None)
    fig.update_yaxes(**GRID, autorange="reversed")
    return fig


def feature_profile(features: dict) -> go.Figure:
    # Rescale the momentum model's raw features to a common 0-100 range for comparison.
    values = [
        min(100, max(0, 50 + features.get("momentum", 0) * 5)),
        features.get("rsi", 50),
        max(0, 100 - features.get("volatility", 20) * 2),
        min(100, features.get("volume_trend", 1) * 50),
    ]
    labels = ["Momentum", "RSI", "Stability", "Volume trend"]
    fig = go.Figure(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1], fill="toself",
                                    line_color=ACCENT, fillcolor="rgba(79,140,255,0.15)"))
    fig.update_layout(
        height=320, paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color=MUTED),
        margin=dict(l=50, r=50, t=30, b=30), showlegend=False,
        polar=dict(bgcolor=SURFACE, radialaxis=dict(range=[0, 100], gridcolor=GRID["gridcolor"], color=MUTED),
                   angularaxis=dict(gridcolor=GRID["gridcolor"], color=MUTED)),
    )
    return fig


def change_by_symbol(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(x=df["Symbol"], y=df["Change %"],
                           marker_color=[POSITIVE if v >= 0 else NEGATIVE for v in df["Change %"]],
                           text=[f"{v:+.2f}%" for v in df["Change %"]], textposition="outside"))
    fig.update_layout(height=340, showlegend=False, **PLOT_LAYOUT)
    fig.update_xaxes(**GRID)
    fig.update_yaxes(**GRID, title="Daily change (%)")
    return fig
