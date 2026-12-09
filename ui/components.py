from html import escape

import streamlit as st

from ui.icons import icon
from ui.theme import (ACCENT, BORDER, MUTED, NEGATIVE, POSITIVE, SIGNAL_COLORS, SUBTLE,
                      TEXT, WARNING)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def text(value) -> str:
    # Escape "$" too, otherwise Streamlit renders "$...$" spans as LaTeX.
    return escape(str(value)).replace("$", "&#36;")


def tone(value: float, neutral_band: float = 0.0) -> str:
    if value > neutral_band:
        return POSITIVE
    if value < -neutral_band:
        return NEGATIVE
    return MUTED


def badge(signal: str) -> str:
    color = SIGNAL_COLORS.get(signal, MUTED)
    return f'<span class="badge" style="color:{color}">{text(signal)}</span>'


def brand() -> None:
    html(f"""
    <div class="brand">
      <div class="brand-mark">{icon("logo", 18, ACCENT)}</div>
      <div><div class="brand-name">StockAI</div><div class="brand-sub">Equity research workbench</div></div>
    </div>""")


def side_label(label: str) -> None:
    html(f'<div class="side-label">{text(label)}</div>')


def agent_list(names) -> None:
    html("".join(f'<div class="agent-row"><span class="dot"></span>{text(n)}</div>' for n in names))


def page_header(title: str, ticker: str = "", meta_lines=()) -> None:
    ticker_html = f' <span class="ticker">{text(ticker)}</span>' if ticker else ""
    meta = "<br>".join(text(line) for line in meta_lines)
    html(f"""
    <div class="page-header">
      <h1 class="page-title">{text(title)}{ticker_html}</h1>
      <div class="page-meta">{meta}</div>
    </div>""")


def kpi_grid(items) -> None:
    """items: (label, value, sub, sub_color) tuples."""
    cells = "".join(
        f'<div class="kpi"><div class="kpi-label">{text(label)}</div>'
        f'<div class="kpi-value">{text(value)}</div>'
        f'<div class="kpi-sub" style="color:{color or MUTED}">{text(sub)}</div></div>'
        for label, value, sub, color in items
    )
    html(f'<div class="kpi-grid">{cells}</div>')


def stat_card(title: str, icon_name: str, rows) -> None:
    """rows: (label, value) or (label, value, note, note_color) tuples."""
    body = ""
    for row in rows:
        label, value = row[0], row[1]
        note = ""
        if len(row) > 2 and row[2]:
            note = f'<td class="note" style="color:{row[3] if len(row) > 3 else MUTED}">{text(row[2])}</td>'
        colspan = "" if note else ' colspan="2"'
        body += f'<tr><td>{text(label)}</td><td class="v num"{colspan}>{text(value)}</td>{note}</tr>'
    html(f"""
    <div class="card">
      <div class="card-title">{icon(icon_name, 16, MUTED)}{text(title)}</div>
      <table class="stat-table">{body}</table>
    </div>""")


def section_title(title: str, icon_name: str, color: str = MUTED) -> None:
    html(f'<div class="section-title">{icon(icon_name, 17, color)}{text(title)}</div>')


def point_list(points, color: str) -> None:
    if not points:
        html(f'<div class="point muted">None reported.</div>')
        return
    html("".join(
        f'<div class="point"><span class="marker" style="background:{color}"></span><span>{text(p)}</span></div>'
        for p in points
    ))


def status(message: str, ok: bool) -> None:
    color = POSITIVE if ok else WARNING
    html(f'<div class="status" style="color:{color};border-color:{color}55;background:{color}12">'
         f'{icon("check" if ok else "alert", 16, color)}<span>{text(message)}</span></div>')


def headline_list(headlines) -> None:
    rows = ""
    for h in headlines:
        score = h["sentiment"]
        rows += (f'<div class="headline"><span class="tone" style="background:{tone(score, 0.1)}"></span>'
                 f'<div><div class="title">{text(h["title"])}</div>'
                 f'<div class="meta">{text(h["source"])} &middot; {text(h["date"])} &middot; '
                 f'score <span class="num">{score:+.2f}</span></div></div></div>')
    html(rows)


def verdict(label: str, call: str, meta) -> None:
    """meta: (label, value) pairs shown on the right."""
    color = SIGNAL_COLORS.get(call, ACCENT)
    meta_html = "".join(f'<div><div class="verdict-label">{text(k)}</div><div class="value">{text(v)}</div></div>'
                        for k, v in meta)
    html(f"""
    <div class="verdict" style="border-left-color:{color}">
      <div><div class="verdict-label">{text(label)}</div><div class="verdict-call" style="color:{color}">{text(call)}</div></div>
      <div class="verdict-meta">{meta_html}</div>
    </div>""")


def vote_table(votes: dict) -> None:
    rows = "".join(f'<tr><td>{text(agent)}</td><td class="v">{badge(signal)}</td></tr>'
                   for agent, signal in votes.items())
    html(f'<div class="card"><div class="card-title">{icon("list", 16, MUTED)}Agent signals</div>'
         f'<table class="stat-table">{rows}</table></div>')


def investment_memo(result: dict) -> None:
    memo = result["memo"]
    verdict("LLM recommendation", memo.recommendation, [
        ("Conviction", memo.conviction.title()),
        ("Horizon", memo.time_horizon.replace("_", " ").title()),
    ])
    html(f'<p style="color:{TEXT};font-size:.95rem;line-height:1.6">{text(memo.summary)}</p>')

    left, right = st.columns(2, gap="large")
    with left:
        section_title("Bull case", "trending-up", POSITIVE)
        point_list(memo.bull_case, POSITIVE)
    with right:
        section_title("Bear case", "trending-down", NEGATIVE)
        point_list(memo.bear_case, NEGATIVE)

    section_title("Key risks", "shield", WARNING)
    point_list(memo.key_risks, WARNING)
    section_title("Where the agents disagree", "split")
    point_list(memo.agent_conflicts, ACCENT)
    if memo.data_quality_notes:
        section_title("Data quality", "database")
        point_list(memo.data_quality_notes, SUBTLE)

    if result.get("missing_sections"):
        status(f"The model left these sections short: {', '.join(result['missing_sections'])}. "
               "A larger model such as qwen2.5:7b follows the format more reliably.", ok=False)
    unsupported = result.get("unsupported_numbers", [])
    if unsupported:
        status("Fact-check: these numbers do not appear in the input data and may be hallucinated: "
               + ", ".join(unsupported), ok=False)
    else:
        status("Fact-check passed: every number in the memo matches the input data.", ok=True)

    usage = result["usage"]
    st.caption(f"{result['model']} · {usage['input_tokens']:,} input / {usage['output_tokens']:,} output tokens")
    with st.expander("Input sent to the model"):
        st.json(result["snapshot"])


def divider() -> None:
    html(f'<hr style="border:none;border-top:1px solid {BORDER};margin:1.2rem 0">')
