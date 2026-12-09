BG = "#0b0f14"
SURFACE = "#121821"
SURFACE_ALT = "#161d28"
BORDER = "#222b38"
TEXT = "#e6e9ef"
MUTED = "#8b95a5"
SUBTLE = "#5c6676"
ACCENT = "#4f8cff"
POSITIVE = "#2fb67c"
NEGATIVE = "#e5534b"
WARNING = "#d9a441"

SIGNAL_COLORS = {"BUY": POSITIVE, "UP": POSITIVE, "SELL": NEGATIVE, "DOWN": NEGATIVE,
                 "HOLD": WARNING, "SIDEWAYS": WARNING}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}

section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

.num {{ font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}
.muted {{ color: {MUTED}; }}
.icon {{ display: inline-block; vertical-align: -3px; }}

.brand {{ display: flex; align-items: center; gap: .6rem; padding: .2rem 0 1rem; }}
.brand-mark {{ width: 32px; height: 32px; border-radius: 8px; background: {ACCENT}1f;
              display: flex; align-items: center; justify-content: center; }}
.brand-name {{ font-weight: 700; font-size: 1.05rem; color: {TEXT}; line-height: 1.1; }}
.brand-sub {{ font-size: .75rem; color: {MUTED}; }}

.side-label {{ font-size: .72rem; font-weight: 600; color: {MUTED}; text-transform: uppercase;
              letter-spacing: .06em; margin: 1.2rem 0 .5rem; }}
.agent-row {{ display: flex; align-items: center; gap: .55rem; padding: .32rem 0;
             font-size: .85rem; color: {TEXT}; }}
.agent-row .dot {{ width: 7px; height: 7px; border-radius: 50%; background: {POSITIVE}; }}

.page-header {{ display: flex; justify-content: space-between; align-items: flex-end;
               border-bottom: 1px solid {BORDER}; padding-bottom: 1rem; margin-bottom: 1.4rem; }}
.page-title {{ font-size: 1.6rem; font-weight: 700; color: {TEXT}; margin: 0; }}
.page-title .ticker {{ color: {ACCENT}; }}
.page-meta {{ font-size: .8rem; color: {MUTED}; text-align: right; line-height: 1.6; }}

.kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: .8rem; margin-bottom: 1.4rem; }}
.kpi {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: .9rem 1rem; }}
.kpi-label {{ font-size: .72rem; font-weight: 600; color: {MUTED}; text-transform: uppercase; letter-spacing: .05em; }}
.kpi-value {{ font-size: 1.45rem; font-weight: 600; color: {TEXT}; margin: .25rem 0 .1rem;
              font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: .8rem; color: {MUTED}; }}

.card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px;
        padding: 1.1rem 1.2rem; margin-bottom: 1rem; }}
.card-title {{ display: flex; align-items: center; gap: .5rem; font-size: .9rem; font-weight: 600;
              color: {TEXT}; margin-bottom: .8rem; }}

.stat-table, .stat-table tr, .stat-table td {{ border: none; background: transparent; }}
.stat-table {{ width: 100%; border-collapse: collapse; font-size: .86rem; margin: 0; }}
.stat-table td {{ padding: .45rem 0; border-bottom: 1px solid {BORDER}; }}
.stat-table tr:last-child td {{ border-bottom: none; }}
.stat-table td:first-child {{ color: {MUTED}; }}
.stat-table td.v {{ text-align: right; color: {TEXT}; }}
.stat-table td.note {{ text-align: right; width: 34%; }}

.badge {{ display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .72rem;
         font-weight: 600; letter-spacing: .03em; border: 1px solid currentColor; }}

.section-title {{ display: flex; align-items: center; gap: .5rem; font-size: 1rem; font-weight: 600;
                 color: {TEXT}; margin: 1.4rem 0 .6rem; }}
.point {{ display: flex; gap: .6rem; padding: .5rem 0; border-bottom: 1px solid {BORDER};
         font-size: .9rem; color: {TEXT}; line-height: 1.45; }}
.point:last-child {{ border-bottom: none; }}
.point .marker {{ flex: 0 0 4px; border-radius: 2px; margin: .2rem 0; }}

.verdict {{ display: flex; align-items: center; justify-content: space-between; background: {SURFACE};
           border: 1px solid {BORDER}; border-left-width: 4px; border-radius: 10px;
           padding: 1.1rem 1.3rem; margin: .8rem 0 1rem; }}
.verdict-call {{ font-size: 1.9rem; font-weight: 700; line-height: 1; }}
.verdict-label {{ font-size: .72rem; font-weight: 600; color: {MUTED}; text-transform: uppercase;
                 letter-spacing: .05em; margin-bottom: .35rem; }}
.verdict-meta {{ display: flex; gap: 2rem; text-align: right; }}
.verdict-meta .value {{ font-size: .95rem; font-weight: 600; color: {TEXT}; }}

.status {{ display: flex; align-items: center; gap: .55rem; padding: .7rem 1rem; border-radius: 8px;
          font-size: .86rem; margin: .8rem 0; border: 1px solid; }}

.headline {{ display: flex; gap: .7rem; padding: .6rem 0; border-bottom: 1px solid {BORDER}; }}
.headline .tone {{ width: 8px; height: 8px; border-radius: 50%; margin-top: .45rem; flex: 0 0 8px; }}
.headline .title {{ font-size: .88rem; color: {TEXT}; }}
.headline .meta {{ font-size: .75rem; color: {MUTED}; margin-top: .15rem; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ font-size: .88rem; font-weight: 500; color: {MUTED}; padding: .6rem 0; }}
.stTabs [aria-selected="true"] {{ color: {TEXT}; }}

.stButton > button {{ background: {ACCENT}; color: #fff; border: none; border-radius: 8px;
                     font-weight: 600; padding: .5rem 1.1rem; }}
.stButton > button p {{ color: #fff; font-weight: 600; }}
.stButton > button:hover {{ background: #3f7af0; color: #fff; }}
</style>
"""

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=SURFACE,
    font=dict(family="Inter, sans-serif", color=MUTED, size=11),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
    margin=dict(l=50, r=20, t=40, b=30),
    hovermode="x unified",
)
GRID = dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER)
