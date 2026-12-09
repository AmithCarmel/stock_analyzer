# StockAI — Multi-Agent Stock Analyzer with an LLM Analyst

A Streamlit dashboard in which five quantitative agents analyse a stock and an
LLM analyst agent reasons over their outputs to write a structured investment memo.
Runs entirely free and locally (open-source LLM via Ollama, FinBERT via Hugging Face).

> Educational project, not investment advice.

## Architecture

```
            yfinance / Yahoo Finance / NewsAPI
                          │
  ┌───────────┬───────────┼────────────┬──────────────┐
  ▼           ▼           ▼            ▼              ▼
Price     Technical   Fundamental   Sentiment      Momentum
agent     agent       agent         agent          model agent
(volume,  (RSI, MACD, (P/E, PEG,    (FinBERT on    (rule-based
 change)   SMA, BB)    ROE, D/E,     news           scoring)
                       margins)      headlines)
  └───────────┴───────────┼────────────┴──────────────┘
                          ▼
              Compact JSON snapshot
                          ▼
                 LLM Analyst agent
        (Ollama: Llama 3.2 local · or Claude API)
                          ▼
       Schema-validated investment memo (Pydantic):
   recommendation · conviction · horizon · bull/bear case
         key risks · agent conflicts · data-quality notes
```

## Screenshots

**Dashboard**: key figures from every agent, plus a candlestick chart with Bollinger bands, SMA 20/50, RSI and MACD.

![Dashboard](docs/screenshots/dashboard.png)

**Technical tab**: oscillator and trend readings with their signals.

![Technical analysis](docs/screenshots/technical.png)

**LLM analyst**: an investment memo with bull/bear cases, key risks, where the agents disagree,
data-quality notes, the conviction guardrail and the numeric fact-check.

![LLM investment memo](docs/screenshots/llm-memo.png)

## Features

- **LLM analyst agent** ([agents/llm_agent.py](agents/llm_agent.py)): weighs conflicting agent
  signals instead of counting votes; output constrained to a JSON schema and validated with
  Pydantic. Pluggable backend: local Ollama (default, free, data stays on the machine) or the
  Claude API.
- **FinBERT sentiment** ([agents/sentiment_agent.py](agents/sentiment_agent.py)): financial-domain
  BERT scores headlines as P(positive) − P(negative). Live news from NewsAPI or Yahoo Finance;
  synthetic demo headlines are flagged and excluded from the consensus vote.
- **Fundamentals**: valuation (P/E, forward P/E, PEG, P/B), profitability (margin, ROE, ROA),
  balance-sheet health (debt/equity, current ratio), growth, dividend yield, analyst targets.
- **Technicals**: RSI(14), MACD, SMA 20/50, Bollinger Bands, candlestick charts.
- **Screener mode**: run all agents across a watch-list with filters.

## Project structure

```
app.py                  Entry point: page setup, sidebar, routing
agents/
  market_data.py        Cached Yahoo Finance price history shared by all agents
  price_agent.py        Price, daily change, volume status
  technical_agent.py    RSI, MACD, SMA 20/50, Bollinger Bands
  fundamental_agent.py  Valuation, profitability, balance-sheet health
  sentiment_agent.py    FinBERT headline sentiment
  ml_agent.py           Rule-based momentum model
  llm_agent.py          LLM analyst: prompt, guardrails, fact-check, Ollama/Claude backends
ui/
  theme.py              Colours, CSS and chart styling
  icons.py              SVG line icons
  components.py         Cards, tables, badges, memo layout
  charts.py             Plotly figures
  views.py              Single-stock and screener pages
.streamlit/config.toml  Dark theme
run.ps1 / run.bat       Launchers that keep WSL (and Ollama) running
```

## Run it locally

### Prerequisites

- **Python 3.10+** (developed on 3.12)
- **Git**
- **Ollama** for the free local LLM: <https://ollama.com>. On Windows, the native installer
  or Ollama inside WSL both work.
- About **4 GB of free disk space** (CPU PyTorch + FinBERT + the Llama 3.2 model)
- No GPU and no API keys needed

### 1. Clone the repository

```bash
git clone https://github.com/AmithCarmel/stock_analyzer.git
cd stock_analyzer
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r Requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r Requirements.txt
```

The CPU build of PyTorch is about 200 MB; the default build bundles CUDA and is several GB.

### 3. Download the local LLM (one time)

```bash
ollama pull llama3.2        # 3B model, ~2 GB
# optional, better reasoning but ~2x slower:
ollama pull qwen2.5:7b      # ~4.7 GB
```

If Ollama is installed inside WSL, run these inside WSL, e.g.
`wsl -d Ubuntu-22.04 -- ollama pull llama3.2`.

### 4. Start the dashboard

| Your setup | Command |
|---|---|
| Ollama installed natively (Windows/macOS/Linux) | `streamlit run app.py` |
| Ollama inside WSL, from PowerShell | `.\run.ps1` |
| Ollama inside WSL, from Command Prompt (or double-click) | `run.bat` |

WSL shuts itself down a few seconds after its last process exits, which also stops Ollama.
`run.ps1` / `run.bat` keep WSL alive, wait for Ollama to respond, then start Streamlit.
Options: `.\run.ps1 -Model qwen2.5:7b` for a different model, `-Distro <name>` if your WSL
distribution is not `Ubuntu-22.04` (list them with `wsl -l -v`).

### 5. Use it

1. Open <http://localhost:8501> (it usually opens automatically).
2. Enter a ticker (e.g. `AAPL`, `MSFT`, `JPM`) and pick a timeframe.
3. Browse the Technical, Fundamental, Sentiment, ML and Consensus tabs.
4. Open the **LLM analyst** tab and click **Generate investment memo**. On a laptop CPU this takes
   about 1–2 minutes with `llama3.2`.
5. Stop the app with **Ctrl+C** in the terminal.

The first run downloads FinBERT (~440 MB) from Hugging Face automatically.

### Troubleshooting

| Problem | Fix |
|---|---|
| "Yahoo Finance is rate-limiting requests" / "No price data" | Yahoo throttles or is briefly down. Wait a minute, then press **R** in the browser to rerun. Data is cached for 5 minutes. |
| "Ollama is not running at http://localhost:11434" | Start Ollama. With WSL, launch via `run.ps1` / `run.bat` instead of `streamlit run`. |
| "Model 'llama3.2' not found" | Run `ollama pull llama3.2` (inside WSL if Ollama lives there). |
| Memo takes several minutes | Expected on CPU. Use `llama3.2` (fastest) rather than a 7B+ model. |
| Sentiment tab shows "synthetic demo headlines" | No live news was available (no NewsAPI key and Yahoo news unreachable). Demo headlines are excluded from the consensus vote. |
| `.\run.ps1` opens Notepad or "Select an app" | You are in Command Prompt; use `run.bat`, or run `.\run.ps1` from PowerShell. |
| PowerShell says running scripts is disabled | `powershell -ExecutionPolicy Bypass -File .\run.ps1` |

### Configuration (environment variables)

| Variable       | Default                  | Purpose                                  |
|----------------|--------------------------|------------------------------------------|
| `LLM_BACKEND`  | `ollama`                 | `ollama` (free, local) or `claude`       |
| `OLLAMA_MODEL` | `llama3.2`               | Any model pulled into Ollama             |
| `OLLAMA_URL`   | `http://localhost:11434` | Ollama server                            |
| `CLAUDE_MODEL` | `claude-opus-5-5`        | Used when `LLM_BACKEND=claude`           |

The Claude backend needs `ant auth login` or `ANTHROPIC_API_KEY`.

## Known limitations

- The momentum "ML" agent is rule-based scoring, not a trained model.
- Headline-level sentiment (FinBERT included) can misread comparative phrasing such as
  "fell less than feared".
- Fundamental thresholds (e.g. sector P/E of 20) are simplified and not sector-specific.

## License

This project is licensed under the MIT License.

## Author

**AmithCarmel**
GitHub: [@AmithCarmel](https://github.com/AmithCarmel)
