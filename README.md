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

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r Requirements.txt

# Free local LLM: install Ollama from https://ollama.com, then
ollama pull llama3.2                       # 3B, ~2 GB; larger/better: qwen2.5:7b

streamlit run app.py
```

**Ollama inside WSL (Windows):** WSL shuts down shortly after its last process exits,
which stops Ollama. Use the launcher, which keeps WSL alive and then starts the app:

```
run.bat                      # Command Prompt, or double-click it
.\run.ps1                    # PowerShell; add -Model qwen2.5:7b for a bigger model
```

FinBERT (~440 MB) downloads automatically on first run.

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
