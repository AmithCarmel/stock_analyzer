"""LLM Analyst Agent.

Backends (choose with the LLM_BACKEND environment variable):
  - "ollama" (default): a free, open-source model running locally via Ollama.
                        No API key; data never leaves the machine.
  - "claude":           Claude via the Anthropic API (needs credentials).

Takes the outputs of the five quantitative agents (price, technical,
fundamental, sentiment, ML) and asks Claude to reason over them like a
buy-side equity analyst. The model must answer in a fixed Pydantic schema
(structured outputs), so the dashboard can render the memo without having to
parse free text.
"""

import json
import os
from typing import List, Literal

import requests
from pydantic import BaseModel, Field, ValidationError

DEFAULT_BACKEND = os.getenv("LLM_BACKEND", "ollama").lower()
OLLAMA_URL      = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
CLAUDE_MODEL    = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """You are a senior equity research analyst at an asset manager.
You receive the outputs of five automated analysis agents for one stock:
price action, technical indicators, fundamentals, news sentiment, and a
rule-based momentum model. Write a concise investment memo.

How to reason:
- Weigh the agents against each other; do not just count votes. Explain where
  they agree and where they conflict (e.g. strong momentum but stretched
  valuation).
- Ground every claim in the numbers you were given. Do not invent figures,
  news, or events that are not in the input.
- Treat missing or zero values as "unavailable", not as real data.
- If sentiment is marked as demo data, say it is not reliable and give it no weight.
- Think about risk the way a portfolio manager would: volatility, drawdown
  from the 52-week high, leverage (debt/equity), liquidity (current ratio),
  and valuation risk.
- Keep each list item to one sentence.

This is an educational tool, not investment advice."""


class InvestmentMemo(BaseModel):
    """Structured memo the LLM must return."""

    recommendation: Literal["BUY", "HOLD", "SELL"]
    conviction: Literal["LOW", "MEDIUM", "HIGH"]
    time_horizon: Literal["SHORT_TERM", "MEDIUM_TERM", "LONG_TERM"]
    summary: str = Field(description="Two to three sentence executive summary.")
    bull_case: List[str] = Field(description="Two to four points supporting upside.")
    bear_case: List[str] = Field(description="Two to four points supporting downside.")
    key_risks: List[str] = Field(description="Two to four risks a portfolio manager should monitor.")
    agent_conflicts: List[str] = Field(description="Where the input agents disagree, and how you resolved it.")
    data_quality_notes: List[str] = Field(description="Missing, stale, or demo inputs that limit confidence.")


def _num(x, digits=2):
    """Round floats for the prompt; return None for missing/NaN values."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return round(f, digits)


def build_snapshot(symbol, price, technical, fundamental, sentiment, ml):
    """Reduce the agents' outputs to a compact, JSON-serializable dict.

    Raw arrays and DataFrames are dropped; only the latest values the LLM needs
    are kept, which keeps the prompt small and cheap.
    """
    rsi_series = technical.get("rsi")
    latest_rsi = _num(rsi_series[-1]) if rsi_series is not None and len(rsi_series) else None

    headlines = sentiment.get("headlines", [])

    return {
        "symbol": symbol,
        "price_agent": {
            "current_price": _num(price.get("current_price")),
            "change_percent": _num(price.get("change_percent")),
            "volume_status": price.get("volume_status"),
            "signal": price.get("signal"),
        },
        "technical_agent": {
            "signal": technical.get("overall_signal"),
            "signal_strength_0_100": technical.get("signal_strength"),
            "rsi_14": latest_rsi,
            "macd": _num(technical["macd"][-1]) if len(technical.get("macd", [])) else None,
            "macd_signal": _num(technical["macd_signal"][-1]) if len(technical.get("macd_signal", [])) else None,
            "sma_20": _num(technical["sma_20"][-1]) if len(technical.get("sma_20", [])) else None,
            "sma_50": _num(technical["sma_50"][-1]) if len(technical.get("sma_50", [])) else None,
            "bollinger_upper": _num(technical["bb_upper"][-1]) if len(technical.get("bb_upper", [])) else None,
            "bollinger_lower": _num(technical["bb_lower"][-1]) if len(technical.get("bb_lower", [])) else None,
        },
        "fundamental_agent": {
            "signal": fundamental.get("signal"),
            "valuation": fundamental.get("valuation"),
            "market_cap": fundamental.get("market_cap"),
            "pe_ratio": _num(fundamental.get("pe_ratio")),
            "forward_pe": _num(fundamental.get("forward_pe")),
            "peg_ratio": _num(fundamental.get("peg_ratio")),
            "price_to_book": _num(fundamental.get("price_to_book")),
            "profit_margin_pct": _num(fundamental.get("profit_margin")),
            "roe_pct": _num(fundamental.get("roe")),
            "debt_to_equity": _num(fundamental.get("debt_to_equity")),
            "current_ratio": _num(fundamental.get("current_ratio")),
            "revenue_growth_pct": _num(fundamental.get("revenue_growth")),
            "earnings_growth_pct": _num(fundamental.get("earnings_growth")),
            "dividend_yield_pct": _num(fundamental.get("dividend_yield")),
            "pct_from_52w_high": _num(fundamental.get("percent_from_high")),
            "analyst_consensus": fundamental.get("recommendation"),
            "analyst_target_price": _num(fundamental.get("target_price")),
        },
        "sentiment_agent": {
            "signal": sentiment.get("signal"),
            "label": sentiment.get("label"),
            "avg_polarity_-1_to_1": _num(sentiment.get("score"), 3),
            "num_articles": sentiment.get("num_articles"),
            "is_demo_data": sentiment.get("is_demo", False),
            "model": sentiment.get("model"),
            "news_source": sentiment.get("news_source"),
            "top_headlines": [
                {"title": h.get("title"), "score": _num(h.get("sentiment"), 2)} for h in headlines[:8]
            ],
        },
        "ml_agent": {
            "direction": ml.get("direction"),
            "confidence_pct": _num(ml.get("confidence")),
            "reasons": ml.get("reasons", []),
            "features": ml.get("features", {}),
        },
    }


# ── Backends ────────────────────────────────────────────────────────────────
# Each backend takes (system, user) prompts and returns
# {'ok': True, 'memo': InvestmentMemo, 'model': str, 'usage': {...}} or {'ok': False, 'error': str}.

class OllamaBackend:
    """Local open-source LLM served by Ollama (https://ollama.com). Free, offline."""

    name = "ollama"

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL, timeout: int = 600):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout

    def generate(self, system: str, user: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            # Constrained decoding: Ollama forces the output to match this JSON schema.
            "format": InvestmentMemo.model_json_schema(),
            "options": {"temperature": 0.2},
        }
        try:
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError:
            return {"ok": False, "error": f"Ollama is not running at {self.url}. Install it from ollama.com and start the app."}
        except requests.Timeout:
            return {"ok": False, "error": f"Ollama took longer than {self.timeout}s. Try a smaller model, e.g. OLLAMA_MODEL=llama3.2:3b."}

        if r.status_code == 404:
            return {"ok": False, "error": f"Model '{self.model}' not found. Run: ollama pull {self.model}"}
        if r.status_code != 200:
            return {"ok": False, "error": f"Ollama error ({r.status_code}): {r.text[:300]}"}

        data = r.json()
        try:
            memo = InvestmentMemo.model_validate_json(data["message"]["content"])
        except (KeyError, ValidationError) as e:
            return {"ok": False, "error": f"Model returned output that does not match the memo schema: {e}"}

        return {
            "ok": True,
            "memo": memo,
            "model": f"{self.model} (local, Ollama)",
            "usage": {
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
            },
        }


class ClaudeBackend:
    """Claude via the Anthropic API. Needs `ant auth login` or ANTHROPIC_API_KEY."""

    name = "claude"

    def __init__(self, model: str = CLAUDE_MODEL):
        import anthropic  # imported lazily so the Ollama path does not need it
        self.anthropic = anthropic
        self.model = model
        self.client = anthropic.Anthropic()

    def generate(self, system: str, user: str) -> dict:
        anthropic = self.anthropic
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=InvestmentMemo,
                output_config={"effort": "medium"},
                # On a safety-classifier decline, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError:
            return {"ok": False, "error": "No valid Anthropic credentials. Run `ant auth login` or set ANTHROPIC_API_KEY."}
        except anthropic.RateLimitError:
            return {"ok": False, "error": "Rate limited by the Anthropic API. Try again shortly."}
        except anthropic.APIStatusError as e:
            return {"ok": False, "error": f"Anthropic API error ({e.status_code}): {e.message}"}
        except anthropic.APIConnectionError:
            return {"ok": False, "error": "Could not reach the Anthropic API. Check your connection."}

        if response.stop_reason == "refusal":
            return {"ok": False, "error": "The model declined to produce this memo."}
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            return {"ok": False, "error": f"Incomplete response (stop_reason={response.stop_reason})."}

        return {
            "ok": True,
            "memo": response.parsed_output,
            "model": response.model,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        }


BACKENDS = {"ollama": OllamaBackend, "claude": ClaudeBackend}


class LLMAnalystAgent:
    def __init__(self, backend: str = DEFAULT_BACKEND):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown LLM_BACKEND '{backend}'. Choose one of: {', '.join(BACKENDS)}")
        self.name = "LLM Analyst Agent"
        self.backend_name = backend
        self._backend = None

    @property
    def backend(self):
        # Created lazily so the rest of the dashboard works even if the LLM is unavailable.
        if self._backend is None:
            self._backend = BACKENDS[self.backend_name]()
        return self._backend

    def analyze(self, symbol, price, technical, fundamental, sentiment, ml) -> dict:
        snapshot = build_snapshot(symbol, price, technical, fundamental, sentiment, ml)
        user_msg = (
            f"Agent outputs for {symbol}:\n\n"
            f"```json\n{json.dumps(snapshot, indent=2, default=str)}\n```\n\n"
            "Write the investment memo."
        )
        try:
            result = self.backend.generate(SYSTEM_PROMPT, user_msg)
        except Exception as e:  # e.g. Claude backend with no credentials configured at all
            result = {"ok": False, "error": f"{self.backend_name} backend failed: {e}"}
        result["snapshot"] = snapshot
        return result
