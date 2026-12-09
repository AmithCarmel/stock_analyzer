"""LLM analyst agent: turns the five quant agents' outputs into a structured investment memo."""

import json
import os
import re
from typing import List, Literal

import requests
from pydantic import BaseModel, Field, ValidationError

DEFAULT_BACKEND = os.getenv("LLM_BACKEND", "ollama").lower()
OLLAMA_URL      = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.2")
CLAUDE_MODEL    = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """You are a senior equity research analyst at an asset manager.
You receive the outputs of five automated analysis agents for one stock
(price action, technical indicators, fundamentals, news sentiment, and a
rule-based momentum model), plus "precomputed_interpretations": facts that
were calculated in code. Write a concise investment memo.

Rules:
1. Cite numbers. Every bull_case, bear_case and key_risks item must name at
   least one specific metric with its value from the input, e.g.
   "P/E of 39.4 is well above the simplified sector average of 20".
2. Use only the input. Do not invent figures, news, events, or comparisons
   (such as "historical average") that are not in the input.
3. Trust precomputed_interpretations. They are already correct (for example
   which RSI zone the stock is in, whether MACD is above its signal line).
   Do not re-derive them differently.
4. Be consistent. State each agent's output exactly as given (e.g. if the
   momentum model says SIDEWAYS, never call it upward). No item may contradict
   another item or the summary. A strength (e.g. low leverage) belongs in
   bull_case, never in bear_case or key_risks, and vice versa.
5. Missing values (null or 0 for ratios) are "unavailable", not real data.
6. If sentiment is_demo_data is true, say so once in data_quality_notes and give
   sentiment no weight anywhere else.
7. Weigh the agents; do not just count votes. In agent_conflicts, name the two
   agents, what each says, and which you weight more and why.
8. key_risks: consider, where data exists, valuation (P/E, forward P/E, PEG,
   P/B), leverage (debt/equity), liquidity (current ratio), distance from the
   52-week high, and weak or conflicting technical signals.
9. Conviction: HIGH only if most agents and the fundamentals point the same
   way; LOW if they conflict or key data is missing.
10. One sentence per list item. Plain, professional language.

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
    """Keep only the latest scalar values the model needs; arrays and DataFrames are dropped."""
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
            # Demo headlines are withheld entirely; small models quote them even when told not to.
            "top_headlines": (
                "withheld: demo data" if sentiment.get("is_demo") else
                [{"title": h.get("title"), "score": _num(h.get("sentiment"), 2)} for h in headlines[:8]]
            ),
        },
        "ml_agent": {
            "direction": ml.get("direction"),
            "confidence_pct": _num(ml.get("confidence")),
            "reasons": ml.get("reasons", []),
            "features": ml.get("features", {}),
        },
    }


def derive_facts(snap: dict) -> list:
    """Interpret indicators in code; small models get numeric comparisons wrong."""
    t, f, p, m = snap["technical_agent"], snap["fundamental_agent"], snap["price_agent"], snap["ml_agent"]
    facts = []

    rsi = t.get("rsi_14")
    if rsi is not None:
        zone = "overbought (above 70)" if rsi > 70 else "oversold (below 30)" if rsi < 30 else "neutral zone (between 30 and 70)"
        facts.append(f"RSI(14) is {rsi}: {zone}.")
    if t.get("macd") is not None and t.get("macd_signal") is not None:
        rel = "above" if t["macd"] > t["macd_signal"] else "below"
        tone = "bullish" if rel == "above" else "bearish"
        facts.append(f"MACD ({t['macd']}) is {rel} its signal line ({t['macd_signal']}): short-term momentum is {tone}.")
    price, s20, s50 = p.get("current_price"), t.get("sma_20"), t.get("sma_50")
    if price and s20 and s50:
        facts.append(f"Price {price} is {'above' if price > s20 else 'below'} the 20-day SMA ({s20}) "
                     f"and {'above' if price > s50 else 'below'} the 50-day SMA ({s50}); "
                     f"the 20-day SMA is {'above' if s20 > s50 else 'below'} the 50-day (short-term trend {'up' if s20 > s50 else 'down'}).")
    bu, bl = t.get("bollinger_upper"), t.get("bollinger_lower")
    if price and bu and bl:
        pos = "above the upper band" if price > bu else "below the lower band" if price < bl else "inside the Bollinger Bands"
        facts.append(f"Price is {pos} ({bl} to {bu}).")
    if p.get("change_percent") is not None:
        facts.append(f"Latest daily change is {p['change_percent']}%, a single-day move (not a trend on its own).")

    pe, fpe = f.get("pe_ratio"), f.get("forward_pe")
    if pe:
        facts.append(f"Trailing P/E is {pe} versus a simplified sector average of 20 "
                     f"({'above' if pe > 20 else 'below'}); the fundamental agent rates valuation '{f.get('valuation')}'.")
    if pe and fpe:
        facts.append(f"Forward P/E ({fpe}) is {'below' if fpe < pe else 'above'} trailing P/E ({pe}): "
                     f"earnings are expected to {'grow' if fpe < pe else 'shrink'}.")
    peg = f.get("peg_ratio")
    if peg:
        facts.append(f"PEG ratio is {peg} ({'above 2, expensive relative to growth' if peg > 2 else 'below 1, cheap relative to growth' if peg < 1 else 'between 1 and 2, roughly fair for its growth'}).")
    cr = f.get("current_ratio")
    if cr:
        facts.append(f"Current ratio is {cr} ({'below 1, weak short-term liquidity' if cr < 1 else 'between 1 and 1.5, thin liquidity cushion' if cr < 1.5 else 'above 1.5, comfortable liquidity'}).")
    de = f.get("debt_to_equity")
    facts.append(f"Debt/equity is {de}x ({'high leverage' if de > 2 else 'moderate leverage' if de > 1 else 'low leverage'})."
                 if de is not None else "Debt/equity is unavailable (common for banks).")
    if f.get("pct_from_52w_high") is not None:
        facts.append(f"Price is {abs(f['pct_from_52w_high'])}% below its 52-week high.")
    tgt = f.get("analyst_target_price")
    if price and tgt:
        up = round((tgt - price) / price * 100, 1)
        facts.append(f"Analyst mean target {tgt} implies {up}% {'upside' if up >= 0 else 'downside'}; consensus rating is '{f.get('analyst_consensus')}'.")
    mc = f.get("market_cap")
    if mc:
        facts.append(f"Market cap is ${mc / 1e9:,.1f} billion.")

    facts.append(f"Momentum model output is {m.get('direction')} with {m.get('confidence_pct')}% confidence.")
    facts.append(f"Technical agent signal is {t.get('signal')} with strength {t.get('signal_strength_0_100')}/100.")
    return facts


# Indicator thresholds and window lengths the memo may cite without them being in the data.
_ALLOWED_CONSTANTS = {0, 1, 1.5, 2, 9, 12, 14, 20, 26, 30, 50, 52, 70, 100}
_NUM_RE = re.compile(r"(?<![A-Za-z_\d.])-?\d[\d,]*(?:\.\d+)?")


def _collect_numbers(obj, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        for tok in _NUM_RE.findall(obj):
            try:
                out.append(float(tok.replace(",", "")))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)


def find_unsupported_numbers(memo: "InvestmentMemo", snapshot: dict) -> list:
    """Return numbers in the memo that do not appear anywhere in the input."""
    source = []
    _collect_numbers(snapshot, source)
    texts = [memo.summary, *memo.bull_case, *memo.bear_case, *memo.key_risks,
             *memo.agent_conflicts, *memo.data_quality_notes]

    def supported(n):
        if abs(n) in _ALLOWED_CONSTANTS:
            return True
        for v in source:
            for cand in (v, v * 100, v / 100, -v):
                if abs(n - cand) <= max(0.051, 0.011 * abs(cand)):
                    return True
        return False

    flagged = []
    for text in texts:
        for tok in _NUM_RE.findall(text):
            try:
                n = float(tok.replace(",", ""))
            except ValueError:
                continue
            if not supported(n) and tok not in flagged:
                flagged.append(tok)
    return flagged


# Item limits per section: enforced by Ollama's JSON schema and re-checked for every backend.
SECTION_LIMITS = {"bull_case": (2, 4), "bear_case": (2, 4), "key_risks": (2, 4),
                  "agent_conflicts": (1, 3), "data_quality_notes": (0, 3)}


def memo_json_schema() -> dict:
    """InvestmentMemo's JSON schema with item-count limits added."""
    schema = InvestmentMemo.model_json_schema()
    for name, (lo, hi) in SECTION_LIMITS.items():
        schema["properties"][name]["minItems"] = lo
        schema["properties"][name]["maxItems"] = hi
    return schema


def missing_sections(memo: "InvestmentMemo") -> list:
    return [name for name, (lo, _) in SECTION_LIMITS.items() if len(getattr(memo, name)) < lo]


def agent_votes(snapshot: dict) -> dict:
    """Each quantitative agent's call as BUY/HOLD/SELL. Demo sentiment does not vote."""
    ml_dir = snapshot["ml_agent"].get("direction")
    votes = {
        "Price": snapshot["price_agent"].get("signal"),
        "Technical": snapshot["technical_agent"].get("signal"),
        "Fundamental": snapshot["fundamental_agent"].get("signal"),
        "Momentum model": {"UP": "BUY", "DOWN": "SELL"}.get(ml_dir, "HOLD"),
    }
    if not snapshot["sentiment_agent"].get("is_demo_data"):
        votes["Sentiment"] = snapshot["sentiment_agent"].get("signal")
    return {k: v for k, v in votes.items() if v in ("BUY", "HOLD", "SELL")}


def apply_conviction_guardrail(memo: "InvestmentMemo", snapshot: dict) -> "InvestmentMemo":
    """Cap conviction by agent agreement (HIGH >= 80%, MEDIUM >= 50%); only ever lowers it."""
    votes = agent_votes(snapshot)
    if not votes:
        return memo
    agree = sum(v == memo.recommendation for v in votes.values())
    share = agree / len(votes)
    allowed = "HIGH" if share >= 0.8 else "MEDIUM" if share >= 0.5 else "LOW"
    order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    if order[memo.conviction] > order[allowed]:
        note = (f"Conviction lowered from {memo.conviction} to {allowed} by rule: only {agree} of "
                f"{len(votes)} agents agree with {memo.recommendation} "
                f"({', '.join(f'{k} {v}' for k, v in votes.items())}).")
        memo = memo.model_copy(update={"conviction": allowed,
                                       "data_quality_notes": [*memo.data_quality_notes, note]})
    return memo


_AGENT_NAMES = {"price": "price agent", "technical": "technical agent", "fundamental": "fundamental agent",
                "sentiment": "sentiment agent", "ml": "momentum model"}
_AGENT_KEY_RE = re.compile(r"\b(price|technical|fundamental|sentiment|ml)_agent\b", re.IGNORECASE)


def humanize_agent_names(memo: "InvestmentMemo") -> "InvestmentMemo":
    """Replace JSON keys the model echoes (e.g. "ml_agent") with readable names."""
    fix = lambda t: _AGENT_KEY_RE.sub(lambda m: _AGENT_NAMES[m.group(1).lower()], t)
    return memo.model_copy(update={
        "summary": fix(memo.summary),
        **{name: [fix(item) for item in getattr(memo, name)] for name in SECTION_LIMITS},
    })


# Backends return {'ok', 'memo', 'model', 'usage'} on success or {'ok': False, 'error'}.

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
            "format": memo_json_schema(),
            "options": {
                "temperature": 0.2,
                "num_predict": 900,   # cap memo length: faster, and the schema needs ~300-600 tokens
                "num_ctx": 4096,
            },
            "keep_alive": "30m",      # keep the model in RAM between memos (skips the reload)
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
        # Created lazily so the dashboard still works when the LLM is unavailable.
        if self._backend is None:
            self._backend = BACKENDS[self.backend_name]()
        return self._backend

    def analyze(self, symbol, price, technical, fundamental, sentiment, ml) -> dict:
        snapshot = build_snapshot(symbol, price, technical, fundamental, sentiment, ml)
        snapshot["precomputed_interpretations"] = derive_facts(snapshot)
        user_msg = (
            f"Agent outputs for {symbol}:\n\n"
            f"```json\n{json.dumps(snapshot, indent=2, default=str)}\n```\n\n"
            "Write the investment memo."
        )
        try:
            result = self.backend.generate(SYSTEM_PROMPT, user_msg)
            # Small models sometimes leave a section empty; ask once more, naming it.
            if result.get("ok") and missing_sections(result["memo"]):
                gaps = missing_sections(result["memo"])
                retry = self.backend.generate(
                    SYSTEM_PROMPT,
                    user_msg + "\n\nImportant: your previous answer left these sections empty or too short: "
                    + ", ".join(gaps) + ". Each must have at least two items grounded in the data.")
                if retry.get("ok") and len(missing_sections(retry["memo"])) < len(gaps):
                    result = retry
        except Exception as e:  # e.g. Claude backend with no credentials configured at all
            result = {"ok": False, "error": f"{self.backend_name} backend failed: {e}"}
        result["snapshot"] = snapshot
        if result.get("ok"):
            # Fact-check the model's own text before the guardrail appends its note.
            result["unsupported_numbers"] = find_unsupported_numbers(result["memo"], snapshot)
            result["memo"] = humanize_agent_names(apply_conviction_guardrail(result["memo"], snapshot))
            result["missing_sections"] = missing_sections(result["memo"])
        return result
