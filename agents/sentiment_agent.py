"""News sentiment with FinBERT. Sources: NewsAPI (if keyed), then Yahoo Finance, then labelled demo headlines."""

import random
from datetime import datetime, timedelta

import requests

FINBERT_MODEL = "ProsusAI/finbert"

DEMO_HEADLINES = {
    'positive': [
        "beats earnings expectations by wide margin",
        "analysts raise price target amid strong outlook",
        "reports record quarterly revenue growth",
        "expands into new markets with strategic acquisition",
        "receives buy rating upgrade from major bank",
    ],
    'negative': [
        "misses revenue estimates for second quarter",
        "faces regulatory scrutiny over data practices",
        "CEO steps down amid internal investigation",
        "supply chain disruptions impact quarterly results",
        "analysts lower price target on weak guidance",
    ],
    'neutral': [
        "announces scheduled board meeting next week",
        "files quarterly report with SEC",
        "participates in annual industry conference",
        "updates investor relations website",
        "completes previously announced share buyback program",
    ]
}

_finbert = None  # ~440 MB, loaded once per process
_finbert_error = None


def _load_finbert():
    global _finbert, _finbert_error
    if _finbert is None and _finbert_error is None:
        try:
            import torch
            # Stops Streamlit's file watcher from tripping over torch.classes' dynamic __path__.
            torch.classes.__path__ = []
            from transformers import pipeline
            _finbert = pipeline("text-classification", model=FINBERT_MODEL, top_k=None)
        except Exception as e:
            _finbert_error = str(e)
    return _finbert


class SentimentAgent:
    def __init__(self, news_api_key=None):
        self.name = "Sentiment Analysis Agent"
        self.api_key = news_api_key

    def _score(self, texts):
        """Return (scores in [-1, 1], model_name). Score = P(positive) - P(negative)."""
        model = _load_finbert()
        if model is not None:
            outputs = model(texts, truncation=True, max_length=256, batch_size=8)
            scores = []
            for probs in outputs:
                p = {d['label'].lower(): d['score'] for d in probs}
                scores.append(p.get('positive', 0.0) - p.get('negative', 0.0))
            return scores, "FinBERT"

        from textblob import TextBlob
        return [TextBlob(t).sentiment.polarity for t in texts], "TextBlob (FinBERT unavailable)"

    def analyze(self, symbol):
        articles, news_source = self._fetch_newsapi(symbol), "NewsAPI"
        if not articles:
            articles, news_source = self._fetch_yahoo(symbol), "Yahoo Finance"
        is_demo = False
        if not articles:
            articles, news_source, is_demo = self._demo_news(symbol), "Demo (synthetic)", True

        texts = [f"{a.get('title') or ''}. {a.get('description') or ''}".strip(" .") for a in articles]
        sentiments, model_name = self._score(texts)

        processed = [{
            'title':     a.get('title') or '',
            'source':    a.get('source', 'Unknown'),
            'date':      a.get('publishedAt', datetime.now().strftime('%Y-%m-%d')),
            'url':       a.get('url', '#'),
            'sentiment': s,
        } for a, s in zip(articles, sentiments)]

        avg = sum(sentiments) / len(sentiments) if sentiments else 0

        if avg > 0.15:    label, signal = "Positive", "BUY"
        elif avg < -0.15: label, signal = "Negative", "SELL"
        else:             label, signal = "Neutral",  "HOLD"

        if is_demo:
            # Synthetic headlines carry no information, so they never vote.
            signal = "HOLD"

        processed.sort(key=lambda x: abs(x['sentiment']), reverse=True)

        return {
            'symbol':       symbol,
            'score':        avg,
            'label':        label,
            'signal':       signal,
            'num_articles': len(articles),
            'headlines':    processed,
            'model':        model_name,
            'news_source':  news_source,
            'is_demo':      is_demo,
            'distribution': {
                'positive': sum(1 for s in sentiments if s > 0.1),
                'neutral':  sum(1 for s in sentiments if -0.1 <= s <= 0.1),
                'negative': sum(1 for s in sentiments if s < -0.1),
            }
        }

    def _fetch_newsapi(self, symbol):
        if not self.api_key or self.api_key == "YOUR_NEWS_API_KEY":
            return []
        try:
            from_ = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
            r = requests.get("https://newsapi.org/v2/everything", params={
                'q': f"{symbol} stock", 'from': from_, 'language': 'en',
                'sortBy': 'relevancy', 'pageSize': 20, 'apiKey': self.api_key
            }, timeout=5)
            if r.status_code == 200:
                return [{
                    'title':       a.get('title'),
                    'description': a.get('description'),
                    'source':      (a.get('source') or {}).get('name', 'NewsAPI'),
                    'publishedAt': (a.get('publishedAt') or '')[:10],
                    'url':         a.get('url', '#'),
                } for a in r.json().get('articles', [])]
        except Exception:
            pass
        return []

    def _fetch_yahoo(self, symbol):
        try:
            import yfinance as yf
            items = yf.Ticker(symbol).get_news(count=20)
        except Exception:
            return []

        articles = []
        for it in items or []:
            c = it.get('content') or it  # newer yfinance nests articles under 'content'
            title = c.get('title')
            if not title:
                continue
            provider = c.get('provider') or {}
            url = (c.get('canonicalUrl') or {}).get('url') or c.get('link', '#')
            date = (c.get('pubDate') or '')[:10]
            if not date and c.get('providerPublishTime'):
                date = datetime.fromtimestamp(c['providerPublishTime']).strftime('%Y-%m-%d')
            articles.append({
                'title':       title,
                'description': c.get('summary') or '',
                'source':      provider.get('displayName') or c.get('publisher', 'Yahoo Finance'),
                'publishedAt': date or datetime.now().strftime('%Y-%m-%d'),
                'url':         url,
            })
        return articles

    def _demo_news(self, symbol):
        articles = []
        for headlines in DEMO_HEADLINES.values():
            for h in random.sample(headlines, 2):
                articles.append({
                    'title':       f"{symbol} {h}",
                    'description': '',
                    'source':      'Demo',
                    'publishedAt': (datetime.now() - timedelta(days=random.randint(0, 6))).strftime('%Y-%m-%d'),
                    'url':         '#',
                })
        return articles
