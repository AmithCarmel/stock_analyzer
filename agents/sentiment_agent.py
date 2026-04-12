import requests
from datetime import datetime, timedelta
from textblob import TextBlob
import random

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

class SentimentAgent:
    def __init__(self, news_api_key=None):
        self.name = "Sentiment Analysis Agent"
        self.api_key = news_api_key

    def analyze(self, symbol):
        articles = self._fetch_news(symbol)
        if not articles:
            articles = self._demo_news(symbol)

        sentiments = []
        processed  = []

        for art in articles:
            title = art.get('title', '') or ''
            desc  = art.get('description', '') or ''
            blob  = TextBlob(f"{title} {desc}")
            score = blob.sentiment.polarity
            sentiments.append(score)
            processed.append({
                'title':     title,
                'source':    art.get('source', 'Demo'),
                'date':      art.get('publishedAt', datetime.now().strftime('%Y-%m-%d')),
                'url':       art.get('url', '#'),
                'sentiment': score
            })

        avg = sum(sentiments) / len(sentiments) if sentiments else 0

        if avg > 0.15:    label, signal = "Positive", "BUY"
        elif avg < -0.15: label, signal = "Negative", "SELL"
        else:             label, signal = "Neutral",  "HOLD"

        processed.sort(key=lambda x: abs(x['sentiment']), reverse=True)

        pos_count  = sum(1 for s in sentiments if s > 0.1)
        neu_count  = sum(1 for s in sentiments if -0.1 <= s <= 0.1)
        neg_count  = sum(1 for s in sentiments if s < -0.1)

        return {
            'symbol':       symbol,
            'score':        avg,
            'label':        label,
            'signal':       signal,
            'num_articles': len(articles),
            'headlines':    processed,
            'distribution': {
                'positive': pos_count,
                'neutral':  neu_count,
                'negative': neg_count,
            }
        }

    def _fetch_news(self, symbol):
        if not self.api_key or self.api_key == "YOUR_NEWS_API_KEY":
            return []
        try:
            from_ = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
            r = requests.get("https://newsapi.org/v2/everything", params={
                'q': f"{symbol} stock", 'from': from_, 'language': 'en',
                'sortBy': 'relevancy', 'pageSize': 20, 'apiKey': self.api_key
            }, timeout=5)
            if r.status_code == 200:
                return r.json().get('articles', [])
        except Exception:
            pass
        return []

    def _demo_news(self, symbol):
        articles = []
        for category, headlines in DEMO_HEADLINES.items():
            for h in random.sample(headlines, 2):
                articles.append({
                    'title':       f"{symbol} {h}",
                    'description': f"Financial analysts discuss {symbol} performance and market outlook.",
                    'source':      random.choice(['Reuters', 'Bloomberg', 'CNBC', 'WSJ']),
                    'publishedAt': (datetime.now() - timedelta(days=random.randint(0, 6))).strftime('%Y-%m-%d'),
                    'url':         f"https://example.com/{symbol.lower()}-news"
                })
        return articles