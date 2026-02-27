"""
TrendSpeak AI — Sentiment Analyzer
Fetches financial news via RSS feeds and scores sentiment using VADER NLP.
No API keys required.
"""
import feedparser
import time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# Map crypto/stock symbols to relevant search terms for RSS
SYMBOL_KEYWORDS = {
    # Crypto
    'BTC-USD':  ['bitcoin', 'btc'],
    'ETH-USD':  ['ethereum', 'eth'],
    'BNB-USD':  ['binance', 'bnb'],
    'SOL-USD':  ['solana', 'sol'],
    'ADA-USD':  ['cardano', 'ada'],
    'XRP-USD':  ['ripple', 'xrp'],
    'DOGE-USD': ['dogecoin', 'doge'],
    'AVAX-USD': ['avalanche', 'avax'],
    # Stocks
    'AAPL':     ['apple', 'aapl', 'iphone'],
    'TSLA':     ['tesla', 'tsla', 'elon musk'],
    'MSFT':     ['microsoft', 'msft'],
    'NVDA':     ['nvidia', 'nvda'],
    'GOOGL':    ['google', 'googl', 'alphabet'],
    'AMZN':     ['amazon', 'amzn'],
}

# Free RSS news feeds — no API key needed
RSS_FEEDS = [
    'https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=US&lang=en-US',
    'https://cointelegraph.com/rss',
    'https://coindesk.com/arc/outboundfeeds/rss/',
    'https://decrypt.co/feed',
    'https://feeds.bbci.co.uk/news/business/rss.xml',
]

# Simple TTL cache: symbol -> (result, timestamp)
_sentiment_cache: dict = {}
SENTIMENT_CACHE_TTL = 600  # 10 minutes


def _get_keywords(symbol: str) -> list[str]:
    symbol_upper = symbol.upper()
    if symbol_upper in SYMBOL_KEYWORDS:
        return SYMBOL_KEYWORDS[symbol_upper]
    # Fallback: use the base ticker
    return [symbol_upper.split('-')[0].lower()]


def _fetch_headlines(symbol: str, max_articles: int = 40) -> list[str]:
    """Fetch headlines from free RSS feeds relevant to the symbol."""
    keywords = _get_keywords(symbol)
    headlines = []

    for feed_url in RSS_FEEDS:
        try:
            # For Yahoo Finance, substitute the query
            url = feed_url.format(query=keywords[0]) if '{query}' in feed_url else feed_url
            feed = feedparser.parse(url)
            for entry in feed.entries:
                title = getattr(entry, 'title', '') or ''
                summary = getattr(entry, 'summary', '') or ''
                text = (title + ' ' + summary).lower()

                # Only include if relevant to the symbol
                if any(kw in text for kw in keywords):
                    headlines.append(title)

            if len(headlines) >= max_articles:
                break
        except Exception:
            continue

    return headlines[:max_articles]


def _score_headlines(headlines: list[str]) -> dict:
    """Run VADER sentiment analysis on the headlines."""
    if not headlines:
        return {'compound': 0.0, 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0, 'count': 0}

    scores = [_analyzer.polarity_scores(h) for h in headlines]

    avg_compound  = sum(s['compound'] for s in scores) / len(scores)
    avg_positive  = sum(s['pos']      for s in scores) / len(scores)
    avg_negative  = sum(s['neg']      for s in scores) / len(scores)
    avg_neutral   = sum(s['neu']      for s in scores) / len(scores)

    return {
        'compound':  round(avg_compound,  3),
        'positive':  round(avg_positive,  3),
        'negative':  round(avg_negative,  3),
        'neutral':   round(avg_neutral,   3),
        'count':     len(headlines),
        'label':     _label(avg_compound),
        'headlines': headlines[:5],   # Return sample of top headlines for UI
    }


def _label(compound: float) -> str:
    if compound >= 0.05:
        return 'Bullish'
    if compound <= -0.05:
        return 'Bearish'
    return 'Neutral'


def get_sentiment(symbol: str) -> dict:
    """
    Get aggregated market sentiment for a symbol.
    Results are cached for SENTIMENT_CACHE_TTL seconds.
    """
    now = time.time()
    if symbol in _sentiment_cache:
        result, ts = _sentiment_cache[symbol]
        if now - ts < SENTIMENT_CACHE_TTL:
            return result

    headlines = _fetch_headlines(symbol)
    result = _score_headlines(headlines)
    _sentiment_cache[symbol] = (result, now)
    return result
