"""
Global configuration for TrendSpeak AI.
"""

# ─── Crypto Symbols ───────────────────────────────────────────
CRYPTO_SYMBOLS = [
    'BTC-USD',
    'ETH-USD',
    'BNB-USD',
    'SOL-USD',
    'XRP-USD',
    'ADA-USD',
    'DOGE-USD',
    'AVAX-USD',
]

# ─── Stock Symbols ────────────────────────────────────────────
STOCK_SYMBOLS = [
    'AAPL',
    'TSLA',
    'MSFT',
    'NVDA',
    'GOOGL',
    'AMZN',
]

# All supported symbols (shown in the UI dropdown)
SYMBOLS = CRYPTO_SYMBOLS + STOCK_SYMBOLS

# Default data settings
DEFAULT_SYMBOL = 'BTC-USD'
DEFAULT_PERIOD = '6mo'   # yfinance period string
DEFAULT_INTERVAL = '1d'  # candle interval

# Flask server settings
HOST = '0.0.0.0'
PORT = 5000
DEBUG = True

# Ensemble thresholds
RSI_OVERSOLD = 30.0
RSI_OVERBOUGHT = 70.0
STOCH_OVERSOLD = 20.0
STOCH_OVERBOUGHT = 80.0

# Bollinger Bands settings
BB_WINDOW = 20
BB_STD = 2.0

# MACD settings
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# Cache TTL in seconds (how long to cache API responses)
CACHE_TTL = 300  # 5 minutes
