# TrendSpeak AI Specification

## Mission
TrendSpeak AI is an ensemble-based cryptocurrency trading bot and market analysis dashboard. It provides beginner-friendly, AI-powered explanations of technical indicators.

## Architecture
- **Backend:** Flask (REST API + Server-Side Templates)
- **Data Source:** yfinance (Crypto + Stocks)
- **ML Models:** MACD, RSI, Bollinger Bands, Random Forest, Gradient Boosting, Stochastic
- **AI Integration:** Google Gemini API (for natural language explanation)
- **Sentiment Analysis:** RSS Feeds + VADER Sentiment

## Data Flow
1. User requests signal for a symbol.
2. Backend fetches OHLCV data from yfinance.
3. Feature engineering computes indicators.
4. EnsembleTrader runs models to generate a BUY/SELL/HOLD signal and confidence.
5. RSS feeds are parsed and scored with VADER for sentiment.
6. Market context is injected into Gemini to produce plain-language explanations.

## Requirements
- Maintain code quality with PyTest.
- API keys stored in `.env`.
