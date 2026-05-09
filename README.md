# TrendSpeak AI 🤖📈
### Ensemble Trading Bot for Cryptocurrencies

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Binance](https://img.shields.io/badge/Exchange-Binance-yellow?style=flat-square&logo=binance)](https://binance.com)
[![Azure](https://img.shields.io/badge/Cloud-Azure%20ML-0078D4?style=flat-square&logo=microsoft-azure)](https://azure.microsoft.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> A state-of-the-art cryptocurrency trading bot that fuses technical indicators, classical machine learning, and deep learning into a single adaptive ensemble — designed for robustness in volatile markets.

---

## Table of Contents

- [Overview](#overview)
- [Architecture Pipeline](#architecture-pipeline)
- [Algorithms](#algorithms)
- [Tech Stack](#tech-stack)
- [Azure Integration](#azure-integration)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Risks & Disclaimer](#risks--disclaimer)
- [Contributors](#contributors)

---

## Overview

TrendSpeak AI tackles one of the hardest problems in quantitative finance: reliably predicting short-term price movements in cryptocurrency markets. Instead of betting on a single algorithm, it combines **seven complementary methods** — each seeing a different facet of the market — and aggregates their signals through a weighted voting layer that adapts over time.

Key properties:

- **Ensemble by design** — no single model failure sinks the strategy
- **Adaptive weights** — underperforming models are down-weighted automatically
- **Cloud-ready** — training and hyper-parameter tuning delegated to Azure ML
- **Exchange-native** — direct integration with Binance REST & WebSocket APIs

---

## Architecture Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                      DATA INGESTION                         │
│     Binance WebSocket · REST API · Historical OHLCV         │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  FEATURE ENGINEERING                        │
│   OHLCV normalization · Rolling windows · Lag features      │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│               ENSEMBLE MODEL LAYER                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  Technical   │  │   Machine    │  │  Deep Learning   │  │
│  │  Indicators  │  │  Learning    │  │  (Neural Nets /  │  │
│  │ MACD · RSI   │  │ Random Forest│  │   LSTM)          │  │
│  │ BB · Stoch.  │  │ Grad. Boost  │  │                  │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────┬───────────────────────────┬───────────┘
                      │                           │ async sync
                      ▼                           ▼
               ┌─────────────┐           ┌──────────────────┐
               │   SIGNAL    │           │    Azure ML      │
               │ AGGREGATION │           │  Cloud training  │
               │ (weighted   │           │  Hyper-param     │
               │  voting)    │           │  tuning          │
               └──────┬──────┘           └──────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  RISK MANAGEMENT                            │
│    Position sizing · Stop-loss · Take-profit · Drawdown     │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  ORDER EXECUTION                            │
│          Binance API · Market / Limit orders                │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│             MONITORING & FEEDBACK LOOP                      │
│       P&L tracking · Metrics · Model weight updates         │
└──────────────────────(back to ensemble)─────────────────────┘
```

### Pipeline stages

| Stage | Responsibility |
|---|---|
| Data ingestion | Streams live tick data via Binance WebSocket; fetches historical OHLCV via REST for backtesting |
| Feature engineering | Normalises price/volume data, computes rolling statistics, generates lag features and volume profiles |
| Ensemble model layer | Runs all seven models in parallel; each outputs a directional signal with a confidence score |
| Signal aggregation | Combines model outputs using adaptive weighted voting; weights are updated after each closed trade |
| Risk management | Applies position sizing rules, enforces stop-loss and take-profit levels, guards against max drawdown |
| Order execution | Places market or limit orders on Binance; handles partial fills and retries |
| Monitoring & feedback | Logs all trades and metrics; feeds performance data back to retrain and reweight models |

---

## Algorithms

### Technical Indicators

| Indicator | Role |
|---|---|
| **MACD** (Moving Average Convergence Divergence) | Captures momentum shifts via the difference between fast and slow EMAs |
| **RSI** (Relative Strength Index) | Identifies overbought / oversold conditions on a 0–100 scale |
| **Bollinger Bands** | Detects price volatility and mean-reversion opportunities |
| **Stochastic Oscillator** | Compares closing price to the price range over a look-back window |

### Machine Learning

| Model | Role |
|---|---|
| **Random Forest** | Robust tree ensemble; handles noisy features without heavy tuning |
| **Gradient Boosting** | Sequential correction of weak learners; high predictive accuracy on structured data |

### Deep Learning

| Model | Role |
|---|---|
| **Neural Network / LSTM** | Learns non-linear temporal patterns across long sequences of market data |

All models are trained independently on the same feature set and their signals are merged by the aggregation layer.

---

## Tech Stack

```
Language     Python 3.10+
Exchange     Binance (REST + WebSocket)
ML libs      scikit-learn · XGBoost / LightGBM · PyTorch / TensorFlow
Data         pandas · numpy · ta-lib
Cloud        Azure Machine Learning
Infra        Docker · GitHub Actions (CI)
Config       YAML / .env
```

---

## Azure Integration

Azure ML is used for two tasks that are computationally expensive to run locally:

**Model training at scale** — large historical datasets are uploaded to Azure Blob Storage and training jobs are submitted to Azure ML compute clusters, enabling GPU-accelerated training for the neural network component.

**Hyper-parameter tuning** — Azure ML's HyperDrive runs automated sweeps (e.g. learning rate, tree depth, look-back window size) and selects the best-performing configuration per model.

Trained model artefacts are synced back to the local environment automatically after each tuning run, keeping the ensemble weights up to date.

---

## Getting Started

### Prerequisites

- Python 3.10+
- A [Binance](https://binance.com) account with API access enabled
- (Optional) An Azure ML workspace for cloud training

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-org/trendspeak-ai.git
cd trendspeak-ai

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration

Copy the example config and fill in your credentials:

```bash
cp config/config.example.yaml config/config.yaml
cp .env.example .env
```

Edit `.env`:

```env
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_api_secret_here

# Optional — Azure ML
AZURE_SUBSCRIPTION_ID=...
AZURE_WORKSPACE_NAME=...
AZURE_RESOURCE_GROUP=...
```

### Running the bot

```bash
# Backtest on historical data
python main.py --mode backtest --symbol BTCUSDT --start 2024-01-01

# Paper trade (live data, no real orders)
python main.py --mode paper --symbol BTCUSDT

# Live trading
python main.py --mode live --symbol BTCUSDT
```

---

## Project Structure

```
trendspeak-ai/
├── config/
│   ├── config.example.yaml     # Template config
│   └── config.yaml             # Your local config (git-ignored)
├── data/
│   ├── ingestion.py            # Binance WebSocket + REST client
│   └── features.py             # Feature engineering pipeline
├── models/
│   ├── indicators.py           # MACD, RSI, Bollinger, Stochastic
│   ├── ml_models.py            # Random Forest, Gradient Boosting
│   ├── deep_learning.py        # Neural network / LSTM
│   └── ensemble.py             # Signal aggregation & weight management
├── risk/
│   └── risk_manager.py         # Position sizing, stop-loss, drawdown
├── execution/
│   └── order_executor.py       # Binance order placement
├── azure/
│   └── train.py                # Azure ML training job submission
├── monitoring/
│   └── logger.py               # Trade logging & metrics
├── main.py                     # CLI entry point
├── requirements.txt
└── README.md
```

---

## Configuration

Key parameters in `config.yaml`:

```yaml
trading:
  symbol: BTCUSDT
  base_order_size: 0.01          # BTC per trade
  max_open_positions: 3

risk:
  stop_loss_pct: 2.0             # % below entry
  take_profit_pct: 4.0           # % above entry
  max_drawdown_pct: 10.0         # halt if portfolio drops this much

ensemble:
  rebalance_every_n_trades: 20   # how often to update model weights
  min_confidence_threshold: 0.55 # minimum signal confidence to act

models:
  lookback_window: 60            # candles of history fed to models
  candle_interval: "1h"
```

---

## Risks & Disclaimer

> **This software is for educational and research purposes. It does not constitute financial advice.**

Cryptocurrency markets are among the most volatile and unpredictable in the world. Before using TrendSpeak AI with real capital:

- Run extensive backtests across multiple market regimes (bull, bear, sideways)
- Paper trade for at least 30 days to validate live performance
- Set hard drawdown limits in `config.yaml` and respect them
- Never trade more than you can afford to lose entirely
- Ensure compliance with the laws and regulations in your jurisdiction

The authors accept no liability for financial losses incurred through the use of this software.

---

## Contributors

| Name | GitHub |
|---|---|
| Archit Kumar | — |
| Thanush T S | — |
| Parasmani Kushwaha | [@parasmani-dev](https://github.com/parasmani-dev) |

Contributions, issues, and feature requests are welcome. Please open an issue before submitting a pull request.
