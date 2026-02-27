"""
Data processing utilities for AI CryptoTrader.
Fetches crypto OHLCV data via yfinance and builds feature matrices for ML models.
"""
import pandas as pd
import numpy as np
import yfinance as yf

from src.algorithms.macd import macd
from src.algorithms.rsi import compute_rsi
from src.algorithms.bollinger_bands import compute_bollinger_bands
from src.algorithms.stochastic_oscillator import compute_stochastic


# ------------------------------------------------------------------ #
# Data fetching                                                        #
# ------------------------------------------------------------------ #

def fetch_data(symbol: str = 'BTC-USD', period: str = '6mo', interval: str = '1d') -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance.

    :param symbol: Ticker symbol (e.g. 'BTC-USD', 'ETH-USD').
    :param period: Data period (e.g. '1mo', '6mo', '1y').
    :param interval: Candle interval (e.g. '1d', '1h').
    :return: DataFrame with lowercase OHLCV columns.
    """
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for symbol '{symbol}'. Check the symbol and try again.")

    # Flatten MultiIndex columns if present (yfinance >=0.2.x quirk)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]
    df.dropna(inplace=True)
    return df


# ------------------------------------------------------------------ #
# Feature engineering                                                  #
# ------------------------------------------------------------------ #

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicator features and attach them to the DataFrame.

    :param df: Raw OHLCV DataFrame.
    :return: DataFrame with additional feature columns; rows with NaN dropped.
    """
    df = df.copy()

    # MACD
    macd_df = macd(df)
    df['macd'] = macd_df['MACD']
    df['macd_signal'] = macd_df['Signal Line']
    df['macd_hist'] = macd_df['Histogram']

    # RSI
    df['rsi'] = compute_rsi(df)

    # Bollinger Bands
    bb = compute_bollinger_bands(df)
    df['bb_upper'] = bb['upper_band']
    df['bb_middle'] = bb['middle_band']
    df['bb_lower'] = bb['lower_band']
    df['bb_width'] = (bb['upper_band'] - bb['lower_band']) / bb['middle_band']

    # Stochastic
    stoch = compute_stochastic(df)
    df['stoch_k'] = stoch['%K']
    df['stoch_d'] = stoch['%D']

    # Returns and volatility
    df['return_1d'] = df['close'].pct_change()
    df['return_5d'] = df['close'].pct_change(5)
    df['volatility_10d'] = df['return_1d'].rolling(10).std()

    # Volume ratio
    df['volume_ma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma'].replace(0, np.nan)

    df.dropna(inplace=True)
    return df


FEATURE_COLS = [
    'macd', 'macd_signal', 'macd_hist',
    'rsi',
    'bb_width', 'stoch_k', 'stoch_d',
    'return_1d', 'return_5d', 'volatility_10d',
    'volume_ratio',
]


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Extract the feature matrix used for ML model training/inference.

    :param df: DataFrame after compute_features().
    :return: numpy array of shape (n_samples, n_features).
    """
    return df[FEATURE_COLS].values


def build_labels(df: pd.DataFrame, horizon: int = 1, threshold: float = 0.005) -> np.ndarray:
    """
    Build classification labels based on future returns.

    Label = 1 (BUY) if next `horizon` return > threshold,
           -1 (SELL) if < -threshold, else 0 (HOLD).

    :param df: DataFrame with 'close' column.
    :param horizon: Number of periods ahead to look.
    :param threshold: Return threshold for signal generation.
    :return: numpy array of integer labels.
    """
    future_return = df['close'].shift(-horizon).pct_change(horizon)
    labels = np.where(future_return > threshold, 1,
                      np.where(future_return < -threshold, -1, 0))
    return labels[:-horizon]  # drop the last horizon rows where we have no future


def train_test_split_ts(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.8):
    """
    Time-series aware train/test split (no shuffling).

    :return: X_train, X_test, y_train, y_test
    """
    split = int(len(X) * train_ratio)
    return X[:split], X[split:], y[:split], y[split:]
