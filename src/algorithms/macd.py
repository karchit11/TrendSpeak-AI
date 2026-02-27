"""
MACD (Moving Average Convergence Divergence) indicator for AI CryptoTrader.
"""
import pandas as pd
import numpy as np


def macd(df: pd.DataFrame, n_fast: int = 12, n_slow: int = 26, n_signal: int = 9) -> pd.DataFrame:
    """
    Compute the MACD line, signal line, and histogram.

    :param df: DataFrame with a 'close' column.
    :param n_fast: Fast EMA period (default 12).
    :param n_slow: Slow EMA period (default 26).
    :param n_signal: Signal line EMA period (default 9).
    :return: DataFrame with 'MACD', 'Signal Line', 'Histogram' columns.
    """
    ema_fast = df['close'].ewm(span=n_fast, min_periods=n_fast).mean()
    ema_slow = df['close'].ewm(span=n_slow, min_periods=n_slow).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=n_signal, min_periods=n_signal).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {'MACD': macd_line, 'Signal Line': signal_line, 'Histogram': histogram},
        index=df.index
    )


def get_macd_signal(macd_df: pd.DataFrame) -> str:
    """
    Generate a trading signal from the latest MACD values.

    :param macd_df: DataFrame returned by macd().
    :return: 'BUY', 'SELL', or 'HOLD'.
    """
    latest = macd_df.dropna().iloc[-1]
    prev = macd_df.dropna().iloc[-2] if len(macd_df.dropna()) > 1 else latest

    # Bullish crossover
    if prev['MACD'] < prev['Signal Line'] and latest['MACD'] > latest['Signal Line']:
        return 'BUY'
    # Bearish crossover
    if prev['MACD'] > prev['Signal Line'] and latest['MACD'] < latest['Signal Line']:
        return 'SELL'
    return 'HOLD'
