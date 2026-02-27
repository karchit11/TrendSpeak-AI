"""
Relative Strength Index (RSI) indicator for AI CryptoTrader.
Uses Wilder's smoothing method (standard for RSI calculation).
"""
import pandas as pd
import numpy as np


def compute_rsi(dataframe: pd.DataFrame, period: int = 14, column: str = 'close') -> pd.Series:
    """
    Compute the RSI for a given dataframe using Wilder's smoothing.

    :param dataframe: Pandas DataFrame containing price data.
    :param period: Lookback period (default 14).
    :param column: Column name to compute RSI on (default 'close').
    :return: Pandas Series with RSI values (0–100).
    """
    delta = dataframe[column].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothed moving average
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.finfo(float).eps)
    rsi = 100 - (100 / (1 + rs))

    return rsi


def get_rsi_signal(rsi_value: float, overbought: float = 70.0, oversold: float = 30.0) -> str:
    """
    Convert an RSI value into a BUY / SELL / HOLD signal.

    :param rsi_value: Latest RSI value.
    :param overbought: Threshold above which the asset is overbought (default 70).
    :param oversold: Threshold below which the asset is oversold (default 30).
    :return: 'BUY', 'SELL', or 'HOLD'.
    """
    if rsi_value < oversold:
        return 'BUY'
    elif rsi_value > overbought:
        return 'SELL'
    return 'HOLD'
