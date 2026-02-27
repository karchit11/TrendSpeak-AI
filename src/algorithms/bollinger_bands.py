"""
Bollinger Bands indicator for AI CryptoTrader.
Pure pandas/numpy implementation — no TA-Lib dependency required.
"""
import pandas as pd
import numpy as np


def compute_bollinger_bands(dataframe: pd.DataFrame, n: int = 20, dev: float = 2.0) -> pd.DataFrame:
    """
    Compute upper, middle, and lower Bollinger Bands.

    :param dataframe: DataFrame with a 'close' column.
    :param n: Rolling window period (default 20).
    :param dev: Number of standard deviations (default 2).
    :return: DataFrame copy with 'upper_band', 'middle_band', 'lower_band' columns added.
    """
    df = dataframe.copy()
    rolling_mean = df['close'].rolling(window=n).mean()
    rolling_std = df['close'].rolling(window=n).std()

    df['middle_band'] = rolling_mean
    df['upper_band'] = rolling_mean + dev * rolling_std
    df['lower_band'] = rolling_mean - dev * rolling_std

    return df


def compute_bollinger_band_indicator(dataframe: pd.DataFrame, n: int = 20, dev: float = 2.0) -> pd.Series:
    """
    Compute the percentage B (%B) indicator — where price sits relative to the bands.
    Value of 1 = at upper band, 0 = at lower band, 0.5 = at middle band.

    :param dataframe: DataFrame with 'close' column.
    :param n: Rolling window period.
    :param dev: Standard deviation multiplier.
    :return: Series of %B values.
    """
    rolling_mean = dataframe['close'].rolling(window=n).mean()
    rolling_std = dataframe['close'].rolling(window=n).std()

    upper_band = rolling_mean + dev * rolling_std
    lower_band = rolling_mean - dev * rolling_std

    pct_b = (dataframe['close'] - lower_band) / (upper_band - lower_band).replace(0, np.nan)
    return pct_b


def get_bollinger_signal(dataframe: pd.DataFrame, n: int = 20, dev: float = 2.0) -> str:
    """
    Generate a BUY/SELL/HOLD signal from Bollinger Bands.

    :param dataframe: DataFrame with 'close' column.
    :param n: Rolling window period.
    :param dev: Standard deviation multiplier.
    :return: 'BUY', 'SELL', or 'HOLD'.
    """
    df = compute_bollinger_bands(dataframe, n=n, dev=dev)
    latest = df.dropna().iloc[-1]

    if latest['close'] < latest['lower_band']:
        return 'BUY'
    elif latest['close'] > latest['upper_band']:
        return 'SELL'
    return 'HOLD'
