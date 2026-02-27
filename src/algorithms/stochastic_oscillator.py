"""
Stochastic Oscillator (%K and %D) for AI CryptoTrader.
"""
import pandas as pd


def compute_stochastic(dataframe: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """
    Compute the Stochastic Oscillator (%K and %D lines).

    :param dataframe: DataFrame with 'high', 'low', 'close' columns.
    :param k_period: Lookback period for %K (default 14).
    :param d_period: Smoothing period for %D (default 3).
    :return: DataFrame with added '%K' and '%D' columns.
    """
    low_min = dataframe['low'].rolling(window=k_period).min()
    high_max = dataframe['high'].rolling(window=k_period).max()

    denom = (high_max - low_min).replace(0, 1e-10)
    percent_k = 100 * (dataframe['close'] - low_min) / denom
    percent_d = percent_k.rolling(window=d_period).mean()

    dataframe = dataframe.copy()
    dataframe['%K'] = percent_k
    dataframe['%D'] = percent_d
    return dataframe


def get_stochastic_signal(dataframe: pd.DataFrame, overbought: float = 80.0, oversold: float = 20.0) -> str:
    """
    Generate a trading signal from the latest Stochastic values.

    :param dataframe: DataFrame with '%K' and '%D' columns (after compute_stochastic).
    :param overbought: Overbought threshold (default 80).
    :param oversold: Oversold threshold (default 20).
    :return: 'BUY', 'SELL', or 'HOLD'.
    """
    k = dataframe['%K'].iloc[-1]
    d = dataframe['%D'].iloc[-1]

    if k < oversold and d < oversold:
        return 'BUY'
    elif k > overbought and d > overbought:
        return 'SELL'
    return 'HOLD'
