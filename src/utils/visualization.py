"""
Visualization helpers for AI CryptoTrader.
Converts DataFrames into JSON-serializable chart data for the web dashboard.
"""
import pandas as pd
import numpy as np
from src.algorithms.bollinger_bands import compute_bollinger_bands
from src.algorithms.macd import macd
from src.algorithms.rsi import compute_rsi


def _safe_float(val):
    """Convert a value to float, returning None on NaN/inf."""
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    except (TypeError, ValueError):
        return None


def get_chart_data(df: pd.DataFrame) -> dict:
    """
    Build a JSON-serializable dictionary of chart data for the dashboard.

    :param df: OHLCV DataFrame (raw, lowercase columns).
    :return: Dict containing price, volume, Bollinger Bands, MACD, and RSI series.
    """
    df = df.copy()

    # Timestamps
    timestamps = [str(ts)[:10] for ts in df.index]

    # Price (close)
    close_prices = [_safe_float(v) for v in df['close']]

    # Volume
    volume = [_safe_float(v) for v in df['volume']]

    # Bollinger Bands
    bb = compute_bollinger_bands(df)
    bb_upper = [_safe_float(v) for v in bb['upper_band']]
    bb_middle = [_safe_float(v) for v in bb['middle_band']]
    bb_lower = [_safe_float(v) for v in bb['lower_band']]

    # MACD
    macd_df = macd(df)
    macd_line = [_safe_float(v) for v in macd_df['MACD']]
    macd_signal_line = [_safe_float(v) for v in macd_df['Signal Line']]
    macd_histogram = [_safe_float(v) for v in macd_df['Histogram']]

    # RSI
    rsi_series = compute_rsi(df)
    rsi_values = [_safe_float(v) for v in rsi_series]

    return {
        'timestamps': timestamps,
        'close': close_prices,
        'volume': volume,
        'bollinger': {
            'upper': bb_upper,
            'middle': bb_middle,
            'lower': bb_lower,
        },
        'macd': {
            'macd': macd_line,
            'signal': macd_signal_line,
            'histogram': macd_histogram,
        },
        'rsi': rsi_values,
    }


def get_performance_stats(df: pd.DataFrame) -> dict:
    """
    Compute simple performance statistics for the summary cards.

    :param df: OHLCV DataFrame.
    :return: Dict with high, low, volume_24h, price_change_7d.
    """
    latest = df.iloc[-1]
    week_ago = df.iloc[-8] if len(df) >= 8 else df.iloc[0]

    return {
        '52w_high': _safe_float(df['close'].rolling(min(252, len(df))).max().iloc[-1]),
        '52w_low': _safe_float(df['close'].rolling(min(252, len(df))).min().iloc[-1]),
        'daily_high': _safe_float(latest.get('high', latest['close'])),
        'daily_low': _safe_float(latest.get('low', latest['close'])),
        'volume': _safe_float(latest['volume']),
        'price_change_7d': _safe_float(
            (float(latest['close']) - float(week_ago['close'])) / float(week_ago['close']) * 100
        ),
    }
