"""
Ensemble Trading Bot for AI CryptoTrader.
Aggregates signals from technical indicators and ML models into a single
BUY / SELL / HOLD decision with a confidence score.
"""
import numpy as np
import pandas as pd
from collections import Counter

from src.algorithms.macd import get_macd_signal, macd
from src.algorithms.rsi import compute_rsi, get_rsi_signal
from src.algorithms.bollinger_bands import get_bollinger_signal
from src.algorithms.stochastic_oscillator import compute_stochastic, get_stochastic_signal
from src.algorithms.gradient_boosting import GradientBoosting
from src.algorithms.random_forest import RandomForest
from src.utils.data_processing import (
    compute_features, build_feature_matrix, build_labels, train_test_split_ts
)


class EnsembleTrader:
    """
    Ensemble trader that combines technical indicator signals and ML model
    predictions into a single, confidence-weighted trading decision.
    """

    SIGNAL_SCORE = {'BUY': 1, 'HOLD': 0, 'SELL': -1}
    SCORE_SIGNAL = {v: k for k, v in SIGNAL_SCORE.items()}

    def __init__(self):
        self.rf = RandomForest(n_estimators=150, max_depth=6)
        self.gb = GradientBoosting(n_estimators=100, learning_rate=0.05, max_depth=4)
        self._is_ml_trained = False

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def train(self, df: pd.DataFrame) -> None:
        """
        Train the ML models (Random Forest + Gradient Boosting) on historical data.

        :param df: OHLCV DataFrame — will have features computed internally.
        """
        featured = compute_features(df)
        X = build_feature_matrix(featured)
        y = build_labels(featured)

        # Align lengths
        min_len = min(len(X), len(y))
        X, y = X[:min_len], y[:min_len]

        if len(X) < 40:
            return  # Not enough data to train

        X_train, X_test, y_train, y_test = train_test_split_ts(X, y)

        # Train Random Forest classifier
        self.rf.train(X_train, y_train)

        # Gradient Boosting expects regression targets (-1, 0, 1 as floats)
        self.gb.train(X_train, y_train.astype(float))

        self._is_ml_trained = True

    # ------------------------------------------------------------------ #
    # Signal generation                                                    #
    # ------------------------------------------------------------------ #

    def _indicator_signals(self, df: pd.DataFrame) -> dict:
        """Compute signals from all technical indicators."""
        signals = {}

        # MACD
        try:
            macd_df = macd(df)
            signals['MACD'] = get_macd_signal(macd_df)
        except Exception:
            signals['MACD'] = 'HOLD'

        # RSI
        try:
            rsi_series = compute_rsi(df)
            signals['RSI'] = get_rsi_signal(float(rsi_series.iloc[-1]))
        except Exception:
            signals['RSI'] = 'HOLD'

        # Bollinger Bands
        try:
            signals['Bollinger Bands'] = get_bollinger_signal(df)
        except Exception:
            signals['Bollinger Bands'] = 'HOLD'

        # Stochastic
        try:
            stoch_df = compute_stochastic(df)
            signals['Stochastic'] = get_stochastic_signal(stoch_df)
        except Exception:
            signals['Stochastic'] = 'HOLD'

        return signals

    def _ml_signals(self, df: pd.DataFrame) -> dict:
        """Compute signals from trained ML models."""
        signals = {}
        if not self._is_ml_trained:
            return signals

        try:
            featured = compute_features(df)
            X = build_feature_matrix(featured)
            if len(X) < 1:
                return signals

            # Random Forest
            rf_label = int(self.rf.predict(X[-1:])[0])
            label_map = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}
            signals['Random Forest'] = label_map.get(rf_label, 'HOLD')

            # Gradient Boosting
            gb_pred = float(self.gb.predict(X[-1:])[0])
            if gb_pred > 0.3:
                signals['Gradient Boosting'] = 'BUY'
            elif gb_pred < -0.3:
                signals['Gradient Boosting'] = 'SELL'
            else:
                signals['Gradient Boosting'] = 'HOLD'
        except Exception:
            pass

        return signals

    def get_signal(self, df: pd.DataFrame) -> dict:
        """
        Generate the ensemble signal.

        :param df: OHLCV DataFrame (raw, features computed internally).
        :return: Dict with keys: 'signal', 'confidence', 'breakdown', 'rsi_value',
                 'macd_value', 'price', 'price_change_pct'.
        """
        indicator_signals = self._indicator_signals(df)
        ml_signals = self._ml_signals(df)
        all_signals = {**indicator_signals, **ml_signals}

        # Weighted voting (each signal casts -1, 0, or +1)
        weights = {
            'MACD': 1.5,
            'RSI': 1.5,
            'Bollinger Bands': 1.0,
            'Stochastic': 1.0,
            'Random Forest': 2.0,
            'Gradient Boosting': 2.0,
        }
        total_weight = 0.0
        weighted_score = 0.0
        for name, sig in all_signals.items():
            w = weights.get(name, 1.0)
            weighted_score += self.SIGNAL_SCORE[sig] * w
            total_weight += w

        normalised = weighted_score / total_weight if total_weight else 0.0

        # Map to signal
        if normalised > 0.15:
            signal = 'BUY'
        elif normalised < -0.15:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        confidence = min(abs(normalised) * 100 + 50, 99.0)

        # Extra metrics
        rsi_val = None
        try:
            rsi_val = round(float(compute_rsi(df).iloc[-1]), 1)
        except Exception:
            pass

        macd_val = None
        try:
            macd_val = round(float(macd(df)['MACD'].iloc[-1]), 4)
        except Exception:
            pass

        price = float(df['close'].iloc[-1])
        price_change_pct = float(df['close'].pct_change().iloc[-1] * 100)

        return {
            'signal': signal,
            'confidence': round(confidence, 1),
            'breakdown': all_signals,
            'rsi_value': rsi_val,
            'macd_value': macd_val,
            'price': price,
            'price_change_pct': round(price_change_pct, 2),
        }
