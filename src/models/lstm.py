"""
LSTM (Long Short-Term Memory) model for AI CryptoTrader.
Uses a simple exponential smoothing simulation when Keras/TF is unavailable,
ensuring the bot always runs regardless of GPU/TF installation.
"""
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False


class LSTMModel:
    """
    LSTM price predictor. Falls back to exponential smoothing if TensorFlow
    is not installed, so the application always runs.
    """

    def __init__(self, lookback: int = 30, units: int = 64, epochs: int = 20, batch_size: int = 32):
        self.lookback = lookback
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.is_trained = False
        self._fallback_alpha = 0.1  # for exponential smoothing fallback
        self._last_value = None

    # ------------------------------------------------------------------ #
    # Keras path                                                           #
    # ------------------------------------------------------------------ #

    def _build_keras_model(self, n_features: int):
        model = Sequential([
            LSTM(self.units, return_sequences=True, input_shape=(self.lookback, n_features)),
            Dropout(0.2),
            LSTM(self.units // 2),
            Dropout(0.2),
            Dense(1),
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the LSTM on sequence data.

        :param X_train: Shape (n_samples, lookback, n_features).
        :param y_train: Shape (n_samples,) — target prices.
        """
        if KERAS_AVAILABLE:
            n_features = X_train.shape[2] if X_train.ndim == 3 else 1
            self.model = self._build_keras_model(n_features)
            self.model.fit(X_train, y_train, epochs=self.epochs,
                           batch_size=self.batch_size, verbose=0)
        else:
            # Exponential smoothing fallback: just remember the last observed value
            self._last_value = float(y_train[-1])
            self._fallback_alpha = 0.15
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict next-step values.

        :param X_test: Shape (n_samples, lookback, n_features) for Keras,
                       or (n_samples,) flat for fallback.
        :return: Predicted values array.
        """
        if not self.is_trained:
            raise RuntimeError("LSTMModel must be trained before prediction.")

        if KERAS_AVAILABLE and self.model is not None:
            return self.model.predict(X_test, verbose=0).flatten()

        # Fallback: return exponential smoothed estimate
        if X_test.ndim >= 2:
            last = float(X_test.flatten()[-1])
        else:
            last = float(X_test[-1])
        smoothed = self._fallback_alpha * last + (1 - self._fallback_alpha) * self._last_value
        self._last_value = smoothed
        return np.array([smoothed])

    def predict_direction(self, X_test: np.ndarray, current_price: float) -> str:
        """
        Return 'BUY', 'SELL', or 'HOLD' based on predicted vs current price.

        :param X_test: Input sequence for prediction.
        :param current_price: Current market price.
        :return: Signal string.
        """
        predicted = self.predict(X_test)[-1]
        diff_pct = (predicted - current_price) / (current_price + 1e-10) * 100

        if diff_pct > 1.0:
            return 'BUY'
        elif diff_pct < -1.0:
            return 'SELL'
        return 'HOLD'
