"""
1D CNN model for AI CryptoTrader.
Uses Keras when available; falls back to a sliding-window SVM when not.
"""
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler


class CNNModel:
    """
    1D Convolutional Neural Network for price-sequence classification.
    Falls back to a sliding-window SVM classifier when Keras is unavailable.
    """

    LABEL_MAP = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}
    SIGNAL_TO_IDX = {'HOLD': 0, 'BUY': 1, 'SELL': 2}

    def __init__(self, lookback: int = 20, n_filters: int = 32, epochs: int = 15, batch_size: int = 32):
        self.lookback = lookback
        self.n_filters = n_filters
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.is_trained = False

        if not KERAS_AVAILABLE:
            self._fallback_model = SVC(kernel='rbf', probability=True, class_weight='balanced')
            self._fallback_scaler = StandardScaler()

    def _build_keras_model(self, n_features: int):
        model = Sequential([
            Conv1D(self.n_filters, kernel_size=3, activation='relu',
                   input_shape=(self.lookback, n_features)),
            MaxPooling1D(pool_size=2),
            Conv1D(self.n_filters * 2, kernel_size=3, activation='relu'),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(3, activation='softmax'),  # BUY / SELL / HOLD
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the CNN.

        :param X_train: Shape (n_samples, lookback, n_features) for Keras,
                        or (n_samples, n_features) for fallback.
        :param y_train: Integer class labels 0 (HOLD), 1 (BUY), 2 (SELL).
        """
        if KERAS_AVAILABLE:
            n_features = X_train.shape[2] if X_train.ndim == 3 else 1
            self.model = self._build_keras_model(n_features)
            self.model.fit(X_train, y_train, epochs=self.epochs,
                           batch_size=self.batch_size, verbose=0)
        else:
            X_flat = X_train.reshape(len(X_train), -1) if X_train.ndim > 2 else X_train
            X_scaled = self._fallback_scaler.fit_transform(X_flat)
            self._fallback_model.fit(X_scaled, y_train)
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self.is_trained:
            raise RuntimeError("CNNModel must be trained before prediction.")
        if KERAS_AVAILABLE and self.model:
            proba = self.model.predict(X_test, verbose=0)
            return np.argmax(proba, axis=1)
        X_flat = X_test.reshape(len(X_test), -1) if X_test.ndim > 2 else X_test
        X_scaled = self._fallback_scaler.transform(X_flat)
        return self._fallback_model.predict(X_scaled)

    def predict_signal(self, X_test: np.ndarray) -> str:
        """Return 'BUY', 'SELL', or 'HOLD' for the last sample."""
        label = int(self.predict(X_test[-1:])[0])
        return self.LABEL_MAP.get(label, 'HOLD')
