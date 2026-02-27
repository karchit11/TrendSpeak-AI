"""
Logistic Regression model wrapper for AI CryptoTrader.
Provides probability-calibrated BUY/SELL/HOLD signals.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class LogisticRegressionModel:
    """
    Logistic Regression classifier for trade signal generation.
    Provides probability scores that feed into the ensemble confidence metric.
    """

    LABEL_MAP = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}

    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            class_weight='balanced',
            multi_class='auto',
            solver='lbfgs',
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.classes_ = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the Logistic Regression model.

        :param X_train: Feature matrix (n_samples, n_features).
        :param y_train: Labels — 1 (BUY), -1 (SELL), 0 (HOLD).
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.classes_ = self.model.classes_
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict labels."""
        if not self.is_trained:
            raise RuntimeError("LogisticRegressionModel must be trained before prediction.")
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Return class probabilities."""
        if not self.is_trained:
            raise RuntimeError("LogisticRegressionModel must be trained before prediction.")
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict_proba(X_scaled)

    def predict_signal(self, X_test: np.ndarray) -> tuple:
        """
        Return (signal_string, confidence_pct) for the last sample.

        :return: Tuple of ('BUY'/'SELL'/'HOLD', confidence_percentage).
        """
        proba = self.predict_proba(X_test[-1:])[0]
        label = int(self.predict(X_test[-1:])[0])
        confidence = float(proba.max()) * 100
        return self.LABEL_MAP.get(label, 'HOLD'), round(confidence, 1)
