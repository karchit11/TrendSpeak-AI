"""
Support Vector Machine (SVM) model wrapper for AI CryptoTrader.
Uses SVR for regression (price direction) and SVC for classification (signal).
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


class SupportVectorMachine:
    """
    SVM classifier for BUY (1), SELL (-1), HOLD (0) signal generation.
    Uses RBF kernel with probability estimation for confidence scores.
    """

    LABEL_MAP = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}

    def __init__(self, C: float = 1.0, kernel: str = 'rbf', gamma: str = 'scale', random_state: int = 42):
        self.model = SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            probability=True,
            class_weight='balanced',
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the SVM.

        :param X_train: Feature matrix (n_samples, n_features).
        :param y_train: Labels — 1 (BUY), -1 (SELL), 0 (HOLD).
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict labels for feature matrix."""
        if not self.is_trained:
            raise RuntimeError("SupportVectorMachine must be trained before prediction.")
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_signal(self, X_test: np.ndarray) -> tuple:
        """
        Predict signal and confidence for the last sample.

        :return: ('BUY'/'SELL'/'HOLD', confidence_percentage).
        """
        X_scaled = self.scaler.transform(X_test[-1:])
        label = int(self.model.predict(X_scaled)[0])
        proba = self.model.predict_proba(X_scaled)[0]
        confidence = float(proba.max()) * 100
        return self.LABEL_MAP.get(label, 'HOLD'), round(confidence, 1)
