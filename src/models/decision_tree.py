"""
Decision Tree model wrapper for AI CryptoTrader.
Classifier variant: predicts BUY (1), SELL (-1), HOLD (0).
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler


class DecisionTree:
    """Decision Tree classifier for trade signal generation."""

    LABEL_MAP = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}

    def __init__(self, max_depth: int = 6, random_state: int = 42):
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=random_state,
            class_weight='balanced',
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the Decision Tree.

        :param X_train: Feature matrix (n_samples, n_features).
        :param y_train: Labels — 1 (BUY), -1 (SELL), 0 (HOLD).
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict labels for a feature matrix."""
        if not self.is_trained:
            raise RuntimeError("DecisionTree must be trained before prediction.")
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_signal(self, X_test: np.ndarray) -> str:
        """Predict and return signal string for the last sample."""
        label = int(self.predict(X_test[-1:])[0])
        return self.LABEL_MAP.get(label, 'HOLD')
