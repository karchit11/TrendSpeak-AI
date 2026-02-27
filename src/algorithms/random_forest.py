"""
Random Forest model wrapper for AI CryptoTrader.
Used to classify price direction (BUY / SELL / HOLD) based on indicator features.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class RandomForest:
    """
    Random Forest classifier that predicts BUY (1), SELL (-1), or HOLD (0)
    based on a feature matrix derived from technical indicators.
    """

    LABEL_MAP = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}

    def __init__(self, n_estimators: int = 100, max_depth: int = 5, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the model on training data.

        :param X_train: Feature matrix (n_samples, n_features).
        :param y_train: Labels — 1 (BUY), -1 (SELL), 0 (HOLD).
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict labels for given feature matrix.

        :param X_test: Feature matrix (n_samples, n_features).
        :return: Array of predicted labels.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_signal(self, X_test: np.ndarray) -> str:
        """
        Predict and return the signal string for the latest sample.

        :param X_test: Feature matrix — last row is used for prediction.
        :return: 'BUY', 'SELL', or 'HOLD'.
        """
        label = int(self.predict(X_test[-1:][0:1])[0])
        return self.LABEL_MAP.get(label, 'HOLD')

    def feature_importances(self) -> np.ndarray:
        """Return feature importance scores."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained first.")
        return self.model.feature_importances_
