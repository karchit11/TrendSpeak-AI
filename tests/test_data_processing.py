import pandas as pd
import numpy as np
from src.utils.data_processing import compute_features, build_feature_matrix, build_labels

def test_compute_features():
    # Mock OHLCV data
    dates = pd.date_range("2023-01-01", periods=50)
    data = {
        "open": np.random.uniform(20000, 30000, 50),
        "high": np.random.uniform(20000, 30000, 50),
        "low": np.random.uniform(20000, 30000, 50),
        "close": np.random.uniform(20000, 30000, 50),
        "volume": np.random.uniform(100, 1000, 50)
    }
    df = pd.DataFrame(data, index=dates)
    
    features_df = compute_features(df)
    
    assert not features_df.empty
    assert "macd" in features_df.columns
    assert "rsi" in features_df.columns
    assert "bb_upper" in features_df.columns

def test_build_feature_matrix():
    dates = pd.date_range("2023-01-01", periods=50)
    data = {
        "open": np.random.uniform(20000, 30000, 50),
        "high": np.random.uniform(20000, 30000, 50),
        "low": np.random.uniform(20000, 30000, 50),
        "close": np.random.uniform(20000, 30000, 50),
        "volume": np.random.uniform(100, 1000, 50)
    }
    df = pd.DataFrame(data, index=dates)
    features_df = compute_features(df)
    
    X = build_feature_matrix(features_df)
    assert isinstance(X, np.ndarray)
    assert X.shape[1] == 11 # Based on FEATURE_COLS

def test_build_labels():
    dates = pd.date_range("2023-01-01", periods=50)
    data = {
        "close": np.linspace(100, 200, 50) # Increasing, should have buy signals
    }
    df = pd.DataFrame(data, index=dates)
    
    y = build_labels(df)
    assert isinstance(y, np.ndarray)
    assert len(y) == 49 # horizon = 1
