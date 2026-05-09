import pandas as pd
import numpy as np
from src.utils.trading_bot import EnsembleTrader
from src.utils.data_processing import compute_features

def test_ensemble_trader():
    # Mock data
    dates = pd.date_range("2023-01-01", periods=100)
    data = {
        "open": np.random.uniform(20000, 30000, 100),
        "high": np.random.uniform(20000, 30000, 100),
        "low": np.random.uniform(20000, 30000, 100),
        "close": np.random.uniform(20000, 30000, 100),
        "volume": np.random.uniform(100, 1000, 100)
    }
    df = pd.DataFrame(data, index=dates)
    
    trader = EnsembleTrader()
    
    # Needs a try-except because 100 points might not be enough to train ML models depending on split,
    # but the ML models fallback to basic thresholds anyway.
    trader.train(df)
    
    signal_data = trader.get_signal(df)
    
    assert "signal" in signal_data
    assert signal_data["signal"] in ["BUY", "SELL", "HOLD"]
    assert "confidence" in signal_data
    assert "breakdown" in signal_data
