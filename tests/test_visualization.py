import pandas as pd
import numpy as np
from src.utils.visualization import get_chart_data, get_performance_stats

def test_get_chart_data():
    dates = pd.date_range("2023-01-01", periods=20)
    data = {
        "open": np.random.uniform(20000, 30000, 20),
        "high": np.random.uniform(20000, 30000, 20),
        "low": np.random.uniform(20000, 30000, 20),
        "close": np.random.uniform(20000, 30000, 20),
        "volume": np.random.uniform(100, 1000, 20)
    }
    df = pd.DataFrame(data, index=dates)
    
    chart_data = get_chart_data(df)
    
    assert "timestamps" in chart_data
    assert "close" in chart_data
    assert "rsi" in chart_data
    assert len(chart_data["timestamps"]) <= 100

def test_get_performance_stats():
    dates = pd.date_range("2023-01-01", periods=20)
    data = {
        "open": np.random.uniform(20000, 30000, 20),
        "high": np.random.uniform(20000, 30000, 20),
        "low": np.random.uniform(20000, 30000, 20),
        "close": np.random.uniform(20000, 30000, 20),
        "volume": np.random.uniform(100, 1000, 20)
    }
    df = pd.DataFrame(data, index=dates)
    
    stats = get_performance_stats(df)
    
    assert "52w_high" in stats
    assert "52w_low" in stats
    assert "daily_high" in stats
    assert "price_change_7d" in stats
