import numpy as np
import pandas as pd
from typing import List

def build_correlation_graph(returns_window: pd.DataFrame) -> np.ndarray:
    """Build the correlation graph for a specific window of returns.

    Args:
        returns_window: DataFrame of shape (window_len, num_stocks) with daily returns.

    Returns:
        np.ndarray: Adjacency matrix of shape (num_stocks, num_stocks).
    """
    # Compute correlation matrix
    corr_df = returns_window.corr(method='pearson')
    
    # Fill any NaNs (e.g. from constant returns due to trading halts) with 0
    corr_df = corr_df.fillna(0.0)
    
    # Adjacency is absolute value of correlation
    adj = corr_df.abs().values
    
    return adj.astype(np.float32)
