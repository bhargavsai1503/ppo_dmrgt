import numpy as np

def build_volatility_graph(volatilities: np.ndarray) -> np.ndarray:
    """Build the volatility similarity graph for a single day.

    Args:
        volatilities: 1D numpy array of shape (num_stocks,) containing rolling volatility for each stock.

    Returns:
        np.ndarray: Adjacency matrix of shape (num_stocks, num_stocks).
    """
    # Use broadcasting to compute absolute differences
    abs_diff = np.abs(volatilities[:, np.newaxis] - volatilities[np.newaxis, :])
    
    # Compute similarity: 1 / (1 + abs(vol_i - vol_j))
    adj = 1.0 / (1.0 + abs_diff)
    
    return adj.astype(np.float32)
