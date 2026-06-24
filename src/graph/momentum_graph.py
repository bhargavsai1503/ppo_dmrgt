import numpy as np

def build_momentum_graph(momentums: np.ndarray) -> np.ndarray:
    """Build the momentum similarity graph for a single day.

    Args:
        momentums: 1D numpy array of shape (num_stocks,) containing momentum value for each stock.

    Returns:
        np.ndarray: Adjacency matrix of shape (num_stocks, num_stocks).
    """
    # Use broadcasting to compute absolute differences
    abs_diff = np.abs(momentums[:, np.newaxis] - momentums[np.newaxis, :])
    
    # Compute similarity: 1 / (1 + abs(mom_i - mom_j))
    adj = 1.0 / (1.0 + abs_diff)
    
    return adj.astype(np.float32)
