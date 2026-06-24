import numpy as np
from typing import List, Dict

def build_sector_graph(tickers: List[str], sectors_map: Dict[str, str]) -> np.ndarray:
    """Build the static binary sector graph.

    Args:
        tickers: List of stock tickers in the dataset.
        sectors_map: Dictionary mapping tickers to their respective sectors.

    Returns:
        np.ndarray: Binary adjacency matrix of shape (num_stocks, num_stocks).
    """
    num_stocks = len(tickers)
    adj = np.zeros((num_stocks, num_stocks), dtype=np.float32)
    
    for i in range(num_stocks):
        for j in range(num_stocks):
            sec_i = sectors_map.get(tickers[i])
            sec_j = sectors_map.get(tickers[j])
            
            # Same sector = 1, different = 0
            if sec_i and sec_j and sec_i == sec_j:
                adj[i, j] = 1.0
                
    return adj
