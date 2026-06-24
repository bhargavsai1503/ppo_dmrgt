import numpy as np
import pandas as pd
import yaml
import os
import sys
from typing import Dict, Any, List, Tuple

# Add project root to sys.path to enable importing the 'src' module when run directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.graph.sector_graph import build_sector_graph
from src.graph.correlation_graph import build_correlation_graph
from src.graph.volatility_graph import build_volatility_graph
from src.graph.momentum_graph import build_momentum_graph
from src.utils.logger import setup_logger

def build_all_graphs(
    df: pd.DataFrame, 
    tickers: List[str], 
    config: Dict[str, Any],
    logger
) -> np.ndarray:
    """Build and fuse the dynamic graphs for all dates in the dataset.

    Args:
        df: Processed features DataFrame.
        tickers: List of valid stock tickers.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        np.ndarray: Fused adjacency matrices of shape (num_dates, num_stocks, num_stocks).
    """
    num_stocks = len(tickers)
    unique_dates = sorted(df['Date'].unique())
    num_dates = len(unique_dates)
    
    logger.info(f"Pivoting features to build daily graphs for {num_dates} dates...")
    
    # Pivot features to shape (num_dates, num_stocks)
    # Using raw 'Daily_Return' for correlation before normalization
    # Wait, df might contain normalized 'Daily_Return' and others.
    # To be safe, we can use the Daily_Return column. If it's normalized, the correlation is identical!
    # Correlation(X, Y) is invariant to linear transformations (like z-score normalization).
    # So using the normalized or raw daily return yields the EXACT same correlation matrix!
    # That is mathematically guaranteed. So pivoting direct columns is perfectly fine!
    
    returns_pivot = df.pivot(index='Date', columns='Ticker', values='Daily_Return').sort_index()
    vol_pivot = df.pivot(index='Date', columns='Ticker', values='Volatility_20').sort_index()
    mom_pivot = df.pivot(index='Date', columns='Ticker', values='Momentum').sort_index()
    
    # Ensure they are sorted by Date and align with unique_dates
    assert list(returns_pivot.index) == unique_dates
    
    # 1. Build Static Sector Graph
    sectors_map = config['data']['sectors']
    sec_graph = build_sector_graph(tickers, sectors_map)
    
    # 2. Get fusion weights
    fusion_weights = config['graph']['fusion']
    alpha = fusion_weights.get('alpha', 0.25)
    beta = fusion_weights.get('beta', 0.35)
    gamma = fusion_weights.get('gamma', 0.20)
    delta = fusion_weights.get('delta', 0.20)
    
    corr_window = config['features'].get('rolling_corr_window', 60)
    
    # Pre-allocate array for all fused graphs
    # shape: (num_dates, num_stocks, num_stocks)
    fused_graphs = np.zeros((num_dates, num_stocks, num_stocks), dtype=np.float32)
    
    first_valid_idx = corr_window - 1
    
    logger.info(f"Generating dynamic graphs... (Correlation window = {corr_window})")
    
    # Compute for t >= first_valid_idx
    for t in range(first_valid_idx, num_dates):
        # Slice rolling returns for correlation: (corr_window, num_stocks)
        window_returns = returns_pivot.iloc[t - corr_window + 1 : t + 1]
        corr_graph = build_correlation_graph(window_returns)
        
        # Volatility similarity for day t
        vols_t = vol_pivot.iloc[t].values
        vol_graph = build_volatility_graph(vols_t)
        
        # Momentum similarity for day t
        moms_t = mom_pivot.iloc[t].values
        mom_graph = build_momentum_graph(moms_t)
        
        # Fuse graphs
        A_t = (
            alpha * sec_graph +
            beta * corr_graph +
            gamma * vol_graph +
            delta * mom_graph
        )
        
        fused_graphs[t] = A_t
        
    # Back-fill the first (corr_window - 1) graphs with the first computed graph
    first_computed_graph = fused_graphs[first_valid_idx]
    for t in range(first_valid_idx):
        fused_graphs[t] = first_computed_graph
        
    logger.info(f"Successfully generated fused graphs of shape {fused_graphs.shape}")
    return fused_graphs
