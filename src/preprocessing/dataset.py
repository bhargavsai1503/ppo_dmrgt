import torch
from torch.utils.data import Dataset
from typing import Tuple

class TemporalGraphDataset(Dataset):
    """Custom PyTorch Dataset for Spatio-Temporal Graph Transformer.

    Returns:
        features: Shape (num_stocks, lookback_window, feature_dim)
        adjacency: Shape (num_stocks, num_stocks)
        target_return: Shape (num_stocks,)
        target_direction: Shape (num_stocks,)
    """
    def __init__(
        self, 
        features: torch.Tensor, 
        adjacency: torch.Tensor, 
        target_returns: torch.Tensor, 
        target_directions: torch.Tensor,
        lookback_window: int = 60
    ):
        """
        Args:
            features: Tensor of shape (num_dates, num_stocks, feature_dim)
            adjacency: Tensor of shape (num_dates, num_stocks, num_stocks)
            target_returns: Tensor of shape (num_dates, num_stocks)
            target_directions: Tensor of shape (num_dates, num_stocks)
            lookback_window: Number of historical days to look back.
        """
        assert len(features) == len(adjacency) == len(target_returns) == len(target_directions)
        self.features = features
        self.adjacency = adjacency
        self.target_returns = target_returns
        self.target_directions = target_directions
        self.lookback_window = lookback_window
        
        # We can only start sampling from lookback_window - 1
        self.start_idx = self.lookback_window - 1
        self.num_samples = len(features) - self.start_idx

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Map dataset index to sequence index
        seq_idx = idx + self.start_idx
        
        # Slice features over lookback window: (lookback_window, num_stocks, feature_dim)
        feat_window = self.features[seq_idx - self.lookback_window + 1 : seq_idx + 1]
        
        # Transpose to match model input shape: (num_stocks, lookback_window, feature_dim)
        feat_window = feat_window.transpose(0, 1)
        
        # Adjacency matrix for the target day t
        adj = self.adjacency[seq_idx]
        
        # Target returns and directions at t+1 (saved at index seq_idx in preprocessed file)
        target_ret = self.target_returns[seq_idx]
        target_dir = self.target_directions[seq_idx]
        
        return feat_window, adj, target_ret, target_dir
