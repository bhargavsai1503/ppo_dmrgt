import torch
import torch.nn as nn
from typing import Tuple

class CombinedLoss(nn.Module):
    """Combined loss function for portfolio prediction framework.
    
    Formula:
        L = 0.6 * MSE_Loss + 0.3 * Directional_Loss + 0.1 * Graph_Loss
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self, 
        pred_returns: torch.Tensor, 
        true_returns: torch.Tensor, 
        pred_dir_logits: torch.Tensor, 
        true_directions: torch.Tensor, 
        adj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the combined loss.

        Args:
            pred_returns: Predicted returns of shape (batch_size, num_stocks).
            true_returns: True returns of shape (batch_size, num_stocks).
            pred_dir_logits: Predicted direction logits of shape (batch_size, num_stocks).
            true_directions: True directions of shape (batch_size, num_stocks).
            adj: Adjacency matrices of shape (batch_size, num_stocks, num_stocks).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: 
                - total_loss
                - mse_loss
                - directional_loss
                - graph_smoothness_loss
        """
        # 1. Prediction Loss (MSE)
        mse_loss = self.mse(pred_returns, true_returns)
        
        # 2. Directional Loss (BCE)
        dir_loss = self.bce(pred_dir_logits, true_directions.float())
        
        # 3. Graph Smoothness Regularization
        # Formula: L_smooth = (1 / N^2) * sum_{i,j} A_ij * (y_i - y_j)^2
        # Vectorized implementation:
        batch_size, num_stocks = pred_returns.shape
        
        # Expand pred_returns to compute pairwise differences
        # shape: (batch_size, num_stocks, 1) and (batch_size, 1, num_stocks)
        y_i = pred_returns.unsqueeze(2)
        y_j = pred_returns.unsqueeze(1)
        
        # Pairwise square differences: (batch_size, num_stocks, num_stocks)
        sq_diff = torch.pow(y_i - y_j, 2)
        
        # Element-wise product with Adjacency matrix and sum
        # Normalize by batch_size and num_stocks^2
        graph_loss = torch.sum(adj * sq_diff) / (batch_size * (num_stocks ** 2))
        
        # 4. Total Loss
        total_loss = 0.6 * mse_loss + 0.3 * dir_loss + 0.1 * graph_loss
        
        return total_loss, mse_loss, dir_loss, graph_loss
