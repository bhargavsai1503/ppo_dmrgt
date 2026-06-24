import torch
import torch.nn as nn
from typing import Tuple
from src.models.layers import TemporalEmbeddingLayer, GraphTransformerEncoderLayer

class SpatioTemporalGraphTransformer(nn.Module):
    """Spatio-Temporal Graph Transformer model.
    
    Architecture:
        1. TemporalEmbeddingLayer (GRU)
        2. Multiple GraphTransformerEncoderLayers (with Graph-Aware Attention)
        3. MLP Head (predicts next-day return and direction logit for each stock)
    """
    def __init__(
        self, 
        feature_dim: int, 
        embed_dim: int = 128, 
        num_heads: int = 8, 
        num_layers: int = 2, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.embedding = TemporalEmbeddingLayer(feature_dim, embed_dim, dropout)
        
        # Stack of custom transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            GraphTransformerEncoderLayer(
                embed_dim=embed_dim, 
                num_heads=num_heads, 
                dim_feedforward=embed_dim * 4, 
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # MLP Head predicting: [predicted_return, direction_logit]
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input feature tensor of shape (batch_size, num_stocks, lookback_window, feature_dim).
            adj: Fused adjacency matrix of shape (batch_size, num_stocks, num_stocks).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - predicted_returns: Shape (batch_size, num_stocks)
                - direction_logits: Shape (batch_size, num_stocks)
        """
        # 1. Embed sequential stock features: (batch_size, num_stocks, embed_dim)
        x_embed = self.embedding(x)
        
        # 2. Pass through Graph Transformer Encoder layers
        h = x_embed
        for layer in self.encoder_layers:
            h = layer(h, adj)
            
        # 3. Predict returns and direction logits
        # output shape: (batch_size, num_stocks, 2)
        out = self.mlp_head(h)
        
        predicted_returns = out[:, :, 0]
        direction_logits = out[:, :, 1]
        
        return predicted_returns, direction_logits
