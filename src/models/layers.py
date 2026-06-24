import torch
import torch.nn as nn
from src.models.attention import GraphAwareMultiheadAttention

class TemporalEmbeddingLayer(nn.Module):
    """Temporal embedding layer that projects sequential stock features into embedding space.
    
    Uses a GRU to process the lookback window of features.
    """
    def __init__(self, feature_dim: int, embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=embed_dim,
            num_layers=1,
            batch_first=True
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input of shape (batch_size, num_stocks, lookback_window, feature_dim).

        Returns:
            torch.Tensor: Embedded stock features of shape (batch_size, num_stocks, embed_dim).
        """
        batch_size, num_stocks, seq_len, feat_dim = x.shape
        
        # Flatten batch and stock dimensions for GRU: (batch_size * num_stocks, seq_len, feat_dim)
        x_flat = x.view(batch_size * num_stocks, seq_len, feat_dim)
        
        # GRU forward
        # out shape: (batch_size * num_stocks, seq_len, embed_dim)
        out, _ = self.gru(x_flat)
        
        # Select last time step representation: (batch_size * num_stocks, embed_dim)
        out_last = out[:, -1, :]
        
        # Feedforward and projection
        out_proj = self.proj(out_last)
        out_proj = self.relu(out_proj)
        out_proj = self.dropout(out_proj)
        
        # Reshape back: (batch_size, num_stocks, embed_dim)
        return out_proj.view(batch_size, num_stocks, -1)


class GraphTransformerEncoderLayer(nn.Module):
    """Custom Transformer Encoder Layer that incorporates Graph-Aware Attention."""
    def __init__(
        self, 
        embed_dim: int = 128, 
        num_heads: int = 8, 
        dim_feedforward: int = 512, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.self_attn = GraphAwareMultiheadAttention(embed_dim, num_heads, dropout)
        
        # FFN
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        
        # Norm and dropout
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = nn.ReLU()

    def forward(self, src: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            src: Input of shape (batch_size, num_stocks, embed_dim).
            adj: Adjacency matrix of shape (batch_size, num_stocks, num_stocks).

        Returns:
            torch.Tensor: Encoded embeddings of shape (batch_size, num_stocks, embed_dim).
        """
        # Pre-LN structure
        # 1. Attention Block
        src2 = self.norm1(src)
        src2 = self.self_attn(src2, adj)
        src = src + self.dropout1(src2)
        
        # 2. Feedforward Block
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        
        return src

