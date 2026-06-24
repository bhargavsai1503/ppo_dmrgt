import math
import torch
import torch.nn as nn

class GraphAwareMultiheadAttention(nn.Module):
    """Graph-Aware Multi-Head Attention layer.
    
    Formula:
        scores = (Q @ K^T) / sqrt(d_head) + A
        attn_weights = softmax(scores)
        output = attn_weights @ V
    """
    def __init__(self, embed_dim: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.d_head = embed_dim // num_heads
        
        # Projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input embeddings of shape (batch_size, num_stocks, embed_dim).
            adj: Adjacency matrices of shape (batch_size, num_stocks, num_stocks).

        Returns:
            torch.Tensor: Output embeddings of shape (batch_size, num_stocks, embed_dim).
        """
        batch_size, num_stocks, _ = x.shape
        
        # 1. Project Q, K, V
        q = self.q_proj(x)  # (batch_size, num_stocks, embed_dim)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 2. Reshape to (batch_size, num_heads, num_stocks, d_head)
        q = q.view(batch_size, num_stocks, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, num_stocks, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, num_stocks, self.num_heads, self.d_head).transpose(1, 2)
        
        # 3. Compute attention logits
        # (batch_size, num_heads, num_stocks, num_stocks)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        
        # Add adjacency matrix bias
        # adj is (batch_size, num_stocks, num_stocks), we unsqueeze to add along head dimension
        scores = scores + adj.unsqueeze(1)
        
        # 4. Softmax and Dropout
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 5. Multiply by V
        # (batch_size, num_heads, num_stocks, d_head)
        context = torch.matmul(attn_weights, v)
        
        # 6. Concatenate and project back
        # (batch_size, num_stocks, embed_dim)
        context = context.transpose(1, 2).contiguous().view(batch_size, num_stocks, self.embed_dim)
        output = self.out_proj(context)
        
        return output
