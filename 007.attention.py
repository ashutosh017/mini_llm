
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        batch_size, seq_length, embedding_dim = x.shape

        # 1. Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # 2. Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # 3. Scale scores
        scores = scores / math.sqrt(embedding_dim)

        # 4. Create causal mask
        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        )

        scores = scores.masked_fill(mask == 0, float("-inf"))

        # 5. Apply softmax
        attention_weights = F.softmax(scores, dim=-1)

        # 6. Weighted sum of values
        output = attention_weights @ V

        return output


# Test
if __name__ == "__main__":
    x = torch.randn(2, 4, 128)

    attention = SelfAttention(128)

    output = attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Parameters:", sum(p.numel() for p in attention.parameters()))


"""
Description:
This script implements a single-head causal self-attention mechanism (`SelfAttention`).
It projects incoming embeddings into Query, Key, and Value representations using linear layers,
computes raw attention dot-product scores (Q @ K^T), scales them by 1 / sqrt(embedding_dim),
applies a lower-triangular causal mask to ensure tokens cannot attend to future positions,
normalizes with softmax to produce attention weights, and computes the weighted sum over Values.
It includes a test verifying input/output shapes and parameter counts.
"""

