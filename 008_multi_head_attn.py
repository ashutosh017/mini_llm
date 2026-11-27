
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Head(nn.Module):
    def __init__(self, head_size, embedding_dim):
        super().__init__()

        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(Q.shape[-1])

        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        )

        scores = scores.masked_fill(mask == 0, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)

        output = attention_weights @ V

        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            Head(head_size, embedding_dim)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        outputs = [head(x) for head in self.heads]

        concatenated = torch.cat(outputs, dim=-1)

        return self.projection(concatenated)


if __name__ == "__main__":
    x = torch.randn(4, 8, 128)

    model = MultiHeadAttention(
        embedding_dim=128,
        num_heads=4
    )

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))


"""
Description:
This script implements Multi-Head Attention (`MultiHeadAttention`) using individual `Head`
modules. Multiple causal self-attention heads run in parallel, each operating on a subspace
of dimension `head_size = embedding_dim // num_heads`. The outputs of all heads are
concatenated along the embedding dimension and projected back through a final linear layer.
It includes a test block confirming tensor shapes and parameter counts.
"""

