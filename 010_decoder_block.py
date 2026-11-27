
import torch
import torch.nn as nn

import importlib.util

def load_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(
        module_name, filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

attention_module = load_module(
    "008_multi_head_attn.py",
    "attention_module"
)

feedforward_module = load_module(
    "009_feedforward.py",
    "feedforward_module"
)

MultiHeadAttention = attention_module.MultiHeadAttention
FeedForward = feedforward_module.FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim, num_heads
        )

        self.feed_forward = FeedForward(embedding_dim)

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        # Multi-head attention + residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward + residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


if __name__ == "__main__":

    x = torch.randn(4, 8, 128)

    model = TransformerBlock(
        embedding_dim=128,
        num_heads=4
    )

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )


"""
Description:
This script builds a complete Transformer Decoder Block (`TransformerBlock`). It dynamically
loads `MultiHeadAttention` from `008_multi_head_attn.py` and `FeedForward` from
`009_feedforward.py`. The block applies pre-layer normalization (`nn.LayerNorm`) before each
sub-layer along with residual connections around both the multi-head attention and the feed-forward
network: `x = x + attention(ln1(x))` followed by `x = x + feed_forward(ln2(x))`.
It includes a verification test confirming parameter counts and tensor shapes.
"""

