
import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    x = torch.randn(4, 8, 128)

    model = FeedForward(128)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))


"""
Description:
This script implements the point-wise Feed-Forward Network (`FeedForward`) module used in
Transformer blocks. It consists of a two-layer multi-layer perceptron (MLP) with an expansion
factor of 4: a linear layer projecting from `embedding_dim` to `4 * embedding_dim`, a ReLU
non-linearity, and a projection back to `embedding_dim`. It includes a test block validating
tensor shapes and parameter counts.
"""

