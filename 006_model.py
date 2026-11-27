
import torch
import torch.nn as nn

# Model configuration
vocab_size = 50257
embedding_dim = 128
context_length = 128

class GPTEmbedding(nn.Module):
    def __init__(self):
        super().__init__()

        # Converts token IDs into vectors
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Represents the position of each token
        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

    def forward(self, x):
        # x shape: (batch_size, sequence_length)
        batch_size, sequence_length = x.shape

        # Token embeddings
        token_embeds = self.token_embedding(x)

        # Position IDs: 0, 1, 2, ..., sequence_length - 1
        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        # Positional embeddings
        position_embeds = self.position_embedding(positions)

        # Combine both embeddings
        embeddings = token_embeds + position_embeds

        return embeddings


# Test the embedding layer
if __name__ == "__main__":
    x = torch.tensor([
        [464, 1271, 530, 7457],
        [326, 6510, 787, 706]
    ])

    model = GPTEmbedding()

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("First token embedding:", output[0, 0])
    print("Total parameters:", sum(p.numel() for p in model.parameters()))


"""
Description:
This script defines the `GPTEmbedding` module, which maps discrete token indices into dense
continuous vector representations for a Transformer. It instantiates both a learned token
embedding table (`nn.Embedding(vocab_size, embedding_dim)`) and a learned positional embedding
table (`nn.Embedding(context_length, embedding_dim)`), summing them in the forward pass to produce
position-aware token representations. The script tests this layer with dummy token inputs and
verifies output dimensions and parameter counts.
"""

