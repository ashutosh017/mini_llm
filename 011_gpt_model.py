
import torch
import torch.nn as nn
import importlib.util


# Load our existing numbered Python modules
def load_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(
        module_name, filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


attention_module = load_module(
    "008_multi_head_attn.py", "attention_module"
)

feedforward_module = load_module(
    "009_feedforward.py", "feedforward_module"
)

MultiHeadAttention = attention_module.MultiHeadAttention
FeedForward = feedforward_module.FeedForward


# Configuration
vocab_size = 50257
context_length = 128
embedding_dim = 128
num_heads = 4
num_layers = 2


# Transformer Decoder Block
class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim, num_heads
        )

        self.feed_forward = FeedForward(embedding_dim)

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


# GPT Model
class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(num_layers)]
        )

        self.final_ln = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim, vocab_size
        )

    def forward(self, x):
        batch_size, seq_length = x.shape

        # Token embeddings
        token_embeds = self.token_embedding(x)

        # Positional embeddings
        positions = torch.arange(
            seq_length, device=x.device
        )

        position_embeds = self.position_embedding(positions)

        # Combine embeddings
        x = token_embeds + position_embeds

        # Transformer decoder blocks
        x = self.blocks(x)

        # Final normalization
        x = self.final_ln(x)

        # Vocabulary logits
        logits = self.lm_head(x)

        return logits


# Test the complete model
if __name__ == "__main__":

    x = torch.randint(
        0, vocab_size, (4, 8)
    )

    model = GPTLanguageModel()

    logits = model(x)

    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )
if __name__ == "__main__":

    import torch.nn.functional as F

    batch_size = 4
    sequence_length = 8

    # Random input and target tokens for testing
    x = torch.randint(
        0, vocab_size, (batch_size, sequence_length)
    )

    y = torch.randint(
        0, vocab_size, (batch_size, sequence_length)
    )

    model = GPTLanguageModel()

    # Forward pass
    logits = model(x)

    # Reshape logits and targets for cross-entropy
    B, T, C = logits.shape

    logits = logits.view(B * T, C)
    targets = y.view(B * T)

    # Calculate cross-entropy loss
    loss = F.cross_entropy(logits, targets)
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4
    )

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update model parameters
    optimizer.step()

    print("Loss:", loss.item())
    print("Backpropagation completed!")
    print("Optimizer step completed!")

    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)
    print("Targets shape:", targets.shape)
    print("Loss:", loss.item())


"""
Description:
This script defines the complete GPT Language Model architecture (`GPTLanguageModel`). It integrates
token embeddings, learned positional embeddings, a stacked sequence of `TransformerBlock` decoder layers,
a final LayerNorm layer, and a linear language modeling head projecting hidden states to vocabulary logits.
The test execution block instantiates the model, executes a forward pass on random tokens, computes
the cross-entropy loss against target tokens, performs backpropagation, and steps an AdamW optimizer
to verify the full forward-backward cycle.
"""
