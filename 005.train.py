
import torch
import tiktoken

# Load dataset
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = tiktoken.get_encoding("gpt2")
tokens = tokenizer.encode(text)

data = torch.tensor(tokens, dtype=torch.long)

# Batch configuration
batch_size = 4
block_size = 8

def get_batch(data, batch_size, block_size):
    # Random starting positions
    ix = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    # Input sequences
    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    # Target sequences (shifted by one)
    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y

# Generate one batch
x, y = get_batch(data, batch_size, block_size)

print("Input shape:", x.shape)
print("Target shape:", y.shape)

print("\nInputs:\n", x)
print("\nTargets:\n", y)


"""
Description:
This script implements batching for language model training. It defines the `get_batch`
function, which samples random starting indices across the tokenized dataset and extracts
slices of length `block_size` for inputs `x` along with time-shifted targets `y` (offset by 1).
It stacks these slices into mini-batch tensors of shape `(batch_size, block_size)` and
prints sample inputs and targets.
"""

