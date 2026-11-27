
import torch
from importlib.util import spec_from_file_location, module_from_spec

# Load GPT model
spec = spec_from_file_location(
    "gpt_model", "011_gpt_model.py"
)
gpt_module = module_from_spec(spec)
spec.loader.exec_module(gpt_module)

GPTLanguageModel = gpt_module.GPTLanguageModel

# Configuration
batch_size = 4
block_size = 128

# Load dataset
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
tokens = tokenizer.encode(text)

data = torch.tensor(tokens, dtype=torch.long)

# Split into training and validation data
split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]


def get_batch(data):
    ix = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y



import torch.nn.functional as F

# Initialize model
model = GPTLanguageModel()

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)

# Training configuration
max_iters = 1000
eval_interval = 100
eval_iters = 20


# Estimate training and validation loss
@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split_name, split_data in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = []

        for _ in range(eval_iters):
            x, y = get_batch(split_data)

            logits = model(x)

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                y.reshape(B * T)
            )

            losses.append(loss.item())

        results[split_name] = sum(losses) / len(losses)

    model.train()

    return results


# Training loop
for step in range(max_iters):

    if step % eval_interval == 0:
        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train loss {losses['train']:.4f}, "
            f"Validation loss {losses['val']:.4f}"
        )

    # Sample training batch
    x, y = get_batch(train_data)

    # Forward pass
    logits = model(x)

    B, T, C = logits.shape

    # Calculate loss
    loss = F.cross_entropy(
        logits.reshape(B * T, C),
        y.reshape(B * T)
    )

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Update parameters
    optimizer.step()

print("Training completed!")

torch.save(
    model.state_dict(),
    "gpt_model.pth"
)

print("Model saved successfully!")


"""
Description:
This script performs end-to-end training of the `GPTLanguageModel` on `dataset.txt`.
It tokenizes the text dataset using `tiktoken` (GPT-2 encoding), partitions it into 90% training
and 10% validation sets, and samples batches using `get_batch`. It sets up an AdamW optimizer,
runs an iterative training loop for 1,000 steps, periodically evaluates and reports both training
and validation cross-entropy loss via `estimate_loss()`, and saves the trained model weights
to `gpt_model.pth`.
"""
