
import torch
import tiktoken
import importlib.util

# Load GPT model module
spec = importlib.util.spec_from_file_location(
    "gpt_model", "011_gpt_model.py"
)

gpt_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt_module)

GPTLanguageModel = gpt_module.GPTLanguageModel

# Configuration
context_length = 128

# Load tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# Initialize model
model = GPTLanguageModel()

# Load trained weights
model.load_state_dict(
    torch.load(
        "gpt_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


@torch.no_grad()
def generate(idx, max_new_tokens):

    for _ in range(max_new_tokens):

        # Keep only the latest context
        idx_cond = idx[:, -context_length:]

        # Forward pass
        logits = model(idx_cond)

        # Get predictions for the last position
        logits = logits[:, -1, :]

        top_probs, top_indices = torch.topk(
            torch.softmax(logits, dim=-1),
            k=10
        )

        for prob, token_id in zip(top_probs[0], top_indices[0]):
            print(
                tokenizer.decode([token_id.item()]),
                prob.item()
            )

        # Convert logits into probabilities
        probabilities = torch.softmax(logits, dim=-1)

        # Sample the next token
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        # Append the predicted token
        idx = torch.cat((idx, next_token), dim=1)

    return idx


# Starting prompt
prompt = "The number one mistake"

# Tokenize prompt
input_ids = tokenizer.encode(prompt)

idx = torch.tensor([input_ids], dtype=torch.long)

# Generate 200 new tokens
output = generate(idx, max_new_tokens=200)

# Decode generated tokens
generated_text = tokenizer.decode(output[0].tolist())

print("\nGenerated text:\n")
print(generated_text)


"""
Description:
This script runs autoregressive text generation using the trained `GPTLanguageModel`.
It dynamically imports the model architecture, initializes the GPT-2 tokenizer, and loads the
trained model parameters from `gpt_model.pth`. Starting from a text prompt ("The number one mistake"),
the `generate` function crops input context to `context_length`, computes forward-pass logits, displays
top-10 next-token candidate probabilities, samples the next token using a categorical distribution
(`torch.multinomial`), appends it to the context, repeats for `max_new_tokens` (200), and prints the
final decoded text.
"""

