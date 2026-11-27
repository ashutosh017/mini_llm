import torch
import tiktoken

# Load and tokenize dataset
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = tiktoken.get_encoding("gpt2")
tokens = tokenizer.encode(text)

data = torch.tensor(tokens, dtype=torch.long)

# Create input and target sequences
x = data[:-1]
y = data[1:]

print("Input shape:", x.shape)
print("Target shape:", y.shape)

print("\nFirst 10 input tokens:")
print(x[:10])

print("\nFirst 10 target tokens:")
print(y[:10])


"""
Description:
This script prepares the sequential autoregressive training pairs from the tokenized
`dataset.txt`. It constructs an input sequence `x = data[:-1]` and a target sequence
`y = data[1:]`, shifting targets forward by one position so that at each token position
the model is tasked with predicting the subsequent token. It prints the resulting tensor
shapes and previews the first 10 input and target tokens.
"""
