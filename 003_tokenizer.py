import tiktoken
import torch
from collections import Counter

with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = tiktoken.get_encoding("gpt2")

tokens = tokenizer.encode(text)

print("Characters:", len(text))
print("Tokens:", len(tokens))
# print("First 50 tokens:", tokens[:50])

decoded = tokenizer.decode(tokens[:50])
print(decoded)

unique_tokens = set(tokens)

print("Total token occurrences:", len(tokens))
print("Unique tokens in dataset:", len(unique_tokens))
print("GPT-2 vocabulary size:", tokenizer.n_vocab)



frequency = Counter(tokens)

# print("Top 20 most frequent tokens:\n")

# for token_id, count in frequency.most_common(20):
#     print(
#         f"Token ID: {token_id}, "
#         f"Count: {count}, "
#         f"Text: {repr(tokenizer.decode([token_id]))}"
#     )


# Read the combined dataset
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Tokenize the text
tokenizer = tiktoken.get_encoding("gpt2")
tokens = tokenizer.encode(text)

# Convert token IDs into a PyTorch tensor
data = torch.tensor(tokens, dtype=torch.long)

# print("Total tokens:", len(tokens))
print("Tensor shape:", data.shape)
print("Tensor dtype:", data.dtype)
print("First 20 elements:", data[:20])


"""
Description:
This script demonstrates tokenization of `dataset.txt` using OpenAI's `tiktoken` library
with the GPT-2 BPE (Byte-Pair Encoding) tokenizer. It encodes the entire text corpus into
token IDs, analyzes character-to-token ratios, verifies unique token counts against GPT-2's
50,257 vocabulary size, tests decoding tokens back into text, analyzes token frequencies,
and converts the resulting token list into a PyTorch 1D integer tensor (`torch.long`).
"""
