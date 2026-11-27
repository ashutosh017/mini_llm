# from pathlib import Path
# from collections import Counter

# directory = Path("transcripts")

# files = [f for f in directory.rglob("*") if f.is_file()]

# extensions = Counter(f.suffix for f in files)

# total_size = sum(f.stat().st_size for f in files)

# print("Total files:", len(files))
# print("File formats:", extensions)
# print("Total size:", round(total_size / (1024 * 1024), 2), "MB")

# from pathlib import Path

# directory = Path("transcripts")

# file = next(directory.glob("*.txt"))

# with open(file, "r", encoding="utf-8") as f:
#     content = f.read()

# print(content[:2000])

# from pathlib import Path

# directory = Path("transcripts")

# word_counts = []

# for file in directory.glob("*.txt"):
#     text = file.read_text(encoding="utf-8", errors="ignore")
#     word_counts.append(len(text.split()))

# print("Total words:", sum(word_counts))
# print("Average words per file:", round(sum(word_counts) / len(word_counts), 2))
# print("Shortest transcript:", min(word_counts), "words")
# print("Longest transcript:", max(word_counts), "words")

# from pathlib import Path

# directory = Path("transcripts")

# empty = 0
# short = 0
# medium = 0
# long = 0

# for file in directory.glob("*.txt"):
#     text = file.read_text(encoding="utf-8", errors="ignore")
#     words = len(text.split())

#     if words == 0:
#         empty += 1
#     elif words < 100:
#         short += 1
#     elif words < 1000:
#         medium += 1
#     else:
#         long += 1

# print("Empty files:", empty)
# print("Short files (<100 words):", short)
# print("Medium files (100-999 words):", medium)
# print("Long files (1000+ words):", long)

from pathlib import Path
import random

directory = Path("transcripts")
files = list(directory.glob("*.txt"))

for file in random.sample(files, min(5, len(files))):
    content = file.read_text(encoding="utf-8", errors="ignore")

    print(f"\n{'='*60}")
    print("FILE:", file.name)
    print("CONTENT:")
    print(content[:1000])


"""
Description:
This script inspects raw transcript text files located in the `transcripts/` directory.
It randomly samples up to 5 transcript files and prints their file names along with
the first 1,000 characters of each file to preview data format and text quality.
Earlier commented sections provide utilities for inspecting file counts, extensions,
file sizes, word counts, and length distributions.
"""
