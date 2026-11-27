from pathlib import Path

source_dir = Path("transcripts")
output_file = Path("dataset.txt")

with output_file.open("w", encoding="utf-8") as output:
    for file in sorted(source_dir.glob("*.txt")):
        text = file.read_text(encoding="utf-8", errors="ignore")

        if text.strip():
            output.write(text.strip())
            output.write("\n\n")

print("Dataset created!")
print("Size:", output_file.stat().st_size, "bytes")


"""
Description:
This script consolidates all transcript files from the `transcripts/` folder into a single
unified dataset text file (`dataset.txt`). It iterates through sorted `.txt` files, trims
leading/trailing whitespace, ignores empty files, separates individual documents with double
newlines, and prints the final size of the generated dataset in bytes.
"""
