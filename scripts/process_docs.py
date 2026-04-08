from pathlib import Path
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

RAW_DIR = Path("data/raw/stripe_docs")
OUT_FILE = Path("data/processed/chunks.json")

os.makedirs(OUT_FILE.parent, exist_ok=True)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=3000,
    chunk_overlap=200
)

import re

def clean_text(text: str) -> str:
    # Remove excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove markdown links but keep text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove empty lines
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line != ""]

    return "\n".join(lines)


def process_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    text = clean_text(text)
    chunks = splitter.split_text(text)

    docs = []
    for i, chunk in enumerate(chunks):
        docs.append({
            "text": chunk,
            "source": "stripe_docs",
            "file": filepath.name,
            "chunk_id": i
        })

    return docs


def main():
    all_docs = []

    for file in RAW_DIR.glob("*.md"):
        docs = process_file(file)
        all_docs.extend(docs)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_docs, f, indent=2)

    print(f"Saved {len(all_docs)} chunks")


if __name__ == "__main__":
    main()