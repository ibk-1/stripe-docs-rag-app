import json
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_PATH = "data/processed/chunks.json"
PERSIST_DIR = "data/chroma_db"

def main():
    print("Loading documents...")
    with open(DATA_PATH, "r") as f:
        docs = json.load(f)

    texts = [d["text"] for d in docs]
    metadatas = [
        {
            "source": d.get("source", ""),
            "file": d.get("file", ""),
            "chunk_id": d.get("chunk_id", 0),
            "title": d.get("title", "")
        }
        for d in docs
    ]

    print("Loading embedding model...")
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    print("Building Chroma DB...")
    db = Chroma.from_texts(
        texts=texts,
        embedding=embedding,
        metadatas=metadatas,
        persist_directory=PERSIST_DIR
    )

    print("✅ Chroma DB created and persisted automatically!")

if __name__ == "__main__":
    main()