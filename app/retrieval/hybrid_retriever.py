import json
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# ------------------------
# Load Documents (for BM25 only)
# ------------------------
def load_documents(path="data/processed/chunks.json"):
    with open(path, "r") as f:
        return json.load(f)


# ------------------------
# RERANKER
# ------------------------
class Reranker:
    def __init__(self):
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query, docs, top_k=5):
        pairs = [(query, doc["text"]) for doc in docs]

        scores = self.model.predict(pairs)

        scored_docs = list(zip(docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in scored_docs[:top_k]]


# ------------------------
# CHROMA VECTOR STORE
# ------------------------
class VectorStore:
    def __init__(self):
        embedding = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        self.db = Chroma(
            persist_directory="data/chroma_db",
            embedding_function=embedding
        )

    def search(self, query, k=5):
        results = self.db.similarity_search(query, k=k)

        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in results
        ]


# ------------------------
# BM25 RETRIEVER
# ------------------------
class BM25Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.tokenized = [doc["text"].split() for doc in docs]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query, k=5):
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        return [self.docs[i] for i in top_indices]


# ------------------------
# HYBRID RETRIEVER
# ------------------------
class HybridRetriever:
    def __init__(self, docs):
        self.vector_store = VectorStore()
        self.bm25 = BM25Retriever(docs)
        self.reranker = Reranker()

    def search(self, query, k=5):
        #  Semantic search (Chroma)
        vec_results = self.vector_store.search(query, k)

        #  Keyword search (BM25)
        bm25_results = self.bm25.search(query, k)

        #  Combine
        combined = vec_results + bm25_results

        #  Deduplicate
        seen = set()
        unique = []
        for doc in combined:
            if doc["text"] not in seen:
                unique.append(doc)
                seen.add(doc["text"])

        #  Rerank
        reranked = self.reranker.rerank(query, unique, top_k=k)

        return reranked


# ------------------------
# TEST
# ------------------------
if __name__ == "__main__":
    docs = load_documents()
    retriever = HybridRetriever(docs)

    query = "How do I create a payment link?"
    results = retriever.search(query)

    for i, res in enumerate(results):
        print(f"\nResult {i+1}:")
        print(res["text"][:500])
        print("-" * 50)