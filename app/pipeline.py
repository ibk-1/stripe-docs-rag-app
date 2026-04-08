import time
from app.retrieval.hybrid_retriever import HybridRetriever, load_documents
from app.llm.generator import LLMGenerator
from app.observability.logger import setup_logger

logger = setup_logger()

class RAGPipeline:
    def __init__(self):
        docs = load_documents()
        self.retriever = HybridRetriever(docs)
        self.llm = LLMGenerator()

    def query(self, user_query):
        start_time = time.time()

        logger.info(f"Query received: {user_query}")

        # Retrieval
        retrieved_docs = self.retriever.search(user_query, k=5)
        logger.info(f"Retrieved {len(retrieved_docs)} documents")

        # LLM
        answer = self.llm.generate(user_query, retrieved_docs)

        end_time = time.time()
        latency = end_time - start_time

        logger.info(f"Response generated in {latency:.2f}s")

        return {
            "answer": answer,
            "sources": retrieved_docs,
            "latency": latency
        }
        
if __name__ == "__main__":
    pipeline = RAGPipeline()
    result = pipeline.query("How do I accept payments using Stripe?")
    print(result["answer"])