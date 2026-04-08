from fastapi import FastAPI
from pydantic import BaseModel
from app.pipeline import RAGPipeline

# ------------------------
# Initialize App
# ------------------------
app = FastAPI(title="Stripe RAG API")

# Load pipeline once (IMPORTANT)
pipeline = RAGPipeline()


# ------------------------
# Request Schema
# ------------------------
class QueryRequest(BaseModel):
    query: str


# ------------------------
# Health Check
# ------------------------
@app.get("/")
def root():
    return {"message": "Stripe RAG API is running 🚀"}


# ------------------------
# Query Endpoint
# ------------------------
@app.post("/query")
def query_rag(request: QueryRequest):
    result = pipeline.query(request.query)

    return {
        "query": request.query,
        "answer": result["answer"],
        "latency": result["latency"],
        "sources": [
            {
                "text": doc["text"][:200],  # short preview
                "metadata": doc.get("metadata", {})
            }
            for doc in result["sources"]
        ]
    }