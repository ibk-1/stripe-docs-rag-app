# Stripe Docs RAG Assistant

Ask questions about the Stripe documentation and get answers grounded in the retrieved doc passages.

Built to explore what makes retrieval-augmented generation reliable on real technical documentation: combining keyword and semantic search, reranking the candidates, and tracing every step.

## How it works

```
Stripe docs ─► scrape ─► clean & chunk ─► ChromaDB (embeddings) + BM25 index
                                                   │
User ─► Streamlit UI ─► FastAPI ─► hybrid retrieval (BM25 + vector, top-5 each, deduplicated)
                                     ─► cross-encoder reranking (top-5)
                                     ─► LLM answer from the reranked context
```

| Step | Choice |
|---|---|
| Chunking | Recursive splitter, 3,000 characters with 200 overlap (`scripts/process_docs.py`) |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers), stored in ChromaDB |
| Keyword search | BM25 (`rank_bm25`) over the same chunks |
| Reranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Generation | Llama 3.1 8B Instant via Groq |
| Tracing | LangSmith |
| Serving | FastAPI backend, Streamlit chat UI, Dockerfile for the API |

**Why hybrid search?** API docs are full of exact identifiers (`payment_intent`, `idempotency_key`, error codes) that embeddings often miss and BM25 finds immediately, while natural-language questions need semantic search. Reranking the union with a cross-encoder keeps the context the LLM sees short and relevant.

## Run locally

```bash
uv sync
echo "GROQ_API_KEY=..." > .env          # LangSmith keys optional, for tracing

# build the index
python scripts/scrape_stripe_docs.py
python scripts/process_docs.py
python scripts/build_chroma.py

# start API and UI
uvicorn app.api.main:app --reload
streamlit run app/ui/app.py
```

Or run the API with Docker: `docker build -t stripe-rag . && docker run -p 8000:8000 --env-file .env stripe-rag`

## Project structure

```
app/
  api/          FastAPI backend
  ui/           Streamlit chat interface
  retrieval/    BM25, vector store, hybrid retriever, reranker
  llm/          LLM generation
  observability/ logging
  pipeline.py   end-to-end RAG pipeline
scripts/        scraping, chunking, index building
```

## Next steps

- Evaluation set of real Stripe questions to measure retrieval hit rate and answer faithfulness for vector-only vs. hybrid vs. hybrid + reranking
- Smaller, structure-aware chunks (by heading) and a comparison against the current fixed-size chunking
