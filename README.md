# Stripe Documentation RAG Assistant

A production-grade AI knowledge assistant built using Retrieval-Augmented Generation (RAG) to answer questions based on Stripe documentation.

---

## Overview

This project is designed to provide accurate, context-aware answers by combining document retrieval with large language models. It leverages both semantic and keyword-based search techniques, followed by reranking and LLM generation, to deliver high-quality responses.

---

## Features

### Hybrid Retrieval
- Semantic search powered by ChromaDB
- Keyword-based retrieval using BM25
- Combines both approaches for improved coverage and relevance

### Reranking
- Uses a cross-encoder trained on MS MARCO
- Improves the quality of retrieved results before passing them to the LLM

### Fast LLM Inference
- Powered by the Groq API
- Supports models such as Mixtral and LLaMA for low-latency responses

### Observability
- Integrated with LangSmith for tracing, debugging, and performance monitoring

### API and UI
- FastAPI backend for handling requests
- Streamlit-based chat interface for user interaction

### Persistent Storage
- Uses a persistent vector database for efficient retrieval

---

## Architecture

```

User → Streamlit UI → FastAPI → Hybrid Retriever → Reranker → LLM → Response

```

---

## Tech Stack

- **Backend:** FastAPI  
- **Frontend:** Streamlit  
- **Vector Database:** ChromaDB  
- **Retrieval:** BM25 + Semantic Search  
- **Reranking:** SentenceTransformers CrossEncoder  
- **LLM:** Groq (Mixtral / LLaMA)  
- **Observability:** LangSmith  
- **Deployment:** Docker, Render, Streamlit Cloud  

---

## Project Structure

```

app/
├── api/        # FastAPI backend
├── ui/         # Streamlit frontend
├── retrieval/  # Hybrid retriever
├── llm/        # LLM integration
├── pipeline.py # Main RAG pipeline

scripts/
├── scraping
├── chunking
├── build_chroma.py

data/
├── processed/
├── chroma_db/

```

---

## Setup

Install dependencies:

```

uv sync

```
---

## Run Locally

### Start the API

```

uvicorn app.api.main:app --reload

```

### Start the UI

```

streamlit run app/ui/app.py

```

---

## Deployment

- **Backend:** Render  
- **Frontend:** Streamlit Cloud  

---

## Key Learnings

- Designing and implementing production-grade RAG systems  
- Combining hybrid retrieval with reranking for better accuracy  
- Building scalable LLM pipelines with observability  
- Deploying full-stack AI applications  

