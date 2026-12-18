# BCT Regulatory Assistant — Agentic RAG for Tunisian Central Bank Regulation

> A question-answering assistant over the foreign-exchange regulation of the **Banque Centrale de Tunisie (BCT)**: it retrieves the exact articles, circulars and notices that answer a question, cites them, and checks its own answer for hallucinations before replying.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agentic%20pipeline-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F61)
![HuggingFace](https://img.shields.io/badge/BGE--M3-embeddings-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-web%20UI-61DAFB?logo=react&logoColor=black)
![CI](https://github.com/eya-dl/bct_reglementation/actions/workflows/ci.yml/badge.svg)

![Chat interface](docs/chat_interface.png)

## Why this project

Bank staff answering regulatory questions have to search a ~60-document corpus (laws, decrees, circulars and *avis de change* from 1975 to 2024) where one rule often refers to another. A generic chatbot invents article numbers; this assistant only answers from retrieved text and shows its sources.

## Highlights

- **~90 % accuracy** on an internal benchmark of 80 regulatory questions (simple and multi-part).
- **Hybrid retrieval**: BM25 + dense embeddings (BAAI/bge-m3) fused with Reciprocal Rank Fusion, then re-ranked by a cross-encoder (bge-reranker-v2-m3).
- **Structure-aware chunking** that follows the legal hierarchy *Partie › Titre › Chapitre › Article* — 2,088 chunks, each carrying its breadcrumb and article reference.
- **Agentic control flow** with LangGraph: intent routing, query decomposition for multi-part questions, query rewriting, cross-reference resolution, hallucination and relevance grading with retries.
- **Resilient LLM layer**: cloud (OpenRouter, key rotation and model fallback) or fully local (Ollama / vLLM, no question leaves the premises), switched with one setting.
- **User memory**: accounts with hashed passwords, a profile that adapts the answers, conversation history, and a cache that serves already-validated answers without any LLM call.
- **Two front-ends over one facade**: a Streamlit app, and a **React** app talking to a **FastAPI** REST API (signed session tokens, per-user isolation, rate limit), both calling `ask_bct()`.
- **Tested and shipped**: 133 pytest tests (graph, routers, retrieval, memory, API) and vitest tests, run by a **GitHub Actions** pipeline that also builds the Docker images.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> C[Contextualize<br/>chat history]
    C --> K{Answer cache}
    K -->|hit| F
    K -->|miss| I{Intent router}
    I -->|greeting| S[Salutation]
    I -->|out of scope| H[Polite refusal]
    I -->|general notion| G[General answer]
    I -->|regulatory| D[Decompose<br/>multi-part question]
    D --> R[Rewrite query]
    R --> HR[Hybrid retriever<br/>BM25 + BGE-M3 + RRF<br/>+ cross-encoder]
    HR --> X[Cross-reference agent<br/>fetch cited articles]
    X --> GEN[Answer generator]
    GEN --> HG{Hallucination<br/>grader}
    HG -->|not grounded| GEN
    HG -->|grounded| AG{Answer<br/>grader}
    AG -->|not useful| R
    AG -->|useful| SUB[Store sub-answer]
    SUB -->|more sub-questions| R
    SUB --> F[Final answer<br/>+ sources]
```

![Layered architecture](docs/architecture.png)

**Ingestion**: PDFs are parsed with Docling (OCR for scanned pages), cleaned, split along the legal hierarchy, embedded and stored in ChromaDB with metadata (`source`, `theme`, `article_ref`, `chunk_type`…).

## Tech stack

| Layer | Tools |
|---|---|
| Orchestration | LangGraph, LangChain |
| Retrieval | ChromaDB, rank-bm25, sentence-transformers (BGE-M3), BGE reranker |
| Parsing | Docling, RapidOCR, pdfplumber |
| LLM | OpenRouter (cloud) or Ollama / vLLM (local, OpenAI-compatible); Qwen3 4B by default |
| Memory | SQLite (accounts, profiles, conversations, answer cache) |
| API | FastAPI, Pydantic, Uvicorn |
| UI | React 19 + Vite (served by nginx), or Streamlit |
| Quality & delivery | pytest, vitest, pyflakes, Docker Compose, GitHub Actions (CI + images on GHCR) |

## Project structure

```
config.py        models, paths, retrieval parameters
state.py         LangGraph state definition
retriever.py     hybrid retrieval (BM25 + dense + RRF + rerank)
decomposer.py    multi-part question detection and splitting
nodes.py         graph nodes (router, rewriter, retriever, graders, generator)
routers.py       conditional edges
evaluators.py    hallucination and answer graders (chain-of-thought JSON, fail-safe)
graph.py         graph assembly
pipeline.py      single entry point: ask_bct(question, history, user_profile)
tools.py         LLM clients, key rotation, provider fallback
memory.py        accounts, profiles, conversations, answer cache (SQLite)
telemetry.py     per-question metrics: LLM calls, tokens, time per step
eval/            43-question evaluation set and measurement script
ollama/          Modelfiles for the local models
LOTPDF.py · test_docling.py · clean.py · chunk.py · emedding.py · BM25.py   ingestion pipeline
streamlit.py     chat interface (Streamlit)
api.py           REST API (FastAPI) used by the React app
frontend/        React app (Vite): login, profile, conversations, chat with sources; nginx config
tests/           pytest suite (no LLM, no model: test doubles)
.github/workflows/ci.yml   CI: lint + tests, front-end tests + build, Docker images
VERSION1/        first, non-agentic RAG prototype (kept for comparison)
```

## Getting started

```bash
git clone https://github.com/eya-dl/bct_reglementation.git
cd bct_reglementation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# API keys (never committed)
cp .env.example .env    # LLM_PROVIDER=local (Ollama) or openrouter + OPENROUTER_API_KEY

# Build the index (once)
python LOTPDF.py         # split the source PDF into 40-page parts -> pdf_chunks/
python test_docling.py   # parse each part to Markdown with Docling (+ OCR)
python clean.py          # clean the Markdown
python emedding.py       # hierarchical chunking + BGE-M3 embeddings -> ChromaDB
python BM25.py           # build the BM25 index

streamlit run streamlit.py
```

React + FastAPI instead of Streamlit:

```bash
uvicorn api:app --port 8000          # API, interactive docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev   # http://localhost:5173 (proxies /api to :8000)
```

With Docker: `docker compose up -d bct-api bct-web`, then http://localhost:8080 (see [DOCKER.md](DOCKER.md)).

Programmatic use:

```python
from pipeline import ask_bct
result = ask_bct("Quelles sont les conditions d'ouverture d'un compte en devises ?", [])
print(result["final_answer"])
for s in result["sources"]:
    print(s["type"], s["number"], s["article"])
```

## Evaluation

- Benchmark of 80 questions written from the official *Recueil de la Réglementation des Changes* (Oct. 2024), each with its expected source: **~90–92 % correct answers**.
- Failure analysis drove most improvements: lost hierarchy context during parsing (157 → 81 unlabelled chunks), silent truncation of embeddings, permissive hallucination grader, duplicate sources after rank fusion.
- A RAGAS evaluation (faithfulness, answer relevancy, context precision/recall) on a 110-question set is in progress.
- New measurement set of 43 questions with the local Qwen3 4B model (Dec. 2026, pending expert validation):
  right source cited 95 %, key facts present 88 %, median latency 26.5 s. Details in
  [eval/README.md](eval/README.md).

## Roadmap

- [ ] Finish the RAGAS evaluation and publish the scores
- [ ] Deduplicate chunks after RRF fusion before re-ranking
- [x] Docker image for on-premise deployment ([DOCKER.md](DOCKER.md))
- [x] Local LLM hosting, user memory and answer cache
- [x] REST API (FastAPI) and React front-end
- [x] CI pipeline (GitHub Actions): tests, front-end build, Docker images
- [ ] Streaming answers (server-sent events) in the API
- [ ] Expert validation of the 43-question evaluation set

Detailed guide in French (installation, local LLM, memory, security, measurement): [docs/GUIDE.md](docs/GUIDE.md).

## Author

**Eya Dhambri** — AI engineering student at ENSI (Tunisia) · [LinkedIn](https://www.linkedin.com/in/eya-dhambri) · eya.dhambri@ensi-uma.tn
