# AI Medical Chatbot with RAG

A chatbot that answers medical questions from **The Gale Encyclopedia of Medicine** PDF using
Retrieval-Augmented Generation: it finds the most relevant passages in the PDF and has an LLM
answer *only* from them, with page citations.

**Stack:** LangChain 0.3 · FAISS + BM25 hybrid search · cross-encoder reranker · sentence-transformers (all-MiniLM-L6-v2) · Streamlit · Groq `openai/gpt-oss-120b` (default) / Claude (backup) / HF Mistral (legacy)

```mermaid
flowchart LR
    PDF[/PDF/] --> CH[Chunks] --> EM[Embeddings] --> DB[(FAISS)]
    Q[Question] --> BM[BM25] & VS[FAISS search]
    DB --> VS
    BM & VS --> RRF[RRF fusion] --> RR[Cross-encoder rerank] --> TOP[Top-3 chunks] --> LLM[LLM] --> A[Answer + citations]
```

## Quick start
```bash
python -m venv venv
```
```bash
.\venv\Scripts\Activate.ps1
```
```bash
pip install -r requirements.txt
```
```bash
Copy-Item .env.example .env
```
Add `GROQ_API_KEY` (and optionally `ANTHROPIC_API_KEY`) to `.env`, then start the chat UI:
```bash
streamlit run medibot.py
```
or the terminal version:
```bash
python connect_memory_with_llm.py
```
Switch LLM and retrieval mode in the UI sidebar, or with `LLM_PROVIDER` / `RETRIEVAL_MODE` in `.env`.
Full walkthrough: [docs/SETUP.md](docs/SETUP.md).

## Files
| File | Purpose |
|---|---|
| `rag_core.py` | Shared RAG logic: load index, build retriever (naive/advanced), load LLM, build chain, ask, format citations |
| `medibot.py` | Streamlit chat UI |
| `connect_memory_with_llm.py` | Terminal chat loop |
| `compare_retrieval.py` | Naive vs advanced retrieval side by side (no LLM cost) |
| `create_memory_for_llm.py` | Offline ingestion: PDF → chunks → embeddings → `vectorstore/db_faiss` |
| `AI medical agent RAG.drawio` | Architecture diagram (open in app.diagrams.net) |
| `data/` | Source PDF |
| `AGENTS.md` | Context and conventions for AI coding assistants |

## Docs
- [Architecture](docs/ARCHITECTURE.md): how it works, with diagrams
- [Types of RAG](docs/RAG_TYPES.md): where this project sits
- [Status vs. draw.io](docs/STATUS.md): done, partial, missing, and the gaps
- [Setup](docs/SETUP.md): step-by-step, with the reason for each step
- [Roadmap](docs/ROADMAP.md): stages, tags and next steps toward an industry-level project

> ⚠️ Educational project. Not medical advice.
