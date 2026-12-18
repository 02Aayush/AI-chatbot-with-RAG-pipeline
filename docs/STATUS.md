# Project status vs. the draw.io architecture

Source of truth: `AI medical agent RAG.drawio` ("Technical Architecture", 3 phases).
Open it at <https://app.diagrams.net> → *Open from device*.

**Current stage:** Stage 2A done (hybrid search + reranker). Next: Stage 2B (conversational RAG + streaming).
See [ROADMAP.md](ROADMAP.md).

```mermaid
flowchart LR
    subgraph P1["Phase 1 · Ingestion ✅"]
        A[Raw PDF] --> B[Extracted data] --> C[Chunks 1..n] --> D[Embeddings 1..n] --> E[(Knowledge base<br/>FAISS)]
    end
    subgraph P2["Phase 2 · Retrieval + LLM ✅"]
        F[Question] --> G[BM25 + semantic search] --> E
        E --> H["Ranked results ✅<br/>RRF + cross-encoder rerank"] --> I[LLM<br/>Groq / Claude]
    end
    subgraph P3["Phase 3 · Streamlit chat UI ✅"]
        J[User types question] --> F
        I --> K[Answer + sources in chat]
    end
    style P1 fill:#d5f5e3,stroke:#27ae60
    style P2 fill:#d5f5e3,stroke:#27ae60
    style P3 fill:#d5f5e3,stroke:#27ae60
```

## Phase checklist

| Phase | Diagram element | Status | Where in code |
|---|---|---|---|
| 1 | Raw PDF files | ✅ | `data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf` |
| 1 | Knowledge source (extracted data) | ✅ | `load_pdf_files()` — `create_memory_for_llm.py` |
| 1 | Chunks of text | ✅ | `create_chunks()` (500 / 50) |
| 1 | Embeddings (HuggingFace logo) | ✅ | `get_embedding_model()` — MiniLM-L6-v2 |
| 1 | Knowledge base / Vector store FAISS | ✅ | `vectorstore/db_faiss/` (committed) |
| 2 | Question embedding + semantic search | ✅ | `build_retriever()` in `rag_core.py` (FAISS) |
| 2 | Keyword search (beyond the diagram) | ✅ | BM25 in `build_retriever()` |
| 2 | Ranked results (rank icon) | ✅ | RRF fusion + cross-encoder rerank, top 3 |
| 2 | LLM (LangChain logo) | ✅ | `load_llm()` — Groq (default) / Claude / HF |
| 3 | Streamlit UI ("what is neural network → Answer") | ✅ | `medibot.py` |

**Overall:** the whole drawn architecture is implemented. Everything from here goes beyond the diagram.

## Gaps (what's still missing)

### Functional
- ❌ Follow-up questions don't work: history is shown in the UI but not sent to the retriever/LLM (Stage 2B).
- ❌ No streaming: the answer appears all at once after a spinner (Stage 2B).
- ⚠️ The HF Mistral provider likely fails (HF serverless → Inference Providers). Use Groq/Claude.
- ⚠️ The source is volume 1 of the encyclopedia (≈ A–D topics); many diseases simply aren't in the index.

### Retrieval quality
- 500-character chunks cut definitions away from their headings/context.
- General-purpose MiniLM embeddings, not medical-specific.
- No query rewriting; PDF page headers/footers and hyphenation aren't cleaned.

### Quality assurance
- No evaluation set or metrics yet, so "advanced is better" is based on a few manual checks (Stage 3).
- No tracing/observability (LangSmith, Langfuse).

### Engineering
- No logging, tests, type hints, or CI.
- No API layer (FastAPI) → can't be used by a frontend or other services.
- No Docker / deployment config.
- BM25 reads FAISS's internal `docstore._dict` and is rebuilt in memory at startup (fine at 7k chunks, not at scale).
- PDF (12 MB) and FAISS index (15 MB) committed to git; pickle loading is unsafe for untrusted files.

### Domain (medical)
- A disclaimer exists, but no safety policy: no special handling for emergencies or dosage questions.
- No guardrails against prompt injection or off-topic use.
- Source is a 2nd-edition encyclopedia — dated medical info; no freshness strategy.
