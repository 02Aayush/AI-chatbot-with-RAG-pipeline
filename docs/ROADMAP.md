# Roadmap — from learning project to industry-grade RAG

Each stage builds on the previous one and teaches a distinct skill. Workflow: one feature per
branch → PR into `main` → merge → tag. Once Stage 3 exists, put the eval scores in every PR.

```mermaid
flowchart LR
    S0[v0.1<br/>Naive RAG CLI] --> S1[Stage 1 ✅<br/>Streamlit chat<br/>v0.2]
    S1 --> S2A[Stage 2A ✅<br/>Hybrid + rerank<br/>v0.3]
    S2A --> S2B[Stage 2B<br/>Conversational<br/>+ streaming]
    S2B --> S3[Stage 3<br/>Evaluation &<br/>observability]
    S3 --> S2C[Stage 2C<br/>Chunking &<br/>embeddings]
    S2C --> S4[Stage 4<br/>Production<br/>engineering]
    S4 --> S5[Stage 5<br/>Agentic, secure,<br/>deployed]
```

| Tag | Stage | Branch | Status |
|---|---|---|---|
| `v0.1-naive-rag` | Naive RAG (CLI), Groq/Claude switch, docs | — | ✅ done |
| `v0.2-naive-rag-ui` | Stage 1: Streamlit UI, `rag_core.py` refactor, citations | `feat/streamlit-ui` (PR #1, deleted) | ✅ done |
| `v0.3-hybrid-rerank` | Stage 2A: BM25 + FAISS hybrid, cross-encoder rerank | `feat/hybrid-rerank` (PR #2, deleted) | ✅ done |
| `v0.4-conversational` | Stage 2B: follow-up questions, streaming | `feat/conversational` | ⏭️ next |
| `v0.5-eval` | Stage 3: golden set + metrics | `feat/eval` | planned |

Run any earlier stage from its tag: `git checkout v0.2-naive-rag-ui` (look/run only), then
`git checkout main` to come back. To change old code, branch from the tag: `git checkout -b <name> <tag>`.

## Stage 1 — Finish the drawn architecture (Phase 3) ✅
*Skill: building a usable LLM app.*
- ✅ `medibot.py` Streamlit chat (`st.chat_input`, `st.chat_message`, `st.session_state` history).
- ✅ Vector store and chains cached with `@st.cache_resource`.
- ✅ Clean citations ("file, p. 412" plus a snippet) instead of raw `Document` objects.
- ✅ Sidebar provider switch (Groq ↔ Claude ↔ HF), Clear chat button.
- ✅ Medical disclaimer.
- ✅ Shared logic moved to `rag_core.py`; the CLI became an interactive loop with `main()`.
- ✅ Deprecated `RetrievalQA` replaced with `create_retrieval_chain` + `create_stuff_documents_chain`.
- ⏸️ Moved later: a top-k slider (comes with eval, so changes can be measured).

## Stage 2 — Advanced RAG
*Skill: retrieval quality.* Split into small parts so each is one branch/PR.

### 2A — Hybrid search + reranking ✅
- ✅ BM25 keyword retriever (`rank-bm25`) over the same chunks FAISS holds, with a lowercase word tokenizer.
- ✅ `EnsembleRetriever` fuses BM25 + FAISS with Reciprocal Rank Fusion (10 candidates each).
- ✅ Cross-encoder reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` keeps the best 3. This is the draw.io "Ranked Results" box done properly.
- ✅ `naive` / `advanced` toggle (`RETRIEVAL_MODE` in `.env`, selectbox in the UI) so the baseline stays comparable.
- ✅ `compare_retrieval.py`: side-by-side retrieval check with no LLM cost.
- Finding: clearly better on exact terms (drug names, abbreviations), about the same on easy questions, roughly +0.3 s per query. Needs Stage 3 to prove it.

### 2B — Conversational RAG + streaming ⏭️ next
- History-aware retriever (`create_history_aware_retriever`): the LLM rewrites a follow-up ("what causes it?") into a standalone question before retrieval.
- Pass recent chat history to the answer prompt (`MessagesPlaceholder`), capped at the last N turns.
- Stream tokens to the UI (`chain.stream` + `st.write_stream`).

### 2C — Chunking & embeddings (after Stage 3, so it's measured)
- Chunking: token-based, larger (≈800–1000 tokens) with overlap, or parent-child chunks; strip page headers/footers and fix hyphenation.
- Better embeddings: `BAAI/bge-small-en-v1.5` or a biomedical model. Requires rebuilding the FAISS index.
- Optional: query rewriting / multi-query / HyDE, a stronger reranker (`BAAI/bge-reranker-base`).

## Stage 3 — Measure everything
*Skill: evals — what separates demos from products.*
- Golden dataset: 50–100 Q/A pairs with expected source pages (hand-written + LLM-generated, human-checked). Include questions *not* in the book (expected: "I don't know").
- Retrieval metrics first (cheap, no LLM): hit-rate@k and MRR, naive vs advanced. Grow `compare_retrieval.py` into this.
- Answer metrics with **RAGAS** or an LLM-as-judge: faithfulness, answer relevancy, context precision/recall; plus latency and cost per query.
- Tracing: LangSmith or Langfuse to inspect every prompt/retrieval.
- A single command (`python -m eval.run`) that CI runs on every PR.

## Stage 4 — Production engineering
*Skill: software architecture & ops.*
```
app/
  config.py        # pydantic-settings (env-driven)
  ingest/          # loaders, cleaners, chunkers, indexing job
  retrieval/       # retrievers, reranker
  llm/             # provider factory (groq/claude), prompts
  api/             # FastAPI: POST /chat (streaming), POST /documents, GET /health
  ui/              # Streamlit or React frontend
tests/
eval/
```
- Persistent vector DB: **Qdrant** / pgvector / Chroma (replaces pickled FAISS and the `docstore._dict` access BM25 uses; supports filters, updates, native hybrid search).
- Document upload + background ingestion (dedupe by hash, incremental indexing).
- Docker + docker-compose (api, ui, vectordb); GitHub Actions: lint (ruff), type-check, tests, eval.
- Structured logging, error handling, retries/timeouts, rate limiting, response caching.
- Move data & index out of git (DVC, object storage, or regenerate in CI).

## Stage 5 — Industry-level capabilities
*Skill: agents, safety, deployment.*
- **Corrective / Agentic RAG with LangGraph:** route → retrieve → grade docs → (rewrite | web search fallback) → generate → check groundedness.
- Multi-document, multi-tenant: auth (JWT/OAuth), per-user collections, metadata filters.
- Guardrails: PII redaction, prompt-injection defence, medical safety policy (emergencies → "seek care", no dosing advice), output validation.
- Cost/latency dashboards, user feedback (👍/👎) feeding back into the eval set.
- Deploy: Render / Fly.io / AWS (ECS) / GCP Cloud Run; secrets manager; HTTPS.
- Optional: GraphRAG (disease–symptom–drug graph), multimodal (tables/figures), fine-tuned embeddings.

## Portfolio tips
- A great README with an architecture diagram, demo GIF, and eval results table (before/after each stage).
- Write short ADRs ("why Qdrant over FAISS"). Interviewers love seeing trade-off reasoning.
- Small, frequent commits with meaningful messages; paste evidence (e.g. `compare_retrieval.py` output) into PRs.
