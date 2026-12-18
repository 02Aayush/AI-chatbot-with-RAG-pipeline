# AGENTS.md

Context and rules for AI coding assistants working in this repo. Read this first, then
`docs/ROADMAP.md` for the plan and `docs/ARCHITECTURE.md` for how the code works.

## What this project is
A medical question-answering chatbot over **The Gale Encyclopedia of Medicine (2nd ed., vol. 1)** PDF,
built with Retrieval-Augmented Generation. It is a **learning project** being grown stage by stage
into an industry-grade RAG system. The owner learns by building: they want to understand *what*
each change does and *why*, not just receive code.

- **Current stage:** Stage 2A done: hybrid retrieval (BM25 + FAISS, RRF) + cross-encoder rerank, Streamlit UI.
- **Next stage:** Stage 2B, conversational RAG + streaming (spec below).
- **RAG type today:** Advanced RAG (retrieval + post-retrieval). No query rewriting, memory, eval or agents yet.

## Repository layout
| Path | Role |
|---|---|
| `rag_core.py` | **All RAG logic** (the only place to change retrieval/LLM/prompt behaviour). Settings at the top, then numbered steps: `load_vectorstore()` → `build_retriever(vs, mode)` → `load_llm(provider)` → `build_rag_chain(retriever, llm)` → `ask(chain, q)` → `format_sources(docs)` |
| `medibot.py` | Streamlit chat UI. Caches vector store / retriever (per mode) / chain (per provider+mode) with `@st.cache_resource`; history in `st.session_state.messages` |
| `connect_memory_with_llm.py` | Terminal chat loop (`main()`), uses `rag_core` only |
| `compare_retrieval.py` | Naive vs advanced retrieval side by side, no LLM call. Seed of Stage 3 eval |
| `create_memory_for_llm.py` | Offline ingestion: `data/*.pdf` → 500/50 char chunks → MiniLM embeddings → `vectorstore/db_faiss` |
| `vectorstore/db_faiss/` | Committed FAISS index (`index.faiss` + pickled `index.pkl`), 7,080 chunks, 384-d |
| `data/` | Source PDF (committed, 12 MB) |
| `docs/` | ARCHITECTURE, RAG_TYPES, STATUS, SETUP, ROADMAP |
| `AI medical agent RAG.drawio` | Original 3-phase architecture diagram (all phases now implemented) |

Front ends never contain RAG logic; they call `rag_core`. Keep it that way (Stage 4 adds FastAPI as another front end).

## Stack and pinned versions
- Python **3.12**, venv at `venv/` (git-ignored). Windows + PowerShell is the dev machine.
- **LangChain 0.3** (`langchain==0.3.27`, `langchain-core==0.3.75`, `langchain-community==0.3.29`).
  **Do not upgrade to LangChain 1.x**: `create_retrieval_chain`, `EnsembleRetriever`, `ContextualCompressionRetriever` live in `langchain.*` here.
- `faiss-cpu`, `sentence-transformers` (`all-MiniLM-L6-v2` embeddings; `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker), `rank-bm25==0.2.2`, `streamlit==1.66.1`.
- LLM providers (`LLM_PROVIDER` in `.env`, or the UI sidebar):
  - `groq` (default): `langchain-groq`, model `openai/gpt-oss-120b`, temperature 0.2, `max_tokens=1024` (it's a reasoning model and spends tokens thinking). `llama-3.3-70b-versatile` returns `model_not_found` on this account.
  - `claude` (paid backup): `langchain-anthropic`, model `claude-opus-5-5`. **Do not pass `temperature`/`top_p`**: current Claude models reject sampling params.
  - `huggingface` (legacy): Mistral-7B via `HuggingFaceEndpoint`; likely broken (HF serverless moved to Inference Providers).
- Pin every new dependency in `requirements.txt` (exact `==` version) and check compatibility with `pip install --dry-run` first.

## Commands (run from repo root with the venv active)
```bash
.\venv\Scripts\Activate.ps1
```
```bash
streamlit run medibot.py
```
```bash
python connect_memory_with_llm.py
```
```bash
python compare_retrieval.py "What does ACE inhibitor do?"
```
```bash
python create_memory_for_llm.py
```
(The last one rebuilds the index; only needed if PDFs, chunking or the embedding model change. If the embedding model changes, the index **must** be rebuilt.)

## Configuration and secrets
- Settings come from `.env` via `python-dotenv` (`LLM_PROVIDER`, `RETRIEVAL_MODE`, `GROQ_API_KEY`, `GROQ_MODEL`, `ANTHROPIC_API_KEY`, `CLAUDE_MODEL`, `HF_TOKEN`). `.env.example` documents them with empty values.
- **Never read out, print, log or commit `.env` or any API key.** `.env` is git-ignored; keep real keys out of `.env.example`.
- Code-level constants (`TOP_K`, `FETCH_K`, model names, paths) live in the settings block at the top of `rag_core.py`.

## Code conventions
- Match the existing style: short module docstring saying how to run the file, `# ---------- step N: ... ----------` section banners, one-line docstrings, short "why" comments on non-obvious lines. Plain functions, no classes needed so far.
- Every script has `main()` + `if __name__ == "__main__":`, except `medibot.py`, which calls `main()` at module level because Streamlit runs it top to bottom.
- `ask()` returns `(answer: str, sources: list[{"file", "page", "snippet"}])`. Front ends depend on that shape.
- Keep the `naive` retrieval mode as the baseline when improving retrieval; new techniques should be switchable so they can be compared.
- Keep the system prompt's grounding rules (answer only from context, otherwise "I don't know based on the encyclopedia.") and the UI medical disclaimer.
- No test suite yet. Verify changes by: AST/syntax check, `compare_retrieval.py`, and a no-cost chain test with `langchain_core.language_models.FakeListChatModel` in place of the real LLM, before spending API credits.

## Git workflow
- `main` is always working. One branch per stage/feature (`feat/<name>`) → push → PR on GitHub → merge → tag on `main`.
- Tags so far: `v0.1-naive-rag`, `v0.2-naive-rag-ui` (PR #1), `v0.3-hybrid-rerank` (PR #2). Next: `v0.4-conversational`.
- Merged feature branches are deleted; each stage stays runnable from its tag (`git checkout v0.2-naive-rag-ui`, or `git checkout -b <name> <tag>` to change it).
- Push single tags by name (`git push origin <tag>`), not `--tags`.
- Commits are authored by the repo owner. **Do not add AI attribution anywhere** (no `Co-Authored-By` trailers, no "generated by" lines in commits, PRs, code or docs).
- Don't commit, push, merge or tag unless the owner asks.

## How to work with the owner
- Explain changes in a learning style: the flow from function call to end result, what each piece does and *why* it's done that way, plus the exact commands and where code goes. Often the owner types the code themselves in VS Code.
- Give each shell command in its own block (PowerShell on Windows).
- Be honest about results: if a change only helps some questions, say so.
- Ask when a decision is genuinely theirs (scope, git actions, paid API use).

## Next task: Stage 2B (conversational RAG + streaming)
Branch `feat/conversational`. Goal: follow-ups like "What causes it?" after a diabetes question should work.
1. In `rag_core.py`, use `create_history_aware_retriever(llm, retriever, contextualize_prompt)`: the LLM rewrites the latest question into a standalone one, using chat history, before retrieval. On the first turn (no history) it passes the question through.
2. Add `MessagesPlaceholder("chat_history")` to the answer prompt; `ask()` takes the history and passes `{"input", "chat_history"}`. Cap history at the last ~6 messages.
3. `medibot.py`: convert `st.session_state.messages` into `HumanMessage`/`AIMessage` objects for the chain; the CLI keeps its own history list.
4. Streaming: stream the `answer` key from `chain.stream(...)` into `st.write_stream`, then show the sources (from the `context` key).
5. Update `docs/` (ROADMAP, STATUS, ARCHITECTURE) and this file's "Current stage".

After that: Stage 3 (golden Q/A set, hit-rate@k/MRR for retrieval, RAGAS/LLM-judge for answers), then Stage 2C (chunking/embeddings, measured), Stage 4 (FastAPI, Qdrant, Docker, CI), Stage 5 (LangGraph agentic/corrective RAG, guardrails, deploy). Details in `docs/ROADMAP.md`.

## Known gaps / gotchas
- BM25 is built in memory from FAISS's internal `vectorstore.docstore._dict` at startup (fine at 7k chunks; replace when moving to a real vector DB).
- `allow_dangerous_deserialization=True` is required to load `index.pkl`; it's safe only because the index is self-built.
- The PDF is volume 1 only; many diseases (e.g. Tay-Sachs) aren't in the index, so "I don't know" is the correct answer for them.
- First run downloads MiniLM and the cross-encoder (~90 MB each). Windows symlink and `hf_xet` warnings are harmless.
