# Architecture — AI Medical Chatbot (RAG)

## 1. What this project is

A question-answering chatbot over **The Gale Encyclopedia of Medicine (2nd ed.)** PDF.
Instead of letting an LLM answer from its own memory (which can hallucinate), the app first
**retrieves** the most relevant passages from the PDF and then asks the LLM to **generate** an
answer *only* from those passages. That's **R**etrieval-**A**ugmented **G**eneration.

The code matches two very different moments in time:

| File | When it runs | What it does |
|---|---|---|
| `create_memory_for_llm.py` | **Once (offline)**, or whenever PDFs change | PDF → text chunks → vectors → saved FAISS index |
| `rag_core.py` | **Every question (online)** — imported by the front ends | question → hybrid search + rerank → LLM answers from the top chunks → citations |
| `medibot.py` / `connect_memory_with_llm.py` | Front ends | Streamlit chat UI / terminal loop. Both only call `rag_core` |

```
                 ┌──────────────────────────────┐
                 │  rag_core.py  (the brain)    │
                 │  load_vectorstore()          │
                 │  build_retriever(mode)       │
                 │  load_llm(provider)          │
                 │  build_rag_chain(retr, llm)  │
                 │  ask() → format_sources()    │
                 └──────────┬───────────────────┘
          ┌─────────────────┼──────────────────────┐
 connect_memory_with_llm.py  medibot.py      compare_retrieval.py
 (terminal loop)             (Streamlit UI)  (retrieval only, no LLM)
```

> Analogy: the first script builds a library index card system; the second is the librarian who
> looks up the right cards and then summarises them for you.

## 2. System context

```mermaid
flowchart LR
    U([User]) -- question --> APP[RAG Chatbot<br/>medibot.py / CLI → rag_core.py]
    APP -- top-3 passages + question --> LLM[(LLM API<br/>Groq gpt-oss-120b / Claude / HF Mistral)]
    LLM -- grounded answer --> APP
    APP -- answer + citations --> U
    APP <-- similarity search + BM25 --> VS[(FAISS index + docstore<br/>vectorstore/db_faiss)]
    PDF[/"Gale Encyclopedia PDF<br/>data folder"/] -- offline ingestion<br/>create_memory_for_llm.py --> VS
    EMB[[all-MiniLM-L6-v2<br/>local embedding model]] -.used by.- APP
    EMB -.used by.- VS
    CE[[ms-marco-MiniLM-L-6-v2<br/>local cross-encoder]] -.reranks for.- APP
```

## 3. Phase 1 — Ingestion pipeline (`create_memory_for_llm.py`)

```mermaid
flowchart LR
    A[/data/*.pdf/] -->|DirectoryLoader + PyPDFLoader| B[Documents<br/>1 per page<br/>+ metadata: source, page]
    B -->|RecursiveCharacterTextSplitter<br/>chunk_size=500, overlap=50| C[Text chunks<br/>~7,000]
    C -->|HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2| D[384-dim vectors]
    D -->|FAISS.from_documents| E[(FAISS index)]
    E -->|save_local| F[/vectorstore/db_faiss<br/>index.faiss + index.pkl/]
```

| Step | Code | Why it's done this way |
|---|---|---|
| **Load** | `DirectoryLoader(data, glob='*.pdf', loader_cls=PyPDFLoader)` | Each PDF page becomes a `Document` with `page_content` and `metadata` (`source`, `page`). Metadata is what lets you cite sources later. |
| **Chunk** | `RecursiveCharacterTextSplitter(500, 50)` | LLMs and embedding models work best on small, focused passages. "Recursive" tries to split on paragraphs → lines → sentences → words, so it rarely cuts mid-sentence. **Overlap 50** keeps a bit of shared context so a fact on a boundary isn't lost. 500 *characters* ≈ 100–120 tokens — small, which makes matches precise but can strip context (see gaps). |
| **Embed** | `sentence-transformers/all-MiniLM-L6-v2` | Turns text into a 384-number vector where *similar meaning ⇒ nearby vectors*. Runs locally on CPU, free, ~90 MB, fast. Trade-off: general-purpose, not medical-specific. |
| **Store** | `FAISS.from_documents(...).save_local(...)` | FAISS (Facebook AI Similarity Search) is an in-memory vector index library. `index.faiss` holds the vectors; `index.pkl` holds the chunk text + metadata (a pickled docstore). |

## 4. Phase 2 — Query pipeline (`rag_core.py`)

```mermaid
sequenceDiagram
    autonumber
    actor U as User (Streamlit / terminal)
    participant A as ask()
    participant B as BM25 (keywords)
    participant F as FAISS (MiniLM vectors)
    participant R as RRF + cross-encoder
    participant P as Prompt
    participant L as LLM (Groq / Claude)

    U->>A: "What does ACE inhibitor do?"
    par fetch 10 candidates each
        A->>B: tokenize → BM25 scores
        B-->>R: top 10 by keyword
    and
        A->>F: embed question → nearest vectors
        F-->>R: top 10 by meaning
    end
    R->>R: Reciprocal Rank Fusion (merge + dedupe)
    R->>R: score each (question, chunk) pair, keep top 3
    R-->>P: {context} = 3 chunks, {input} = question
    P->>L: system rules + context + question
    L-->>A: answer text
    A-->>U: answer + format_sources() → "file, p. 286" + snippet
```

| Step | Code | Why |
|---|---|---|
| **Load index** | `load_vectorstore()` → `FAISS.load_local(..., allow_dangerous_deserialization=True)` | Must use the **same embedding model** that built the index. The flag is needed because `index.pkl` is a Python pickle — safe only because *you* created it. |
| **Retriever (naive)** | `build_retriever(vs, "naive")` → `as_retriever(k=3)` | Baseline: 3 chunks with the smallest vector distance. Kept for comparison. |
| **Retriever (advanced)** | `build_retriever(vs, "advanced")` | **BM25** (`rank-bm25`, lowercase word tokens) catches exact terms like drug names; **FAISS** catches meaning. `EnsembleRetriever` merges both top-10 lists with **Reciprocal Rank Fusion** (uses rank positions, because BM25 scores and vector distances are on different scales). A **cross-encoder** (`ms-marco-MiniLM-L-6-v2`) reads question + chunk together and keeps the best 3. Fast models shortlist, the accurate model decides. |
| **Prompt** | `SYSTEM_PROMPT` in a `ChatPromptTemplate` (system + human) | Grounding: answer only from context, otherwise "I don't know based on the encyclopedia". Main anti-hallucination control. |
| **Chain** | `create_stuff_documents_chain` + `create_retrieval_chain` | "Stuff" = paste the 3 chunks into one prompt. The chain accepts *any* retriever, so retrieval upgrades don't touch the answer side. |
| **LLM** | `load_llm(provider)` | **Groq** `openai/gpt-oss-120b` (default, free tier, temperature 0.2, 1024 tokens because it reasons first), **Claude** `claude-opus-5-5` (paid backup, no sampling params), legacy **HF** Mistral-7B. |
| **Output** | `ask()` → `format_sources()` | Returns `(answer, [{file, page, snippet}])`. `page` uses `page_label` (the printed page number). |
| **UI** | `medibot.py` | Streamlit reruns the script on every interaction: `@st.cache_resource` keeps the vector store, retriever (per mode) and chain (per provider + mode) alive; `st.session_state.messages` keeps the chat history. |

## 5. Component / tech-stack map

```mermaid
flowchart TB
    subgraph Orchestration["LangChain 0.3 (orchestration)"]
        L1[document_loaders] --> L2[text_splitter] --> L3[vectorstores.FAISS]
        L3 --> L4[EnsembleRetriever<br/>BM25 + FAISS]
        L4 --> L5[ContextualCompressionRetriever<br/>CrossEncoderReranker]
        L5 --> L6[create_retrieval_chain]
    end
    subgraph Models
        M1[sentence-transformers<br/>MiniLM-L6-v2 · local CPU]
        M3[cross-encoder<br/>ms-marco-MiniLM-L-6-v2 · local CPU]
        M2[LLM via API<br/>langchain-groq · langchain-anthropic · langchain-huggingface]
    end
    subgraph Storage
        S1[(faiss-cpu index on disk)]
        S2[/PDF in data//]
    end
    subgraph Apps
        UI[Streamlit medibot.py]
        CLI[CLI connect_memory_with_llm.py]
    end
    subgraph Config
        C1[.env via python-dotenv<br/>LLM_PROVIDER, RETRIEVAL_MODE, API keys]
    end
    S2 --> L1
    L3 <--> S1
    M1 --> L3
    M3 --> L5
    L6 --> M2
    UI --> L6
    CLI --> L6
    C1 --> L6
```

## 6. Which kind of RAG is this?

Started as **Naive RAG** (index → retrieve → generate). Since Stage 2A it is **Advanced RAG
(retrieval + post-retrieval stages)**, specifically *hybrid search with reranking*.

| Characteristic | This project now |
|---|---|
| Retrieval | ✅ Hybrid: BM25 keywords + dense vectors, RRF fusion |
| Post-retrieval | ✅ Cross-encoder reranking (top 20 → 3) |
| Query handling | Question used as-is (no rewriting, no HyDE) — Stage 2B/2C |
| Memory | History shown in UI, but each question is retrieved independently — Stage 2B |
| Control flow | Fixed, single pass (no agent, no self-check) — Stage 5 |
| Evaluation | None yet — Stage 3 |

See [RAG_TYPES.md](RAG_TYPES.md) for the full taxonomy and where to go next.

## 7. Key numbers

| Item | Value |
|---|---|
| Source | 1 PDF, 12 MB, 759 pages (Gale Encyclopedia of Medicine, 2nd ed., vol. 1) |
| Index | 7,080 chunks × 384 dims (`index.faiss` ≈ 11 MB) |
| Chunk | 500 chars, 50 overlap |
| Candidates | 10 from BM25 + 10 from FAISS, fused |
| Final top-k | 3 |
| Embedding model | all-MiniLM-L6-v2 (384-d, ~22M params) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB) |
| Retrieval latency (CPU) | naive ≈ 0.02 s · advanced ≈ 0.3–0.5 s |
| LLM default | Groq `openai/gpt-oss-120b`, max 1024 output tokens |
