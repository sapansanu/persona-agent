# Personal Knowledge MCP Server

A production-grade personal knowledge retrieval system built as a learning project. Indexes a heterogeneous corpus — research papers, technical articles, and work history — and exposes a conversational interface via a LangGraph agent. Every architectural decision was made deliberately, measured with an eval harness, and compared against what a production system would look like.

---

## What It Does

You ask natural-language questions about your own knowledge corpus. The system:

1. Contextualizes your query using conversation history (resolves pronouns, fills implicit references)
2. Classifies the query and routes it to the right slice of the corpus
3. Retrieves candidates using hybrid BM25 + dense vector search, fused with RRF
4. Re-ranks with a cross-encoder for precision
5. Grades document relevance and rewrites the query if retrieval fails (CRAG loop)
6. Generates an answer with Claude Sonnet, streamed token by token

---

## Architecture

```
Query
  │
  ▼
contextualize_query       ← resolve pronouns using conversation history
  │
  ▼
classify_query            ← route to paper / resume / article / general / off-topic
  │
  ├── off-topic ──────────────────────────────► generate ──► END
  │
  ▼
retrieve                  ← BM25 + dense (ChromaDB) → RRF → cross-encoder → section expand
  │
  ▼
grade_documents           ← are the retrieved docs relevant?
  │
  ├── relevant ──────────────────────────────► generate ──► END
  ├── not_relevant + retries left ──────────► rewrite_query ──► retrieve
  └── not_relevant + retries exhausted ─────► generate (with caveat)
```

**Retrieval pipeline (detail):**

```
Query
  ├──► BGE-small-en-v1.5 embedding  ──► ChromaDB ANN search  (dense, top-20)
  └──► BM25Okapi tokenization        ──► rank-bm25 scoring    (sparse, top-20)
               │                              │
               └──────────── RRF fusion ──────┘
                                  │
                           cross-encoder rerank (top-7)
                                  │
                          section expansion
                          (restore full sections from retrieved chunks)
```

---

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (package manager)
- Anthropic API key
- LangSmith API key (for tracing and eval)

### Install

```bash
git clone <repo>
cd persona-agent
uv sync
```

### Environment variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
ANTHROPIC_API_KEY=sk-ant-...
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_PROJECT=persona-agent
```

### Add your documents

Place your source documents in:

```
data/
├── papers/      ← PDF research papers
├── articles/    ← saved web articles (PDF or markdown)
└── resume/      ← resume PDFs and work history documents
```

### Add your documents

Place your source documents in:

```
data/
├── papers/      ← research paper PDFs
├── articles/    ← saved web article PDFs
└── resume/      ← CV and work history PDFs
```

### Build the index

One command runs everything — parse, chunk, summarize, embed, store:

```bash
uv run python scripts/build_index.py
```

Safe to re-run at any time. To start fresh, delete `data/chroma/` first.

### Run the chat interface

```bash
uv run python scripts/chat.py
```

Commands inside the chat: `new` (fresh conversation), `history` (show turns), `quit`.

### Connect to Claude Desktop (MCP)

Expose the knowledge base as a tool Claude Desktop can call mid-conversation.

1. Open Claude Desktop → **Settings → Developer → Edit Config**. This opens
   `claude_desktop_config.json`.

2. Add a `persona-agent` entry under `mcpServers` (replace the paths with your
   own — use absolute paths, since Claude Desktop has no shell `PATH`):

   ```json
   {
     "mcpServers": {
       "persona-agent": {
         "command": "/opt/homebrew/bin/uv",
         "args": [
           "run",
           "--directory",
           "/absolute/path/to/persona-agent",
           "python",
           "-m",
           "persona_agent.mcp_server"
         ]
       }
     }
   }
   ```

   `--directory` sets the working directory so the server finds `.env`
   (your `ANTHROPIC_API_KEY`) and `data/chroma/`. Find your `uv` path with
   `which uv`.

3. Restart Claude Desktop. The `ask_personal_knowledge` tool appears in the
   tools menu (🔌). Ask it anything about your corpus — e.g. *"What did I
   publish in 2026?"* — and Claude calls the local pipeline to answer.

**Notes**
- Build the index (`scripts/build_index.py`) before first use — the server
  loads it at startup.
- The server speaks JSON-RPC over stdout; all logs go to stderr so the
  protocol stays clean.
- Each tool call is an independent query — Claude Desktop manages the
  conversation, the tool is a stateless retrieval service.

### (Optional) Set up the eval harness

```bash
# Copy the template, label queries against your own corpus, then upload
cp data/eval_queries.example.jsonl data/eval_queries.jsonl
# Edit data/eval_queries.jsonl with your own queries and expected document titles
uv run python scripts/upload_eval_dataset.py
uv run python -m persona_agent.eval
```

---

## Making It Your Own

This project is designed to work with any personal document corpus. To adapt it:

**1. Add your documents** to `data/papers/`, `data/articles/`, `data/resume/` and run `build_index.py`. No code changes needed for standard PDF input.

**2. Label your eval queries** — copy `data/eval_queries.example.jsonl` to `data/eval_queries.jsonl`, replace the placeholder queries with questions about your own corpus, and set `relevant_titles` to the filename stems of the expected documents. Run `upload_eval_dataset.py` to push them to LangSmith.

**3. Add a new source type** (e.g. emails, meeting notes) — create a new ingest module in `src/persona_agent/ingest/` following the same pattern as `papers.py`, add a new source label to the `classify_query` prompt in `graph/nodes.py`, and add the new directory to `build_index.py`.

**4. Change the language model** — update `ANSWER_MODEL` and `JUDGE_MODEL` in `eval.py`, and the `_haiku` / `_sonnet` instances in `graph/nodes.py`. All models go through LangChain's `ChatAnthropic` so swapping is one line.

---

## Project Structure

```
persona-agent/
├── src/persona_agent/
│   ├── ingest/
│   │   ├── papers.py          # PDF → markdown via pymupdf4llm
│   │   ├── articles.py        # web article → markdown
│   │   └── work_history.py    # resume PDF → markdown
│   ├── chunking.py            # heading-aware splitter + token-cap fallback
│   ├── embedder.py            # BGE-small-en-v1.5 with query prefix asymmetry
│   ├── vectorstore.py         # ChromaDB upsert + query
│   ├── bm25_index.py          # BM25Okapi index build + search
│   ├── reranker.py            # cross-encoder/ms-marco-MiniLM-L-6-v2
│   ├── summarizer.py          # LLM-generated per-document summary chunks
│   ├── retriever.py           # full pipeline: BM25 + dense → RRF → rerank → expand
│   ├── eval.py                # retrieval eval: recall@5, MRR, faithfulness
│   ├── gen_eval.py            # generation eval: relevancy, precision, sufficiency, conciseness
│   ├── mcp_server.py          # MCP server — exposes the graph as a Claude Desktop tool
│   └── graph/
│       ├── state.py           # TypedDict state shared across all nodes
│       ├── nodes.py           # contextualize, classify, retrieve, grade, rewrite, generate
│       ├── edges.py           # conditional routing logic
│       └── app.py             # graph assembly, SqliteSaver, ask()
├── scripts/
│   ├── build_index.py         # one command: parse → chunk → summarize → embed → store
│   ├── chat.py                # interactive CLI with streaming
│   └── upload_eval_dataset.py # one-time LangSmith dataset upload
├── data/
│   ├── papers/                # source PDFs
│   ├── articles/              # source articles
│   ├── resume/                # source resume/work history
│   ├── parsed/                # markdown output from ingest
│   ├── chroma/                # ChromaDB vector index (gitignored)
│   ├── memory.db              # SQLite conversation memory (gitignored)
│   └── eval_queries.jsonl     # 50 hand-labeled retrieval queries (gitignored)
└── pyproject.toml
```

---

## Tools & Dependencies

### Ingestion

| Tool | Why chosen | Production alternative |
|---|---|---|
| **pymupdf4llm** | Converts PDFs to clean markdown preserving headings — the headings are critical for the chunking strategy downstream | Apache Tika or AWS Textract for scanned PDFs; Unstructured.io for mixed document types at scale |

### Chunking & Embedding

| Tool | Why chosen | Production alternative |
|---|---|---|
| **LangChain MarkdownHeaderTextSplitter** | Splits on `#/##/###` headings before applying a token limit — one semantic unit per chunk, not an arbitrary sliding window | LlamaIndex NodeParser with hierarchical chunking for parent-child relationships |
| **tiktoken** | Token-accurate chunk size measurement — character counts are unreliable across languages and models | Same in production; this is the correct tool |
| **BGE-small-en-v1.5** (sentence-transformers) | Trained specifically for retrieval (not just similarity), 384-dimensional, runs locally on CPU, ~130MB. The query prefix asymmetry (`"Represent this sentence for searching relevant passages: "`) is fine-tuned into the model | OpenAI `text-embedding-3-large` or BGE-large for higher recall; Cohere Embed v3 for multilingual corpora |
| **ChromaDB** | In-process persistent vector store — no server to start, metadata filtering, upsert-safe. Zero operational overhead | Qdrant (native hybrid dense+sparse search in one collection) or Pinecone for horizontal scale and real-time updates |

### Retrieval

| Tool | Why chosen | Production alternative |
|---|---|---|
| **rank-bm25 (BM25Okapi)** | Pure Python, in-memory, rebuilds in < 1s for corpora up to ~5K chunks. BM25 handles exact-match queries (conference names, paper titles, internal labels) that embeddings miss | Elasticsearch / OpenSearch BM25 for real-time indexing and horizontal scale |
| **RRF fusion (custom)** | Fuses dense and BM25 ranked lists by rank position, not score. Avoids the need to normalize two incomparable score distributions. k=60 is empirically robust across retrieval tasks (Cormack et al. 2009) | Same formula in production; built into Qdrant and Elasticsearch natively |
| **cross-encoder/ms-marco-MiniLM-L-6-v2** | Joint (query, document) scoring — more expressive than bi-encoder similarity. Trained on 500K human-judged MS MARCO pairs. Fast on CPU (~200ms for 20 pairs) | Cohere Rerank API or Jina Reranker — hosted, no cold start, 8K token input limit, stronger on diverse document types |

### Application Layer

| Tool | Why chosen | Production alternative |
|---|---|---|
| **LangGraph** | Models the CRAG loop (retrieve → grade → rewrite → retrieve) as an explicit directed graph with typed state. Conditional edges, memory, and streaming are first-class | LangGraph Cloud for hosted checkpointing, Studio UI for graph debugging, multi-user thread isolation |
| **SqliteSaver** | Persists conversation history to a single local file — survives restarts, zero setup | LangGraph Cloud (PostgreSQL-backed) or `langgraph-postgres` for multi-user deployments |
| **Claude Haiku** (classify / grade / rewrite nodes) | Cheap binary decisions — classification and relevance grading don't need a powerful model. Each call costs ~$0.001 | Same model tier; could fine-tune a smaller model on domain-specific classification if volume is high |
| **Claude Sonnet** (generate node) | The answer the user reads — quality matters here. Sonnet balances quality and speed | Claude Opus for the highest-quality answers; Sonnet is the production default |
| **MCP (FastMCP)** | Exposes the graph as one tool any MCP host (Claude Desktop) can call. FastMCP is the simplest Python MCP server — a decorator turns a function into a tool | Same SDK; in production you'd run it as a remote HTTP/SSE server instead of local stdio |

### Eval & Observability

| Tool | Why chosen | Production alternative |
|---|---|---|
| **LangSmith** | Traces every LangChain/LangGraph call automatically. The `evaluate()` API runs the pipeline against a versioned dataset and pushes experiment results to the UI — experiment comparison is built in | Same in production; LangSmith is the standard for LangChain-based systems |
| **pytest** | 75 fast unit tests over the pure logic (chunking, fusion, ranking, metrics) — no model loads or network in most. Catches regressions in seconds | Same in production; add to CI to gate every PR |

---

## Strategies

### Chunking: Heading-First, Token-Capped

**Strategy:** Split on markdown headings (`#`, `##`, `###`) first, then apply a 512-token recursive character splitter only to sections that exceed the limit. 50-token overlap between sub-chunks.

**Why:** Each document section is a natural semantic unit — one heading = one idea. Slicing across heading boundaries mixes unrelated content into one vector. The 512-token cap matches BGE-small's maximum input length (exceeding it silently truncates the embedding).

**Resume special case:** Resumes use `**Company** | Role` bold text, not markdown headings, for employer names. A `_normalize_resume_headings()` pre-processing step converts these to `###` headings before splitting, so each job entry becomes its own chunk rather than multiple jobs being bundled together.

**What we'd do differently:** Hierarchical (parent-child) chunking — index small chunks (256 tokens) for precise retrieval, but return the full parent section to the LLM for answer generation. LlamaIndex has first-class support for this. We approximated it with section expansion (see below).

### Document Summarization

**Strategy:** Before indexing, generate one LLM summary per document (Claude Haiku, temperature=0). The summary is written in query-friendly natural language describing what the document contains, who created it, and what questions it answers. This summary chunk is stored in ChromaDB alongside regular chunks.

**Why:** Vocabulary gap — a query like "What were [owner]'s FY25 accomplishments?" may not match any chunk in a self-evaluation document whose headings are named "Progressive onboarding" and "Agentic AI". The summary bridges the vocabulary gap at index time without requiring query expansion at runtime.

**What we'd do differently:** Generate multiple summaries per document — one high-level description, one per major section. For large corpora, use async batch generation to keep index build time manageable.

### Hybrid Retrieval: Dense + BM25 + RRF

**Strategy:** Run both dense (ChromaDB/BGE) and sparse (BM25) retrieval independently, each returning top-20 candidates. Fuse the two ranked lists using Reciprocal Rank Fusion (k=60). Forward the top-N fused candidates to the cross-encoder.

**Why two retrievers are complementary:**
- Dense embeddings handle semantic queries ("how does neural network memory work?") but fail on exact-match queries ("PNSQC 2025", "JAIR", internal document labels)
- BM25 handles exact-match queries but fails on synonyms and paraphrases
- RRF fuses by rank position — it doesn't require score normalization between incomparable distributions

**What we'd do differently:** Qdrant supports native hybrid search (dense + sparse vectors in one collection with built-in fusion), eliminating the need to maintain two separate retrieval systems and merge results manually.

### Section Expansion

**Strategy:** After the cross-encoder selects the top-k chunks, look up each chunk's sibling chunks (same document title + same heading), and include the full section when returning context to the LLM.

**Why:** A 512-token chunk is the right granularity for retrieval precision — the cross-encoder evaluates a focused passage. But it's the wrong granularity for the LLM: a section split across 3 chunks means the LLM only sees one third of the argument. The Intuit experience section on a resume, for example, spans 2 chunks — without expansion, the LLM might miss the core projects described in the second half.

**What we'd do differently:** Parent-document retrieval (LlamaIndex) solves this architecturally — child nodes are indexed, parent nodes are returned. Cleaner than post-hoc expansion.

### Cross-Encoder Reranking

**Strategy:** Two-stage pipeline. Stage 1 (fast): BM25 + dense → RRF → ~40 candidates. Stage 2 (slow): cross-encoder scores each (query, chunk) pair jointly and returns top-7.

**Why two stages:** A cross-encoder can't be pre-computed (every query requires a fresh forward pass over each document). Running it over all 386 chunks would take ~10 seconds on CPU. Running it over 40 RRF candidates takes ~200ms.

**Source filter before cross-encoder:** When the query classifier identifies a source type (resume, paper, article), the filter is applied before the cross-encoder — not after. The MS-MARCO cross-encoder was trained on web search data and systematically under-scores structured resume content relative to article prose. By restricting the candidate pool to the target source, the CE picks the best chunk within that source instead of comparing against web-style passages.

### CRAG: Corrective RAG Loop

**Strategy:** After retrieval, a lightweight grading node (Claude Haiku) asks: "are these documents relevant to the query?" If not, a query rewrite node rephrases the query using different vocabulary and retries retrieval, up to `MAX_ITERATIONS=2` times. After the retry limit, generation proceeds with an explicit "context may be insufficient" flag.

**Why:** Our eval set showed ~7% recall failure even with all retrieval improvements. Without grading, the LLM receives irrelevant context and generates a fluent but wrong answer — confidently wrong being the worst failure mode. The grading step catches this before generation at the cost of one cheap Haiku call per query.

**Query contextualization:** Before classification and retrieval, a contextualization node rewrites follow-up questions into standalone queries using conversation history. "What were their FY26 accomplishments?" is rewritten to "What were [owner]'s FY26 accomplishments?" — resolving the pronoun before it reaches BM25 or the embedding model.

---

## Key Decisions

**1. Local models over hosted APIs for retrieval**
BGE-small and the MS-MARCO cross-encoder run entirely on CPU. Your documents never leave the machine. The tradeoff is a ~5s cold start and ~200ms per query. In production, hosted reranking APIs (Cohere, Jina) eliminate the cold start and offer larger context windows.

**2. BM25 in-memory, rebuilt at startup**
`rank-bm25` rebuilds the index from scratch at startup (~2s for 386 chunks). This is fine for a personal corpus. In production, the index must survive restarts and support incremental updates — Elasticsearch handles both.

**3. Eval-driven development from the start**
A hand-labeled dataset of 50 queries (recall@5, MRR, faithfulness) was built before any retrieval tuning. Every change — chunking fix, document summaries, source filter placement, top-k tuning — was measured before and after. This discipline prevented premature optimization and surfaced real failure modes (cross-encoder bias, vocabulary gaps, Unicode title mismatches) that gut-feel wouldn't have caught.

**4. Faithfulness as a metric has a ceiling with constrained generation**
With `temperature=0` and a strict "answer only from context" prompt, the LLM rarely halluccinates — the faithfulness judge consistently scores 0.97+. The metric becomes meaningful when generation is relaxed (higher temperature, fluent synthesis prompt). In production, where answers need to be natural and well-written, faithfulness is a genuinely useful signal.

**5. Source filter placement matters**
Applying the source filter after cross-encoder reranking is wrong. The cross-encoder has already ranked article chunks above resume chunks due to training distribution bias. Apply the filter to the candidate pool before the cross-encoder so it only compares chunks within the target source.

**6. Document summaries at index time, not query time**
Query-time hypothetical document generation (HyDE) is expensive and unreliable. Index-time LLM summaries are generated once, are human-reviewable, and cost nothing at query time. The tradeoff is that summaries can become stale if the underlying document changes — a rebuild step is required.

**7. One MCP tool over multiple**
Rather than exposing `search_papers`, `search_resume`, `search_articles` as separate MCP tools, the system exposes one `ask_personal_knowledge(query)` tool. The CRAG graph handles routing internally. Splitting into multiple tools pushes routing decisions to the LLM host, which duplicates logic the retriever already handles better.

**8. SqliteSaver for conversation memory**
A single SQLite file at `data/memory.db` persists conversation history across restarts. For a single-user personal tool, this is the right tradeoff — zero operational overhead, survives restarts. In production, swap to PostgreSQL via `langgraph-postgres` — the graph code doesn't change.

**9. Merge short chunks forward, don't drop them**
A blunt "drop chunks under 150 chars" filter silently deleted real content (a resume's EDUCATION section). Short fragments are now merged *forward* into the following section so headings rejoin their body; a trailing group with no following content (EDUCATION) becomes its own chunk. Only true noise (page numbers, rules) is dropped.

**10. Summaries are retrieval bridges, not answers**
Per-document summaries help *find* the right document, but they get stripped before generation. So they also shouldn't occupy final result slots — the pipeline reranks everything, then keeps the top-k *content* chunks. This stopped summaries from crowding out the actual answer chunk.

**11. `FINAL_TOP_K = 4`, favoring answer quality**
Returning 4 content chunks (vs more) keeps context focused. Eval showed this trades a little context-precision for higher answer-relevancy and sufficiency — the metrics that actually track answer quality. With a capable LLM, a couple of spare chunks are ignored, not harmful.

**12. Test pure logic, skip the LLM glue**
75 unit tests cover the deterministic functions (chunking, fusion, ranking, metrics) and run in seconds. LLM-dependent nodes are left to the eval suite rather than mocked — a mocked LLM test verifies the mock, not the system.

---

## Engineering Lessons

Short, hard-won takeaways from building this:

- **A judge must see exactly what the generator saw.** Twice, an eval metric scored ~0.5 only because the LLM judge was shown truncated chunks while the answer was generated from full ones. *When a metric looks bad, inspect a few contradictory cases before tuning the system.*
- **Trace every stage before fixing.** The "master's degree" miss was three stacked bugs (chunk dropped → buried in wrong chunk → demoted by reranker). Each fix exposed the next; only a per-stage rank trace found them all.
- **Tests find dead paths.** Writing routing tests revealed that off-topic queries never actually skipped retrieval (a flag mismatch), and fixing that exposed a second crash that had been masked. Both were invisible because the path was never truly exercised.
- **Cross-encoders aren't calibrated across queries.** The MS-MARCO reranker emits +9 on one query and −5 on another for "best available" chunks, so score thresholds are unreliable — trust the *ranking*, not the scores.

A detailed per-bug debugging log is kept in `NOTES_DEBUG.md` (local only, not committed).

---

## Testing

```bash
uv sync --extra dev    # one-time: install pytest
uv run pytest          # 75 tests, ~6s
uv run pytest -v       # verbose, per-test
```

Tests cover the pure logic (chunking, BM25, RRF fusion, reranking order, eval
metrics, ChromaDB roundtrip, BGE embedding contract). Model- and LLM-dependent
code is exercised by the eval suite instead.

---

## Observability (production)

With `LANGCHAIN_TRACING_V2=true` set, every graph run is traced to LangSmith
automatically — each node, prompt, completion, token count, latency, and cost.

The retrieval stages aren't LangChain calls (raw BGE / BM25 / cross-encoder), so
they'd be a gap in the trace. They're wrapped with `@traceable` in `retriever.py`
to surface as spans, giving a complete per-request breakdown:

```
ask_personal_knowledge
├─ contextualize · classify · grade · rewrite · generate   (LLM nodes, auto-traced)
└─ retrieve
   ├─ embed-query · dense-search · bm25-search · cross-encoder-rerank
```

`@traceable` is a no-op when tracing is off, so it adds zero local overhead.

**What to watch in production:** p50/p95 latency per node (bottleneck is usually
`generate` or `cross-encoder-rerank`), cost per request (Haiku routing vs Sonnet
generation), CRAG rewrite rate (spikes = retrieval regression), and answer-quality
drift — push the faithfulness judge as an online score via
`Client().create_feedback(run_id, key="faithfulness", score=...)`.

Same instrumentation works with **Langfuse** (swap the callback handler) if you
need self-hosting / data residency — traces then stay in your own infra.

---

## Eval Framework

The eval harness (`src/persona_agent/eval.py`) measures three things:

**recall@5** — does any of the top-k returned chunks belong to the expected document? Catches complete retrieval failures where the pipeline returns irrelevant documents entirely.

**MRR (Mean Reciprocal Rank)** — what is the rank of the first relevant chunk? A system that always finds the right document at rank 1 scores 1.0; finding it at rank 2 scores 0.5. Measures whether the right content appears near the top, not just somewhere in the results.

**Faithfulness (LLM-as-judge)** — given the retrieved context and the generated answer, does the answer stay grounded in the context? Claude Sonnet scores each answer 1–5 based on whether claims can be traced to specific statements in the context. Paraphrasing is allowed; outside knowledge is penalised.

Experiments are pushed to LangSmith automatically. Each run creates a new experiment entry comparable side-by-side with prior runs — the standard workflow is: make a change, run eval, compare the delta.

**What the eval caught during development:**
- Cross-encoder bias against resume content (fixed by applying source filter before CE)
- Vocabulary gap between "accomplishments" and actual section headings (fixed with document summaries)
- Unicode apostrophe mismatch in eval labels (fixed by inspecting individual failures)
- Faithfulness ceiling with constrained generation (a measurement design insight, not a bug)

---

## What We'd Do Differently in Production

| This project | Production |
|---|---|
| ChromaDB (in-process) | Qdrant — native hybrid search, real-time updates, horizontal scale |
| rank-bm25 (in-memory, rebuild on restart) | Elasticsearch BM25 — incremental indexing, persistent, distributed |
| BGE-small-en-v1.5 (384d, local) | BGE-large or OpenAI text-embedding-3-large — higher recall at cost of latency |
| MS-MARCO MiniLM cross-encoder (local, web-biased) | Cohere Rerank API — hosted, 4K token input, stronger on diverse document types |
| SqliteSaver (single file) | LangGraph Cloud (PostgreSQL, multi-user, thread isolation, Studio UI) |
| Claude Haiku for grading/classification | Fine-tuned smaller model for binary classification at high query volume |
| Index-time summaries (manual rebuild) | Triggered rebuild on document update via a document change webhook |
| 50-query eval set | 200+ queries, CI-integrated — every PR runs eval and blocks on regression |
| Local chat CLI | MCP server → Claude Desktop integration |

---

## License

MIT
