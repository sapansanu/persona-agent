"""
Step 3.3 — Full hybrid retrieval pipeline

CONCEPT
-------
This module wires together all three retrieval stages into one pipeline:

  ┌─────────────────────────────────────────────────────────────────┐
  │  Query                                                          │
  │    │                                                            │
  │    ├──► Dense search (ChromaDB + BGE)  → top-20 by cosine      │
  │    └──► BM25 search (rank-bm25)        → top-20 by term score  │
  │              │                    │                             │
  │              └────────┬───────────┘                            │
  │                       ▼                                         │
  │               RRF fusion → top-20 by rank position             │
  │                       │                                         │
  │                       ▼                                         │
  │          Cross-encoder rerank → top-5 by joint score           │
  └─────────────────────────────────────────────────────────────────┘

WHY THIS ORDER?
  Dense and BM25 are complementary but each returns candidates on a different
  scale. RRF fuses them by rank position (scale-free). The cross-encoder
  then does a deep re-read of the top-20 — expensive but accurate.
  Running the cross-encoder first on all 400 chunks would take ~10s.
  Running it only on the top-20 takes ~200ms.

RRF — RECIPROCAL RANK FUSION
  For each chunk, the RRF score sums its contribution from each retriever:

    rrf_score(chunk) = 1/(k + rank_dense) + 1/(k + rank_bm25)

  where k=60. If a chunk only appeared in one retriever, only that term
  contributes. A chunk that ranks high in both lists wins.

  WHY k=60?
  From Cormack, Clarke & Buettcher (2009) — empirically robust across many
  retrieval tasks. k smooths the contribution curve: without it, rank 1 would
  contribute 1.0 and rank 2 only 0.5 (a huge cliff). With k=60, rank 1
  contributes 1/61=0.0164 and rank 2 contributes 1/62=0.0161 (a gentle slope).
  This makes fusion tolerant of small rank-order noise in either retriever.

RUN
---
  uv run python -m persona_agent.retriever
"""
import time

from langsmith import traceable

from persona_agent import bm25_index as bm25
from persona_agent import vectorstore
from persona_agent.embedder import embed_query
from persona_agent.reranker import load_model as load_ce_model, rerank

# @traceable is a no-op unless tracing is enabled (LANGCHAIN_TRACING_V2=true),
# so these decorators add observability in production without touching behaviour
# locally. They surface the non-LangChain retrieval stages (embedding, BM25,
# cross-encoder) as spans inside the graph trace — otherwise the trace shows a
# gap where retrieval happens, since these steps don't go through LangChain.

RRF_K = 60
CANDIDATE_POOL = 20   # how many each retriever returns before fusion
FINAL_TOP_K = 4       # chunks the pipeline returns after reranking.
                      # Lowered from 7 → 4 to raise context precision: the
                      # MS-MARCO cross-encoder is uncalibrated on this domain
                      # (emits +9 on one query, -5 on another for chunks that are
                      # each "best available"), so score-based trimming is
                      # unreliable. Returning fewer top-ranked chunks is the
                      # predictable lever — trust the CE ranking, not its scores.
                      # Section expansion (2-chunk sections) still restores split
                      # entries, so a single logical unit is never half-returned.
                      # 4 (not 3): resume content lands at CE ranks 4-5 due to the
                      # web-text bias, so 4 retains a margin for resume queries.


# ── Public API ────────────────────────────────────────────────────────────────

def build() -> dict:
    """
    Load and initialize all retrieval components.

    Returns a components dict passed to retrieve() on every query.
    Call once at startup — building the BM25 index and loading the
    cross-encoder model are the expensive operations (~5s first run).
    """
    chunks = bm25.load_all_chunks()
    return {
        "chunks":     chunks,
        "bm25_index": bm25.build_index(chunks),
        "collection": vectorstore.get_collection(),
        "ce_model":   load_ce_model(),
    }


@traceable(run_type="retriever", name="retrieve")
def retrieve(
    components: dict,
    query: str,
    top_k: int = FINAL_TOP_K,
    source_filter: dict | None = None,
) -> list[dict]:
    """
    Run the full pipeline and return the top_k most relevant chunks.

    source_filter is an optional ChromaDB-style `where` clause, e.g.
    {"source": "resume"}. When set, BOTH retrievers are restricted to that
    source before RRF fusion and cross-encoder reranking.

    WHY FILTER BEFORE THE CROSS-ENCODER (not after)?
    The MS-MARCO cross-encoder is biased toward web-passage style text and
    consistently ranks article chunks above resume bullet points. If we filter
    after reranking, the CE has already pushed resume chunks to ranks 6–7 in
    favour of articles. By filtering the candidate pool first, the CE only sees
    resume chunks — it has to pick the best among them and the bias is gone.
    """
    query_embedding = _embed(query)
    dense_results   = _dense_search(components, query_embedding, source_filter)
    bm25_results    = _bm25_search(components, query, source_filter)

    candidates = _rrf_fuse(dense_results, bm25_results)
    # Rerank ALL candidates, then keep the top_k CONTENT chunks. Summary chunks
    # are retrieval bridges — they pull a document into the candidate pool when
    # the query's vocabulary doesn't match the document's body (see summarizer.py).
    # Once a document's real content chunks are also in the pool (they are, via
    # dense/BM25), the summary has done its job. Letting summaries occupy final
    # top_k slots wastes budget — they are stripped before generation anyway, and
    # here they were crowding out the actual answer chunk (e.g. resume EDUCATION).
    reranked = _rerank(components, query, candidates)
    content  = [c for c in reranked if c["heading"] != "__summary__"][:top_k]
    return _expand_to_section(content, components["chunks"])


# ── Traced retrieval stages ───────────────────────────────────────────────────
# Thin wrappers so each non-LangChain step shows up as its own span. Kept here
# (not scattered across embedder/vectorstore/reranker) so the modules stay pure
# and all observability lives in one place.

@traceable(name="embed-query")
def _embed(query: str) -> list[float]:
    return embed_query(query)


@traceable(run_type="retriever", name="dense-search")
def _dense_search(components: dict, query_embedding: list[float], source_filter: dict | None) -> list[dict]:
    return vectorstore.query(
        components["collection"], query_embedding,
        top_k=CANDIDATE_POOL, where=source_filter,
    )


@traceable(run_type="retriever", name="bm25-search")
def _bm25_search(components: dict, query: str, source_filter: dict | None) -> list[dict]:
    bm25_all = bm25.search(components["bm25_index"], components["chunks"], query, top_k=CANDIDATE_POOL * 3)
    return _apply_source_filter(bm25_all, source_filter, top_k=CANDIDATE_POOL)


@traceable(name="cross-encoder-rerank")
def _rerank(components: dict, query: str, candidates: list[dict]) -> list[dict]:
    return rerank(components["ce_model"], query, candidates, top_k=len(candidates))


# ── Private helpers ───────────────────────────────────────────────────────────

def _apply_source_filter(chunks: list[dict], source_filter: dict | None, top_k: int) -> list[dict]:
    """Post-filter BM25 results by source. BM25 has no native metadata filter."""
    if not source_filter:
        return chunks[:top_k]
    source = source_filter.get("source")
    return [c for c in chunks if c.get("source") == source][:top_k]


def _rrf_fuse(dense_results: list[dict], bm25_results: list[dict]) -> list[dict]:
    """
    Merge two ranked lists into one using Reciprocal Rank Fusion.
    Returns chunks sorted by descending RRF score.
    """
    scores: dict[str, float] = {}
    id_to_chunk: dict[str, dict] = {}

    for rank, chunk in enumerate(dense_results, 1):
        cid = chunk["id"]
        scores[cid] = scores.get(cid, 0.0) + 1 / (RRF_K + rank)
        id_to_chunk[cid] = chunk

    for rank, chunk in enumerate(bm25_results, 1):
        cid = chunk["id"]
        scores[cid] = scores.get(cid, 0.0) + 1 / (RRF_K + rank)
        id_to_chunk[cid] = chunk

    return [
        {"rrf_score": round(scores[cid], 6), **id_to_chunk[cid]}
        for cid in sorted(scores, key=lambda x: scores[x], reverse=True)
    ]


def _expand_to_section(reranked: list[dict], all_chunks: list[dict]) -> list[dict]:
    """
    Replace each retrieved chunk with its full parent section.

    WHY: A 512-token chunk is the right unit for retrieval — the CE compares a
    short query against a focused passage. But for very short sections (exactly
    2 chunks), the split is a token-boundary accident: the section is one logical
    unit (e.g. a single job entry on a resume) and returning only half of it
    gives the LLM an incomplete picture.

    EXPANSION THRESHOLD — only sections with exactly 2 total chunks are expanded.
    Why 2 and not more?
      - 2-chunk sections: a single idea split at a token boundary. Both halves
        are needed — expanding is always beneficial (e.g. Intuit resume entry).
      - 3+ chunk sections: a long argument where the CE already selected the
        most relevant chunk. Expanding brings in the rest of the argument which
        the CE ranked lower — noise for most queries. The JAIR associative memory
        paper had sections with 10+ chunks; unrestricted expansion inflated
        6 CE-selected chunks to 32, dropping context_precision from ~0.7 to 0.43.

    Summary chunks are returned as-is — they have no siblings.
    """
    section_map: dict[tuple, list[dict]] = {}
    for c in all_chunks:
        key = (c["title"], c["heading"])
        section_map.setdefault(key, []).append(c)

    seen: set[str] = set()
    expanded: list[dict] = []

    for chunk in reranked:
        if chunk["heading"] == "__summary__":
            if chunk["id"] not in seen:
                expanded.append(chunk)
                seen.add(chunk["id"])
            continue

        siblings = sorted(
            section_map.get((chunk["title"], chunk["heading"]), [chunk]),
            key=lambda c: c["chunk_index"],
        )

        # Only expand 2-chunk sections — larger sections stay as the CE selected
        chunks_to_add = siblings if len(siblings) == 2 else [chunk]
        for c in chunks_to_add:
            if c["id"] not in seen:
                expanded.append(c)
                seen.add(c["id"])

    return expanded


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Hybrid Retrieval Pipeline — standalone demo")
    print("=" * 60)

    print("\nStartup: loading all components ...\n")
    t0 = time.perf_counter()
    components = build()
    print(f"\n  All components ready in {time.perf_counter() - t0:.2f}s")

    QUERIES = [
        "what did the owner work on at their previous company?",
        "how does associative memory work in transformers?",
        "what is the impact of GenAI on organizations?",
    ]

    for query in QUERIES:
        print("\n" + "═" * 60)
        print(f"Query: '{query}'")

        query_embedding = embed_query(query)

        # ── Stage 1a: Dense ───────────────────────────────────────
        dense = vectorstore.query(components["collection"], query_embedding, top_k=CANDIDATE_POOL)
        print(f"\n── Stage 1a · Dense (top 5 of {len(dense)}) ──────────────")
        for i, r in enumerate(dense[:5], 1):
            print(f"  {i}. [{r['source']}] '{r['title']}' | cosine={r['score']}")
            print(f"     {r['heading']}")

        # ── Stage 1b: BM25 ────────────────────────────────────────
        sparse = bm25.search(components["bm25_index"], components["chunks"], query, top_k=CANDIDATE_POOL)
        print(f"\n── Stage 1b · BM25 (top 5 of {len(sparse)}) ─────────────")
        for i, r in enumerate(sparse[:5], 1):
            print(f"  {i}. [{r['source']}] '{r['title']}' | bm25={r['bm25_score']}")
            print(f"     {r['heading']}")

        # ── Stage 2: RRF fusion ───────────────────────────────────
        candidates = _rrf_fuse(dense, sparse)
        print(f"\n── Stage 2 · RRF fusion (top 5 of {len(candidates)} unique chunks) ──")
        print(f"  Formula: 1/(60 + rank_dense) + 1/(60 + rank_bm25)")
        for i, r in enumerate(candidates[:5], 1):
            print(f"  {i}. [{r['source']}] '{r['title']}' | rrf={r['rrf_score']}")
            print(f"     {r['heading']}")

        # ── Stage 3: Cross-encoder rerank ─────────────────────────
        t1 = time.perf_counter()
        final = rerank(components["ce_model"], query, candidates, top_k=FINAL_TOP_K)
        print(f"\n── Stage 3 · Cross-encoder rerank → top {FINAL_TOP_K} ({(time.perf_counter()-t1)*1000:.0f}ms) ──")
        for i, r in enumerate(final, 1):
            snippet = r["text"][:140].replace("\n", " ").strip()
            print(f"  {i}. [{r['source']}] '{r['title']}' | ce={r['ce_score']}")
            print(f"     '{snippet}'")
