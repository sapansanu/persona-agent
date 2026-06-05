"""
Step 3.2 — Cross-encoder reranking

CONCEPT
-------
Retrieval is a two-stage pipeline:

  Stage 1 — Recall (fast, approximate):
    BM25 + dense vector search each return top-20 candidates.
    RRF fuses them into a single ranked list of ~20 chunks.
    Goal: make sure the right answer is somewhere in those 20.

  Stage 2 — Precision (slow, accurate):
    A cross-encoder re-scores each (query, chunk) pair and returns the top-5.
    Goal: put the best chunk at rank 1.

WHY IS THE CROSS-ENCODER MORE ACCURATE?
  A bi-encoder (like BGE-small) encodes the query and the document separately
  and measures the distance between their vectors. It never lets the query
  "look at" the document directly — only their final vectors interact.

  A cross-encoder feeds the full (query + document) pair into a transformer
  together. Every query token can attend to every document token through all
  the model's layers. This joint attention is fundamentally more expressive:
  it can catch subtle relevance signals like negation ("does NOT use X") or
  conditional relevance ("only relevant if the query asks about Y").

  The cost: you cannot pre-compute document embeddings. Every query requires
  a fresh forward pass over each candidate. That's why we only rerank 20
  candidates, not the full corpus of 379+ chunks.

WHY cross-encoder/ms-marco-MiniLM-L-6-v2?
  ✓ Trained on MS MARCO — 500K human-judged (query, passage) pairs from Bing
  ✓ MiniLM-L-6: 6 layers, fast on CPU (~50ms for 20 pairs)
  ✓ Already have sentence-transformers installed
  ✓ Returns raw logits — higher = more relevant, no calibration needed for ranking

  ✗ In production, use Cohere Rerank API or Jina Reranker:
    - Hosted — no cold start, no local compute
    - 4K–8K token input limit (our model maxes at 512)
    - Typically scores higher on BEIR benchmarks

SCORES
  Unlike cosine similarity (bounded 0–1), cross-encoder logits are unbounded.
  A score of 8.0 vs 2.0 means the first passage is far more relevant, but
  the absolute values are not interpretable on their own. Only rank matters.

RUN
---
  uv run python -m persona_agent.reranker
"""
import time

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model: CrossEncoder | None = None


# ── Public API ────────────────────────────────────────────────────────────────

def load_model() -> CrossEncoder:
    """
    Load (and cache) the cross-encoder model.
    First call downloads ~70MB of weights from HuggingFace.
    Subsequent calls return the cached instance immediately.
    """
    global _model
    if _model is None:
        print(f"  Loading cross-encoder '{MODEL_NAME}' ...")
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(model: CrossEncoder, query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-score each (query, chunk) pair and return the top_k most relevant chunks.

    Takes the ~20 candidates from Stage 1 (RRF output) and returns the best 5
    according to the cross-encoder. Each result gets a 'ce_score' field added.
    """
    scores = _score_pairs(model, query, chunks)
    return _rank_by_score(chunks, scores, top_k)


# ── Private helpers ───────────────────────────────────────────────────────────

def _score_pairs(model: CrossEncoder, query: str, chunks: list[dict]) -> list[float]:
    """Build (query, text) pairs and run a single batched forward pass."""
    pairs = [(query, chunk["text"]) for chunk in chunks]
    return model.predict(pairs).tolist()


def _rank_by_score(chunks: list[dict], scores: list[float], top_k: int) -> list[dict]:
    """Attach ce_score to each chunk, sort descending, return top_k."""
    scored = sorted(
        zip(scores, chunks),
        key=lambda x: x[0],
        reverse=True,
    )
    return [
        {"ce_score": round(score, 4), **chunk}
        for score, chunk in scored[:top_k]
    ]


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from persona_agent.bm25_index import build_index, load_all_chunks, search as bm25_search

    print("=" * 60)
    print("Cross-encoder Reranker — standalone demo")
    print("=" * 60)

    # ── 1. Load model ─────────────────────────────────────────────
    print("\nStep 1 · Loading model ...\n")
    t0 = time.perf_counter()
    model = load_model()
    print(f"  Model loaded in {time.perf_counter() - t0:.2f}s")

    # ── 2. Get Stage 1 candidates to rerank ──────────────────────
    print("\nStep 2 · Fetching Stage 1 BM25 candidates ...\n")
    chunks = load_all_chunks()
    index = build_index(chunks)

    QUERIES = [
        "what did the owner work on at their previous company?",
        "how does associative memory work in transformers?",
        "what articles has the owner published?",
        "what were the owner's performance metrics in the most recent review?",
    ]

    for query in QUERIES:
        candidates = bm25_search(index, chunks, query, top_k=10)

        # Pad with random chunks if BM25 found fewer than 5
        # (so the demo always has something to rerank)
        if len(candidates) < 5:
            extras = [c for c in chunks if c not in candidates][:5 - len(candidates)]
            candidates.extend(extras)

        print(f"  Query: '{query}'")

        # ── 3. Show order BEFORE reranking ────────────────────────
        print(f"\n  Before reranking (BM25 order, top 5 of {len(candidates)} candidates):")
        for i, c in enumerate(candidates[:5], 1):
            print(f"    {i}. [{c['source']}] '{c['title']}' | heading: '{c['heading']}'")

        # ── 4. Rerank and show order AFTER ────────────────────────
        t0 = time.perf_counter()
        reranked = rerank(model, query, candidates, top_k=5)
        elapsed = time.perf_counter() - t0

        print(f"\n  After reranking ({elapsed*1000:.0f}ms):")
        for i, c in enumerate(reranked, 1):
            snippet = c["text"][:120].replace("\n", " ").strip()
            print(f"    {i}. [{c['source']}] '{c['title']}' | ce_score={c['ce_score']}")
            print(f"       '{snippet}'")

        # ── 5. Highlight rank changes ─────────────────────────────
        print("\n  Rank changes (BM25 rank → CE rank):")
        before_ids = [c["id"] for c in candidates[:5]]
        after_ids  = [c["id"] for c in reranked]
        for ce_rank, chunk_id in enumerate(after_ids, 1):
            bm25_rank = before_ids.index(chunk_id) + 1 if chunk_id in before_ids else "outside top-5"
            arrow = "  (no change)" if bm25_rank == ce_rank else f"  ← was rank {bm25_rank}"
            print(f"    CE rank {ce_rank}{arrow}")

        print()
