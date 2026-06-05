"""
Step 3.1 — BM25 sparse retrieval index

CONCEPT
-------
BM25 (Best Match 25) is a bag-of-words ranking function. It scores a document
by counting how many query tokens appear in it, shaped by two ideas:

  TF saturation — the 10th occurrence of a word matters far less than the 1st.
    Raw term frequency is dampened so a document can't win just by repeating a word.

  IDF (Inverse Document Frequency) — rare words are more informative than common ones.
    "the" appears in every document and tells you nothing. "PNSQC" appears in one —
    that single match is strong evidence of relevance.
    Formula: idf = log((N - df + 0.5) / (df + 0.5))  where N=corpus size, df=docs with term.

  Document length normalization — a short document matching "RAG" once is more
    relevant than a long document matching it once. BM25 normalizes for length.

WHY BM25 ALONGSIDE DENSE VECTORS?
  Embeddings encode meaning — they handle synonyms and semantic similarity well.
  But they fail on exact-match queries:
    ✗ "PNSQC 2025" — a conference acronym has no semantic neighbourhood in vector space
    ✗ "JAIR associative memory" — journal name is a proper noun, not a concept
    ✗ "FY26 self evaluation" — internal document label, meaningless to an embedding model

  BM25 finds these instantly because it matches literal tokens, not meaning.
  The two retrievers are complementary — we run both and fuse their ranked lists in RRF.

WHY rank-bm25?
  ✓ Pure Python, no server — just a Python object in memory
  ✓ BM25Okapi is the standard variant used in the IR literature
  ✓ Our corpus (< 5 000 chunks) rebuilds in under a second
  ✗ In production, use Elasticsearch/OpenSearch — real-time updates, horizontal scale.
    rank-bm25 requires rebuilding the entire index to add a single new document.

RUN
---
  uv run python -m persona_agent.bm25_index
"""
import re
import time
from pathlib import Path

from rank_bm25 import BM25Okapi


# ── Public API ────────────────────────────────────────────────────────────────

def build_index(chunks: list[dict]) -> BM25Okapi:
    """Tokenize all chunk texts and build the BM25 index."""
    tokenized = [_tokenize(c["text"]) for c in chunks]
    return BM25Okapi(tokenized)


def search(
    index: BM25Okapi,
    chunks: list[dict],
    query: str,
    top_k: int = 20,
) -> list[dict]:
    """
    Return the top_k chunks most relevant to query, ranked by BM25 score.

    Note: BM25 scores are not bounded like cosine similarity (0–1). Their
    absolute values depend on corpus statistics and are not comparable across
    corpora. Only rank position matters — never compare BM25 scores directly
    to dense cosine scores. That's exactly why RRF (retriever.py) fuses by
    rank, not by score value.
    """
    scores = index.get_scores(_tokenize(query))
    return _rank_results(scores, chunks, top_k)


# ── Private helpers ───────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Lowercase and split on any non-alphanumeric character."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _rank_results(scores, chunks: list[dict], top_k: int) -> list[dict]:
    """Sort chunks by score descending, drop zero-score chunks, return top_k."""
    paired = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [
        {"bm25_score": round(float(score), 4), **chunk}
        for score, chunk in paired[:top_k]
        if score > 0
    ]


def _matching_snippet(text: str, query_tokens: list[str], window: int = 160) -> str:
    """
    Return a snippet centered on the first query token found in text.
    Falls back to the start of text if no token matches.

    This prevents the misleading case where BM25 scores a chunk highly because
    a query term appears at position 400, but the displayed snippet shows the
    first 160 chars where the term is absent — making a correct retrieval look wrong.
    """
    lower = text.lower()
    for token in query_tokens:
        pos = lower.find(token)
        if pos != -1:
            start = max(0, pos - window // 2)
            return text[start: start + window].replace("\n", " ").strip()
    return text[:window].replace("\n", " ").strip()


# ── Startup helper (used by retriever.py and this demo) ──────────────────────

def load_all_chunks() -> list[dict]:
    """Load and chunk every parsed document in the corpus."""
    from persona_agent.chunking import chunk_all

    root = Path(__file__).resolve().parents[2]
    records = []
    for source, dir_name in [("paper", "papers"), ("article", "articles"), ("resume", "resume")]:
        for md_file in sorted((root / "data/parsed" / dir_name).glob("*.md")):
            records.append({
                "source": source,
                "title": md_file.stem,
                "text": md_file.read_text(encoding="utf-8"),
            })
    return chunk_all(records)


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("BM25 Index — standalone demo")
    print("=" * 60)

    # ── 1. Build ──────────────────────────────────────────────────
    print("\nStep 1 · Building index ...\n")
    t0 = time.perf_counter()
    chunks = load_all_chunks()
    index = build_index(chunks)
    elapsed = time.perf_counter() - t0

    print(f"\n  Chunks indexed  : {len(chunks)}")
    print(f"  Vocabulary size : {len(index.idf)} unique tokens")
    print(f"  Build time      : {elapsed:.2f}s")

    # ── 2. Lexical queries — BM25's sweet spot ────────────────────
    print("\n" + "─" * 60)
    print("Step 2 · Lexical queries (exact terms embeddings miss)\n")

    for query in ["Petaluma", "Ember migration", "where are the three failure modes of Titans framework?"]:
        results = search(index, chunks, query, top_k=3)
        query_tokens = _tokenize(query)
        print(f"  Query: '{query}'")
        for i, r in enumerate(results, 1):
            snippet = _matching_snippet(r["text"], query_tokens)
            print(f"    {i}. [{r['source']}] '{r['title']}' | bm25={r['bm25_score']}")
            print(f"       '...{snippet}...'\n")

    # ── 3. Semantic query — BM25's blind spot ────────────────────
    print("─" * 60)
    print("Step 3 · Semantic query (where BM25 struggles)\n")

    query = "what were the owner's performance metrics in the most recent review?"
    results = search(index, chunks, query, top_k=3)
    print(f"  Query: '{query}'")
    print("  BM25 can only match literal tokens: 'neural', 'networks', 'store', 'knowledge'")
    print("  It has no concept of meaning — a synonym like 'retain' won't score.\n")
    query_tokens = _tokenize(query)
    for i, r in enumerate(results, 1):
        snippet = _matching_snippet(r["text"], query_tokens)
        print(f"    {i}. [{r['source']}] '{r['title']}' | bm25={r['bm25_score']}")
        print(f"       '...{snippet}...'\n")

    # ── 4. IDF table — rarity = informativeness ──────────────────
    print("─" * 60)
    print("Step 4 · IDF scores — rarity makes a token informative\n")

    probe = ["the", "and", "model", "retrieval", "pnsqc", "associative", "fy26"]
    print(f"  {'Token':<18} {'IDF':>6}   (higher = rarer = more informative)")
    print("  " + "-" * 44)
    for tok in probe:
        idf = round(index.idf.get(tok, 0.0), 4)
        bar = "█" * min(int(idf * 3), 30)
        print(f"  {tok:<18} {idf:>6}   {bar}")

    print("\n  'the' and 'and' are near-zero — matching them is meaningless.")
    print("  'pnsqc' or 'fy26' are high — a single match is strong evidence.")
