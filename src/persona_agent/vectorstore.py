"""
Step 2.3 — Store and query embeddings with ChromaDB

CONCEPT
-------
A vector store holds embeddings alongside their source text and metadata.
At query time it finds the k vectors closest to the query vector using
approximate nearest-neighbour (ANN) search — much faster than comparing
the query to every stored vector one by one.

WHY CHROMADB?
  ✓ Runs in-process — no server to start, no Docker
  ✓ PersistentClient saves the index to disk; survives restarts
  ✓ Metadata filtering: query("RAG", where={"source": "paper"})
  ✗ Single-node only — fine for a personal corpus

  In production you'd use Qdrant or Pinecone for horizontal scale and
  native hybrid (dense + sparse) search. For learning the concepts,
  ChromaDB removes all the operational noise.

DISTANCE METRIC: cosine
  We store unit vectors (normalize_embeddings=True in embedder.py), so
  cosine distance and dot-product distance are equivalent. Cosine is the
  standard for text embeddings.

METADATA
  ChromaDB stores metadata (source, title, heading) alongside each vector.
  This lets us filter results at query time without a separate database.
  The raw text is stored in the 'documents' field so we can return it
  to the LLM without a separate lookup.

RUN
---
  uv run python -m persona_agent.vectorstore
"""
from pathlib import Path

import chromadb

COLLECTION_NAME = "persona"
PERSIST_DIR = Path(__file__).resolve().parents[2] / "data/chroma"


def get_collection(persist_dir: Path = PERSIST_DIR) -> chromadb.Collection:
    """
    Open (or create) the persistent ChromaDB collection.
    The collection lives on disk at data/chroma/ — safe to delete and rebuild.
    """
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(collection: chromadb.Collection, chunks: list[dict], embeddings: list[list[float]]) -> None:
    """
    Upsert chunks into the collection.

    WHY UPSERT (not add)?
    Upsert overwrites a chunk if its ID already exists. This means re-running
    the build script is safe — you won't get duplicates.

    We store everything except 'text' in metadata so it's filterable.
    The 'text' goes into ChromaDB's documents field for retrieval.
    """
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {k: v for k, v in c.items() if k not in ("id", "text")}
            for c in chunks
        ],
    )


def query(
    collection: chromadb.Collection,
    query_embedding: list[float],
    top_k: int = 5,
    where: dict | None = None,
) -> list[dict]:
    """
    Find the top_k most similar chunks to query_embedding.

    Returns a flat list of result dicts — each has 'text', 'score', and
    all the metadata fields (source, title, heading, chunk_index).

    'where' is an optional ChromaDB metadata filter, e.g.:
        where={"source": "paper"}
        where={"source": {"$in": ["paper", "article"]}}

    WHY FLATTEN CHROMADB'S RESPONSE?
    ChromaDB returns results nested in lists-of-lists because it supports
    batched queries. We always query one at a time, so we unwrap that
    nesting here so callers get a simple list.
    """
    kwargs = dict(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    raw = collection.query(**kwargs)

    # IDs are always returned by ChromaDB regardless of the include list
    results = []
    for chunk_id, text, meta, dist in zip(
        raw["ids"][0],
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        results.append({
            "id": chunk_id,
            "text": text,
            "score": round(1 - dist, 4),  # cosine distance → similarity
            **meta,
        })
    return results


if __name__ == "__main__":
    from persona_agent.chunking import chunk_all
    from persona_agent.embedder import embed_documents, embed_query
    from persona_agent.ingest.papers import ingest_papers
    from persona_agent.ingest.articles import ingest_articles
    from persona_agent.ingest.work_history import ingest_work_history

    root = Path(__file__).resolve().parents[2]

    # ── 1. Load all records ──────────────────────────────────────────────────
    print("Loading records from parsed files ...\n")
    records = []
    for source, dir_name in [("paper", "papers"), ("article", "articles"), ("resume", "resume")]:
        d = root / "data/parsed" / dir_name
        for md_file in sorted(d.glob("*.md")):
            records.append({
                "source": source,
                "title": md_file.stem,
                "text": md_file.read_text(encoding="utf-8"),
            })

    print(f"Total documents: {len(records)}\n")

    # ── 2. Chunk ─────────────────────────────────────────────────────────────
    print("Chunking ...\n")
    chunks = chunk_all(records)
    print(f"\nTotal chunks: {len(chunks)}\n")

    # ── 2b. Summarize ─────────────────────────────────────────────────────────
    # One LLM-generated summary per document, stored as a special chunk.
    # Bridges the vocabulary gap between natural-language queries ("accomplishments",
    # "causation") and document content that uses different phrasing.
    print("Generating document summaries ...\n")
    from persona_agent.summarizer import summarize_all
    summaries = summarize_all(records)
    chunks = chunks + summaries
    print(f"\nTotal chunks + summaries: {len(chunks)}\n")

    # ── 3. Embed ─────────────────────────────────────────────────────────────
    print("Embedding chunks ...\n")
    texts = [c["text"] for c in chunks]
    embeddings = embed_documents(texts)

    # ── 4. Store ─────────────────────────────────────────────────────────────
    print("\nStoring in ChromaDB ...\n")
    collection = get_collection()
    add_chunks(collection, chunks, embeddings)
    print(f"Collection '{COLLECTION_NAME}' now has {collection.count()} chunks.")

    # ── 5. Smoke-test query ───────────────────────────────────────────────────
    TEST_QUERIES = ["what projects did the owner work on in the past year?", "how does GenAI impact organizations?", "Why is it important to have observability in your architecture?"]
    for test_query in TEST_QUERIES:
        print(f"\nTest query: '{test_query}'\n")
        q_vec = embed_query(test_query)
        results = query(collection, q_vec, top_k=3)

        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['source']}] '{r['title']}' | {r['heading']} | score={r['score']}")
            print(f"     {r['text'][:150].strip()}")
        print()
