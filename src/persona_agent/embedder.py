"""
Step 2.2 — Text → embedding vectors

CONCEPT
-------
An embedding is a fixed-size list of numbers (a vector) that represents the
meaning of a piece of text. Two texts with similar meaning end up close
together in vector space. Retrieval works by finding the vectors closest to
the query vector — "close" meaning small cosine distance.

WHY BGE-SMALL-EN-V1.5?
  BGE (Beijing General Embeddings) models are trained specifically for
  retrieval — not just semantic similarity. The difference matters:
  a similarity model asks "are these paraphrases?", a retrieval model asks
  "does this passage answer this question?" — which is what we need.

  ✓ 384 dimensions — compact, fast
  ✓ Runs on CPU, no GPU needed
  ✓ Local — your data never leaves the machine
  ✓ normalize_embeddings=True gives unit vectors, so dot product = cosine similarity
  ✗ First run downloads ~130MB model weights from HuggingFace

QUERY PREFIX — the most important BGE detail
  BGE-small was fine-tuned with a specific instruction prefix on queries:
    "Represent this sentence for searching relevant passages: "
  Documents (the chunks we index) do NOT get this prefix.
  Using the wrong prefix — or none — measurably degrades recall.
  We bake this asymmetry into embed_query vs embed_documents so the caller
  never has to think about it.

BATCHING
  Embedding one text at a time is slow. We pass the full list to
  model.encode() so sentence-transformers can batch internally.

RUN
---
  uv run python -m persona_agent.embedder
"""
from pathlib import Path

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Module-level cache — the model is ~130MB, we only want to load it once.
_model: SentenceTransformer | None = None


def load_model() -> SentenceTransformer:
    """
    Load (and cache) the BGE-small model.
    First call downloads weights from HuggingFace (~130MB, one-time).
    Subsequent calls return the cached instance immediately.
    """
    global _model
    if _model is None:
        print(f"  Loading model '{MODEL_NAME}' (first run downloads ~130MB) ...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of document chunks.
    No instruction prefix — BGE documents are encoded as plain text.
    Returns a list of 384-dimensional unit vectors.
    """
    model = load_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """
    Embed a single search query.
    Prepends the BGE instruction prefix — this is what makes query-document
    asymmetry work. Skipping this prefix reduces retrieval quality noticeably.
    """
    model = load_model()
    vector = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    return vector.tolist()


if __name__ == "__main__":
    print("Embedding smoke test\n")

    sample_texts = [
        "Retrieval-augmented generation combines search with language models.",
        "BM25 is a bag-of-words ranking function used in information retrieval.",
    ]
    sample_query = "which function is used to rank documents?"

    print("Embedding 2 sample documents ...")
    doc_vecs = embed_documents(sample_texts)

    print(f"\nDocument vector shape: {len(doc_vecs)} × {len(doc_vecs[0])}")
    print(f"First 8 values of doc[0]: {[round(v, 4) for v in doc_vecs[0][:8]]}")

    print("\nEmbedding query ...")
    q_vec = embed_query(sample_query)
    print(f"Query vector shape: {len(q_vec)}")

    # Cosine similarity = dot product of unit vectors
    dot = sum(a * b for a, b in zip(q_vec, doc_vecs[0]))
    print(f"\nCosine similarity (query vs doc[0]): {dot:.4f}")
    dot2 = sum(a * b for a, b in zip(q_vec, doc_vecs[1]))
    print(f"Cosine similarity (query vs doc[1]): {dot2:.4f}")
    print("\n(Higher = more similar. Both should be > 0.5 for on-topic texts.)")
