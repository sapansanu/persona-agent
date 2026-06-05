"""Tests for embedder.py — BGE embeddings.

These load the real (locally cached) BGE-small model, so they are slower than
the pure-logic tests but verify the contract retrieval depends on: 384-dim
unit vectors and query/document prefix asymmetry.
"""
import math

import pytest

from persona_agent.embedder import embed_documents, embed_query


@pytest.fixture(scope="module")
def doc_vectors():
    return embed_documents(["retrieval augmented generation", "bm25 ranking"])


def test_embedding_dimension_is_384(doc_vectors):
    assert len(doc_vectors[0]) == 384

def test_embeddings_are_unit_normalized(doc_vectors):
    norm = math.sqrt(sum(v * v for v in doc_vectors[0]))
    assert norm == pytest.approx(1.0, abs=1e-3)

def test_embed_query_returns_single_vector():
    vec = embed_query("what is bm25?")
    assert len(vec) == 384

def test_query_and_document_encodings_differ():
    # embed_query prepends the BGE instruction prefix; embed_documents does not,
    # so the same text must encode differently.
    text = "associative memory in transformers"
    q = embed_query(text)
    d = embed_documents([text])[0]
    cosine = sum(a * b for a, b in zip(q, d))
    assert cosine < 0.999  # related but not identical
