"""Tests for vectorstore.py — add/query roundtrip against a temp ChromaDB.

Uses a temporary persist dir and tiny hand-made embeddings so the test is
fast and offline (no embedding model needed).
"""
import pytest

from persona_agent.vectorstore import add_chunks, get_collection, query


@pytest.fixture
def collection(tmp_path):
    return get_collection(persist_dir=tmp_path / "chroma")


CHUNKS = [
    {"id": "p1", "text": "alpha", "source": "paper",  "title": "A", "heading": "h1"},
    {"id": "r1", "text": "beta",  "source": "resume", "title": "B", "heading": "h2"},
]
# unit vectors pointing along two axes (cosine space)
EMBEDDINGS = [[1.0, 0.0], [0.0, 1.0]]


def test_add_then_query_returns_nearest(collection):
    add_chunks(collection, CHUNKS, EMBEDDINGS)
    results = query(collection, [1.0, 0.0], top_k=1)
    assert results[0]["id"] == "p1"
    assert results[0]["text"] == "alpha"

def test_query_includes_id_and_metadata(collection):
    add_chunks(collection, CHUNKS, EMBEDDINGS)
    r = query(collection, [1.0, 0.0], top_k=1)[0]
    assert r["source"] == "paper"
    assert r["title"] == "A"
    assert "score" in r

def test_query_score_is_high_for_identical_vector(collection):
    add_chunks(collection, CHUNKS, EMBEDDINGS)
    r = query(collection, [1.0, 0.0], top_k=1)[0]
    assert r["score"] == pytest.approx(1.0, abs=1e-4)  # cosine sim ~1

def test_where_filter_restricts_by_source(collection):
    add_chunks(collection, CHUNKS, EMBEDDINGS)
    # query nearest to the paper vector, but filter to resume only
    results = query(collection, [1.0, 0.0], top_k=5, where={"source": "resume"})
    assert [r["id"] for r in results] == ["r1"]

def test_upsert_is_idempotent(collection):
    add_chunks(collection, CHUNKS, EMBEDDINGS)
    add_chunks(collection, CHUNKS, EMBEDDINGS)  # re-adding must not duplicate
    assert collection.count() == 2
