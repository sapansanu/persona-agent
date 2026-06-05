"""Tests for bm25_index.py — tokenization, ranking, and snippet extraction."""
from persona_agent.bm25_index import (
    _matching_snippet,
    _rank_results,
    _tokenize,
    build_index,
    search,
)


# ── _tokenize ─────────────────────────────────────────────────────────────────

def test_tokenize_lowercases_and_splits_on_punctuation():
    assert _tokenize("RAG, BM25!") == ["rag", "bm25"]

def test_tokenize_keeps_alphanumerics():
    assert _tokenize("PNSQC 2025") == ["pnsqc", "2025"]

def test_tokenize_empty_string():
    assert _tokenize("") == []


# ── _rank_results ─────────────────────────────────────────────────────────────

def test_rank_results_sorts_descending_and_drops_zero_scores():
    chunks = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    scores = [0.0, 5.0, 2.0]
    ranked = _rank_results(scores, chunks, top_k=10)
    assert [r["id"] for r in ranked] == ["b", "c"]  # zero-score "a" dropped
    assert ranked[0]["bm25_score"] == 5.0

def test_rank_results_respects_top_k():
    chunks = [{"id": str(i)} for i in range(5)]
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    ranked = _rank_results(scores, chunks, top_k=2)
    assert len(ranked) == 2
    assert ranked[0]["id"] == "4"  # highest score


# ── build_index + search (integration) ────────────────────────────────────────

CORPUS = [
    {"id": "1", "text": "BM25 is a sparse retrieval ranking function"},
    {"id": "2", "text": "Dense embeddings capture semantic meaning"},
    {"id": "3", "text": "The PNSQC 2025 paper covers layout validation"},
]

def test_search_finds_exact_term_match():
    index = build_index(CORPUS)
    results = search(index, CORPUS, "PNSQC 2025", top_k=3)
    assert results[0]["id"] == "3"

def test_search_returns_empty_when_no_tokens_match():
    index = build_index(CORPUS)
    results = search(index, CORPUS, "quantum chromodynamics", top_k=3)
    assert results == []

def test_search_attaches_bm25_score():
    index = build_index(CORPUS)
    results = search(index, CORPUS, "retrieval", top_k=3)
    assert "bm25_score" in results[0]
    assert results[0]["bm25_score"] > 0


# ── _matching_snippet ─────────────────────────────────────────────────────────

def test_matching_snippet_centers_on_query_token():
    text = "a" * 300 + " CIENA " + "b" * 300
    snippet = _matching_snippet(text, ["ciena"], window=100)
    assert "CIENA" in snippet

def test_matching_snippet_falls_back_to_start_when_no_match():
    text = "hello world this is the beginning"
    snippet = _matching_snippet(text, ["missing"], window=20)
    assert snippet.startswith("hello")
