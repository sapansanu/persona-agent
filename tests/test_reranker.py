"""Tests for reranker.py — the pure score-ranking helper.

rerank() itself loads a cross-encoder model, so only the deterministic
_rank_by_score helper is unit-tested here.
"""
from persona_agent.reranker import _rank_by_score


def test_rank_by_score_sorts_descending():
    chunks = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    scores = [1.0, 9.0, 5.0]
    ranked = _rank_by_score(chunks, scores, top_k=3)
    assert [r["id"] for r in ranked] == ["b", "c", "a"]

def test_rank_by_score_attaches_rounded_ce_score():
    ranked = _rank_by_score([{"id": "a"}], [3.14159], top_k=1)
    assert ranked[0]["ce_score"] == 3.1416

def test_rank_by_score_respects_top_k():
    chunks = [{"id": str(i)} for i in range(5)]
    scores = [float(i) for i in range(5)]
    ranked = _rank_by_score(chunks, scores, top_k=2)
    assert len(ranked) == 2
    assert ranked[0]["id"] == "4"

def test_rank_by_score_preserves_chunk_fields():
    ranked = _rank_by_score([{"id": "a", "text": "hi"}], [1.0], top_k=1)
    assert ranked[0]["text"] == "hi"

def test_rank_by_score_handles_negative_scores():
    # cross-encoder logits are unbounded and often negative — order still holds
    chunks = [{"id": "a"}, {"id": "b"}]
    ranked = _rank_by_score(chunks, [-8.0, -2.0], top_k=2)
    assert [r["id"] for r in ranked] == ["b", "a"]
