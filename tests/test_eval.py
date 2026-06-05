"""Tests for eval.py — the deterministic retrieval metrics (recall@5, MRR).

The faithfulness evaluator calls an LLM judge, so it is not unit-tested here.
"""
from persona_agent.eval import _mrr, _recall_at_5


def _out(*titles):
    return {"chunks": [{"title": t} for t in titles]}

def _ref(*titles):
    return {"relevant_titles": list(titles)}


# ── _recall_at_5 ──────────────────────────────────────────────────────────────

def test_recall_hits_when_expected_title_present():
    res = _recall_at_5(_out("A", "B", "C"), _ref("B"))
    assert res["score"] == 1

def test_recall_misses_when_expected_title_absent():
    res = _recall_at_5(_out("A", "B"), _ref("Z"))
    assert res["score"] == 0

def test_recall_hits_on_any_of_multiple_expected_titles():
    res = _recall_at_5(_out("A", "X"), _ref("Y", "X"))
    assert res["score"] == 1


# ── _mrr ──────────────────────────────────────────────────────────────────────

def test_mrr_is_one_when_first_chunk_is_relevant():
    assert _mrr(_out("A", "B"), _ref("A"))["score"] == 1.0

def test_mrr_is_reciprocal_of_first_relevant_rank():
    # relevant title at position 3 → 1/3
    assert _mrr(_out("X", "Y", "A"), _ref("A"))["score"] == round(1 / 3, 4)

def test_mrr_is_zero_when_no_relevant_chunk():
    assert _mrr(_out("X", "Y"), _ref("A"))["score"] == 0.0

def test_mrr_uses_first_relevant_position_only():
    # relevant at positions 2 and 3 → uses position 2 → 0.5
    assert _mrr(_out("X", "A", "A"), _ref("A"))["score"] == 0.5
