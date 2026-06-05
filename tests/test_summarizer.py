"""Tests for summarizer.py — the pure text/id helpers.

generate_summary() calls an LLM, so only the deterministic helpers are tested.
"""
from persona_agent.summarizer import _sample_text, _summary_id


# ── _sample_text ──────────────────────────────────────────────────────────────

def test_sample_text_trims_to_last_sentence_boundary():
    text = "First sentence. Second sentence. Tail without period"
    out = _sample_text(text, n_chars=40)
    # cut at 40 chars lands mid-text; trims back to the last period
    assert out.endswith(".")
    assert out == "First sentence. Second sentence."

def test_sample_text_keeps_raw_cut_when_period_is_too_early():
    # period only near the very start → no good boundary → return raw slice
    text = "Hi. " + "x" * 100
    out = _sample_text(text, n_chars=50)
    assert len(out) == 50  # raw slice, not trimmed back to the early period

def test_sample_text_shorter_than_limit_returned_whole():
    text = "short text no period"
    assert _sample_text(text, n_chars=1000) == text


# ── _summary_id ───────────────────────────────────────────────────────────────

def test_summary_id_has_summary_suffix():
    assert _summary_id("paper", "MyDoc").endswith("_summary")

def test_summary_id_is_chromadb_safe():
    cid = _summary_id("resume", "Jane's CV (2026)!")
    base = cid[: -len("_summary")]
    assert all(ch.isalnum() or ch in "_-" for ch in base)

def test_summary_id_is_stable():
    assert _summary_id("paper", "X") == _summary_id("paper", "X")
