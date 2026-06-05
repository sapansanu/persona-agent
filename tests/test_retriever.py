"""Tests for retriever.py — the pure fusion/filter/expansion helpers.

The full retrieve() needs models (embedder, cross-encoder), so these tests
cover the deterministic helpers that contain the real logic.
"""
from persona_agent.retriever import (
    RRF_K,
    _apply_source_filter,
    _expand_to_section,
    _rrf_fuse,
)


# ── _apply_source_filter ──────────────────────────────────────────────────────

CHUNKS = [
    {"id": "1", "source": "paper"},
    {"id": "2", "source": "resume"},
    {"id": "3", "source": "paper"},
]

def test_source_filter_none_returns_top_k_unfiltered():
    assert _apply_source_filter(CHUNKS, None, top_k=2) == CHUNKS[:2]

def test_source_filter_keeps_only_matching_source():
    out = _apply_source_filter(CHUNKS, {"source": "paper"}, top_k=10)
    assert [c["id"] for c in out] == ["1", "3"]

def test_source_filter_respects_top_k():
    out = _apply_source_filter(CHUNKS, {"source": "paper"}, top_k=1)
    assert len(out) == 1


# ── _rrf_fuse ─────────────────────────────────────────────────────────────────

def test_rrf_rewards_chunks_ranked_high_in_both_lists():
    dense = [{"id": "a"}, {"id": "b"}]
    bm25  = [{"id": "a"}, {"id": "c"}]
    fused = _rrf_fuse(dense, bm25)
    # "a" is rank 1 in both lists → highest RRF score → first
    assert fused[0]["id"] == "a"

def test_rrf_score_formula():
    dense = [{"id": "a"}]      # rank 1 in dense only
    bm25  = []
    fused = _rrf_fuse(dense, bm25)
    assert fused[0]["rrf_score"] == round(1 / (RRF_K + 1), 6)

def test_rrf_deduplicates_across_lists():
    dense = [{"id": "a"}, {"id": "b"}]
    bm25  = [{"id": "a"}]
    fused = _rrf_fuse(dense, bm25)
    assert sorted(c["id"] for c in fused) == ["a", "b"]  # "a" appears once


# ── _expand_to_section ────────────────────────────────────────────────────────

def _chunk(cid, title, heading, idx):
    return {"id": cid, "title": title, "heading": heading, "chunk_index": idx}

def test_two_chunk_section_is_expanded_to_both_siblings():
    all_chunks = [
        _chunk("a0", "doc", "Experience", 0),
        _chunk("a1", "doc", "Experience", 1),  # sibling not in reranked
    ]
    reranked = [all_chunks[0]]
    out = _expand_to_section(reranked, all_chunks)
    assert {c["id"] for c in out} == {"a0", "a1"}

def test_large_section_is_not_expanded():
    all_chunks = [_chunk(f"a{i}", "doc", "BigSection", i) for i in range(5)]
    reranked = [all_chunks[0]]
    out = _expand_to_section(reranked, all_chunks)
    assert [c["id"] for c in out] == ["a0"]  # 5-chunk section stays as-is

def test_summary_chunk_passes_through_unchanged():
    summary = _chunk("s", "doc", "__summary__", -1)
    out = _expand_to_section([summary], [summary])
    assert out == [summary]

def test_expansion_deduplicates():
    all_chunks = [
        _chunk("a0", "doc", "Sec", 0),
        _chunk("a1", "doc", "Sec", 1),
    ]
    # both siblings already in reranked — must not duplicate
    out = _expand_to_section(all_chunks, all_chunks)
    assert len(out) == 2
