"""Tests for graph/edges.py — conditional routing logic."""
from persona_agent.graph.edges import route_after_classify, route_after_grade
from persona_agent.graph.state import MAX_ITERATIONS


def _state(**overrides):
    base = {
        "off_topic": False,
        "source_filter": None,
        "grade": "not_relevant",
        "iterations": 0,
    }
    base.update(overrides)
    return base


# ── route_after_classify ──────────────────────────────────────────────────────

def test_off_topic_skips_retrieval():
    assert route_after_classify(_state(off_topic=True)) == "generate"

def test_on_topic_goes_to_retrieve():
    assert route_after_classify(_state(off_topic=False)) == "retrieve"

def test_source_filter_set_still_retrieves():
    # a filtered (paper/resume/article) query is on-topic and must retrieve
    s = _state(off_topic=False, source_filter={"source": "paper"})
    assert route_after_classify(s) == "retrieve"


# ── route_after_grade ─────────────────────────────────────────────────────────

def test_relevant_docs_go_to_generate():
    assert route_after_grade(_state(grade="relevant")) == "generate"

def test_not_relevant_with_retries_left_rewrites():
    s = _state(grade="not_relevant", iterations=0)
    assert route_after_grade(s) == "rewrite"

def test_not_relevant_at_max_iterations_forces_generate():
    s = _state(grade="not_relevant", iterations=MAX_ITERATIONS)
    assert route_after_grade(s) == "generate"

def test_relevant_short_circuits_even_at_max_iterations():
    s = _state(grade="relevant", iterations=MAX_ITERATIONS)
    assert route_after_grade(s) == "generate"
