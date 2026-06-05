"""Tests for graph/state.py — the shared state schema."""
from persona_agent.graph.state import MAX_ITERATIONS, State


def test_state_has_expected_fields():
    expected = {
        "messages", "query", "source_filter", "off_topic",
        "documents", "grade", "answer", "iterations",
    }
    assert set(State.__annotations__) == expected

def test_max_iterations_is_a_positive_int():
    assert isinstance(MAX_ITERATIONS, int)
    assert MAX_ITERATIONS >= 1
