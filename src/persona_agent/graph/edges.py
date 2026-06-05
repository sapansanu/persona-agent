"""
Phase 5 — Conditional edge logic

CONCEPT
-------
In LangGraph, edges connect nodes. There are two kinds:

  Normal edge   — always goes from node A to node B.
  Conditional edge — a Python function reads the state and returns a string
                     that names the next node to run.

This module contains all conditional edge functions. Keeping them in their
own file separates routing logic from node logic — a node decides WHAT to do,
an edge decides WHERE to go next.

EDGES IN THIS GRAPH
  route_after_classify  — after classifying, either proceed to retrieval or
                          go straight to generation for off-topic queries.

  route_after_grade     — after grading, either proceed to generation (docs are
                          relevant) or rewrite the query and retry (not relevant,
                          iterations < MAX) or force generation (retries exhausted).

RUN
---
  uv run python -m persona_agent.graph.edges
"""
from persona_agent.graph.state import MAX_ITERATIONS, State


# ── Conditional edge functions ────────────────────────────────────────────────

def route_after_classify(state: State) -> str:
    """
    If the query is off-topic, skip retrieval and generate a polite decline.
    Otherwise proceed to retrieve.
    """
    if state.get("off_topic"):
        return "generate"
    return "retrieve"


def route_after_grade(state: State) -> str:
    """
    relevant            → generate (documents are good, proceed)
    not_relevant + room → rewrite  (try a different query)
    not_relevant + max  → generate (exhausted retries, generate with a warning)
    """
    if state["grade"] == "relevant":
        return "generate"
    if state["iterations"] < MAX_ITERATIONS:
        return "rewrite"
    return "generate"


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    print("Conditional edge logic — routing table\n")

    cases = [
        ("off-topic query",         {"off_topic": True,  "source_filter": None, "grade": "not_relevant", "iterations": 0}),
        ("normal query",            {"off_topic": False, "source_filter": {"source": "resume"}, "grade": "not_relevant", "iterations": 0}),
        ("relevant docs",           {"off_topic": False, "source_filter": None, "grade": "relevant",     "iterations": 0}),
        ("not relevant, retry ok",  {"off_topic": False, "source_filter": None, "grade": "not_relevant", "iterations": 1}),
        ("not relevant, max hit",   {"off_topic": False, "source_filter": None, "grade": "not_relevant", "iterations": MAX_ITERATIONS}),
    ]

    print(f"  {'Scenario':<30} {'route_after_classify':<22} {'route_after_grade'}")
    print("  " + "-" * 72)
    for label, partial_state in cases:
        s = {
            "messages": [HumanMessage("test")], "query": "test",
            "documents": [], "answer": "", **partial_state,
        }
        after_classify = route_after_classify(s)
        after_grade    = route_after_grade(s)
        print(f"  {label:<30} {after_classify:<22} {after_grade}")

    print(f"\nMAX_ITERATIONS = {MAX_ITERATIONS}")
    print("After that many retries, generate() is forced with an 'insufficient context' note.")
