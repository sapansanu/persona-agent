"""
Phase 5 — Graph state definition

CONCEPT
-------
In LangGraph every node receives the full State and returns a partial State
(only the keys it changed). LangGraph merges the partial update into the
running state before calling the next node. This means:

  - Nodes are pure functions: State → partial State
  - No node needs to know what other nodes produced unless it reads those keys
  - The full conversation history is always available to any node

WHY TypedDict OVER A PLAIN dict?
  TypedDict gives you IDE autocomplete and static type checking across all nodes.
  If a node returns {"documens": ...} (typo), your linter catches it immediately
  rather than silently passing None to the next node at runtime.

FIELD DESIGN
  messages    — full conversation history (HumanMessage / AIMessage list).
                LangGraph's add_messages reducer appends new messages rather
                than replacing the list, so multi-turn history accumulates
                automatically.

  query       — the current working query. Starts as the user's message text.
                The rewrite_query node may update this to a rephrased version
                without touching the original message in `messages`.

  source_filter — optional ChromaDB `where` clause set by the classifier node.
                  e.g. {"source": "resume"} or None for full-corpus search.

  documents   — retrieved chunks from retriever.py. Passed to both the grading
                node and the generation node.

  grade       — "relevant" or "not_relevant". Set by the grade_documents node.
                The conditional edge reads this to decide: generate or rewrite?

  answer      — final generated answer. Set by the generate node.

  iterations  — retry counter. Incremented each time rewrite_query runs.
                Caps the CRAG loop at MAX_ITERATIONS to prevent infinite retries.

RUN
---
  uv run python -m persona_agent.graph.state
"""
from typing import Annotated, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

MAX_ITERATIONS = 2  # max retrieval retries before forcing generation


class State(TypedDict):
    messages:      Annotated[list[BaseMessage], add_messages]
    query:         str
    source_filter: dict | None
    off_topic:     bool
    documents:     list[dict]
    grade:         Literal["relevant", "not_relevant"]
    answer:        str
    iterations:    int


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    print("State schema\n")
    for field, annotation in State.__annotations__.items():
        print(f"  {field:<16} {annotation}")

    print("\nExample initial state:")
    initial: State = {
        "messages":      [HumanMessage("What research papers have been published?")],
        "query":         "What research papers have been published?",
        "source_filter": None,
        "documents":     [],
        "grade":         "not_relevant",
        "answer":        "",
        "iterations":    0,
    }
    for k, v in initial.items():
        print(f"  {k:<16} {repr(v)[:80]}")

    print(
        "\nadd_messages reducer: new messages are appended, not replaced.\n"
        "This means LangGraph accumulates conversation history automatically\n"
        "without any node explicitly managing the list."
    )
