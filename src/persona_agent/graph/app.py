"""
Phase 5 — Graph assembly and entry point

CONCEPT
-------
This module assembles nodes and edges into a compiled LangGraph StateGraph.
The graph is the complete Corrective RAG agent:

  classify_query
      │
      ├── off_topic ──────────────────────────────► generate ──► END
      │
      ▼
  retrieve
      │
      ▼
  grade_documents
      │
      ├── relevant ───────────────────────────────► generate ──► END
      ├── not_relevant + iterations < MAX ────────► rewrite ──► retrieve
      └── not_relevant + iterations >= MAX ───────► generate ──► END

WHAT COMPILE() DOES
  graph.compile() validates the graph (checks all edges point to real nodes,
  all conditional edges have valid return values) and returns an executable
  object with .invoke(), .stream(), and .astream_events() methods.
  The checkpointer is injected here — the graph definition is reusable with
  any backend (MemorySaver, SqliteSaver, PostgresSaver).

WHY SqliteSaver?
  Persists conversation history across restarts. For a personal knowledge
  assistant you want to ask follow-up questions in a new terminal session.
  One SQLite file at data/memory.db — safe to delete to reset all history.

  In production you'd swap to langgraph_postgres.PostgresSaver for horizontal
  scaling. The graph code does not change.

THREAD ID
  LangGraph uses thread_id to separate conversations. Think of it as a
  session ID. Use the same thread_id to continue a conversation; use a new
  one to start fresh. The checkpointer stores state per thread_id.

RUN
---
  uv run python -m persona_agent.graph.app
"""
from pathlib import Path

from dotenv import load_dotenv
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

load_dotenv()

from persona_agent.graph.edges import route_after_classify, route_after_grade
from persona_agent.graph.nodes import (
    classify_query,
    contextualize_query,
    generate,
    grade_documents,
    make_retrieve_node,
    rewrite_query,
)
from persona_agent.graph.state import State
from persona_agent.retriever import build

MEMORY_DB = Path(__file__).resolve().parents[3] / "data/memory.db"


# ── Public API ────────────────────────────────────────────────────────────────

def build_graph(components: dict | None = None):
    """
    Build and compile the CRAG graph.

    components: pre-built retrieval components from retriever.build().
    Pass None to build them here (convenient for the demo, slow for servers
    that want to build once and reuse).
    """
    if components is None:
        components = build()

    sg = StateGraph(State)

    sg.add_node("contextualize", contextualize_query)
    sg.add_node("classify",      classify_query)
    sg.add_node("retrieve",      make_retrieve_node(components))
    sg.add_node("grade",         grade_documents)
    sg.add_node("rewrite",       rewrite_query)
    sg.add_node("generate",      generate)

    sg.add_edge(START,           "contextualize")
    sg.add_edge("contextualize", "classify")
    sg.add_conditional_edges("classify", route_after_classify, {"retrieve": "retrieve", "generate": "generate"})
    sg.add_edge("retrieve",  "grade")
    sg.add_conditional_edges("grade", route_after_grade, {"generate": "generate", "rewrite": "rewrite"})
    sg.add_edge("rewrite",   "retrieve")
    sg.add_edge("generate",  END)

    # SqliteSaver.from_conn_string() is a context manager — it closes the
    # connection on exit, which would break a long-running server.
    # Instead, open the connection directly so it lives as long as the graph.
    conn         = sqlite3.connect(str(MEMORY_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return sg.compile(checkpointer=checkpointer)


def ask(graph, query: str, thread_id: str = "default") -> str:
    """
    Send a query to the graph and return the answer.
    thread_id isolates conversation history — same id continues a conversation.
    """
    from langchain_core.messages import HumanMessage

    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(query)], "query": query, "iterations": 0},
        config=config,
    )
    return result["answer"]


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("CRAG Graph — standalone demo")
    print("=" * 60)

    print("\nBuilding graph ...\n")
    graph = build_graph()
    print("  Graph compiled.\n")

    # ── Single-turn queries ───────────────────────────────────────
    print("─" * 60)
    print("Single-turn queries\n")

    for query in [
        "What role did the owner hold at their previous company?",
        "What are the main findings of the most recent research paper?",
        "Hello, how are you?",
    ]:
        print(f"Q: {query}")
        answer = ask(graph, query, thread_id="demo-single")
        print(f"A: {answer[:300]}")
        print()

    # ── Multi-turn conversation ───────────────────────────────────
    print("─" * 60)
    print("Multi-turn conversation (same thread_id = shared memory)\n")

    turns = [
        "What were the key accomplishments in the most recent self-evaluation?",
        "What tools were used for that?",
    ]
    for query in turns:
        print(f"Q: {query}")
        answer = ask(graph, query, thread_id="demo-multi")
        print(f"A: {answer[:300]}")
        print()

    # ── Show conversation history ─────────────────────────────────
    print("─" * 60)
    print("Conversation history stored in SqliteSaver\n")
    config  = {"configurable": {"thread_id": "demo-multi"}}
    history = graph.get_state(config).values.get("messages", [])
    for msg in history:
        role = "Human" if msg.__class__.__name__ == "HumanMessage" else "AI"
        print(f"  [{role}] {msg.content[:120]}")
