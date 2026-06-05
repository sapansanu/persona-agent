"""
Interactive multi-turn chat with the CRAG agent.

RUN
---
  uv run python scripts/chat.py

Type your question and press Enter. Type 'quit' or Ctrl+C to exit.
Type 'new' to start a fresh conversation (new thread_id).
Type 'history' to see the full conversation so far.
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from persona_agent.graph.app import build_graph

_NODE_LABELS = {
    "contextualize": "contextualizing query",
    "classify":      "classifying",
    "retrieve":      "retrieving",
    "grade":         "grading relevance",
    "rewrite":       "rewriting query",
}

print("\nBuilding graph (loading models, indexes) ...\n")
graph       = build_graph()
thread_id   = str(uuid.uuid4())
turn_count  = 0

print("=" * 60)
print("Personal Knowledge Assistant")
print("=" * 60)
print(f"thread_id: {thread_id}")
print("Commands: 'new' = fresh conversation | 'history' = show turns | 'quit' = exit")
print("─" * 60)

while True:
    try:
        query = input("\nYou: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
        break

    if not query:
        continue

    if query.lower() == "quit":
        print("Goodbye.")
        break

    if query.lower() == "new":
        thread_id  = str(uuid.uuid4())
        turn_count = 0
        print(f"Started new conversation. thread_id: {thread_id}")
        continue

    if query.lower() == "history":
        config  = {"configurable": {"thread_id": thread_id}}
        history = graph.get_state(config).values.get("messages", [])
        if not history:
            print("No history yet.")
        for msg in history:
            role = "You" if msg.__class__.__name__ == "HumanMessage" else "Agent"
            print(f"\n[{role}] {msg.content[:300]}")
        continue

    config  = {"configurable": {"thread_id": thread_id}}
    input_  = {"messages": [HumanMessage(query)], "query": query, "iterations": 0}

    generating = False
    for mode, data in graph.stream(input_, config, stream_mode=["messages", "updates"]):
        if mode == "updates":
            for node in data:
                label = _NODE_LABELS.get(node)
                if label:
                    print(f"  {label}...", flush=True)
        elif mode == "messages":
            chunk, metadata = data
            # The generate node emits TWO kinds of message events: streamed
            # AIMessageChunk tokens (live, as the LLM writes) and one final
            # AIMessage (the value the node returns to state). Printing both
            # duplicates the answer — only print the streaming chunks.
            is_token = chunk.__class__.__name__ == "AIMessageChunk"
            if metadata.get("langgraph_node") == "generate" and is_token and chunk.content:
                if not generating:
                    print("\nAgent: ", end="", flush=True)
                    generating = True
                print(chunk.content, end="", flush=True)

    print()
    turn_count += 1
