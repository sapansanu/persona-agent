"""
Phase 4 — MCP server

CONCEPT
-------
MCP (Model Context Protocol) lets an MCP host — Claude Desktop, an IDE, any
MCP client — call external tools mid-conversation. This server exposes the
whole CRAG pipeline as a single tool: the host sends a question, the tool runs
contextualize → classify → retrieve → grade → generate, and returns the answer.

The host (Claude Desktop) is the conversational agent. This tool is a stateless
retrieval service: each call is independent, runs a fresh graph thread, and
returns a grounded answer the host weaves into its reply. Multi-turn memory
lives in the host, not here — so we use a fresh thread_id per call to avoid
leaking context between unrelated questions.

WHY ONE TOOL, NOT THREE?
  The graph already classifies each query and routes it to the right source
  (papers / work history / articles). Splitting into search_papers /
  search_resume / search_articles would push routing onto the host, duplicating
  logic the pipeline already does better.

STDOUT HYGIENE (the one non-obvious thing)
  An MCP stdio server speaks JSON-RPC over stdout. Any stray print() to stdout
  corrupts the protocol and the host disconnects. Our model loading and chunking
  code prints progress to stdout, so we redirect that to stderr while building
  the graph and while running each query.

RUN
---
  # Build the index first (one-time):
  uv run python scripts/build_index.py

  # Then register this server with Claude Desktop (see README), or smoke-test:
  uv run python -m persona_agent.mcp_server
"""
import sys
import uuid
from contextlib import redirect_stdout

from mcp.server.fastmcp import FastMCP

# Build the graph once at startup. Model loading and chunking print progress to
# stdout — redirect to stderr so they never reach the JSON-RPC channel.
with redirect_stdout(sys.stderr):
    from persona_agent.graph.app import ask, build_graph
    _graph = build_graph()

mcp = FastMCP("persona-agent")


@mcp.tool()
def ask_personal_knowledge(query: str) -> str:
    """Answer a question from the owner's personal knowledge base.

    The knowledge base contains the owner's published research papers,
    work history and self-evaluations, and published technical articles.
    Use this for questions about the owner's research, career, projects,
    skills, education, or written work.

    Args:
        query: A natural-language question about the owner's papers,
            work history, or articles.

    Returns:
        A grounded answer synthesized from the most relevant documents,
        or a note that the knowledge base does not contain the answer.
    """
    # Fresh thread per call — each tool invocation is independent.
    # Redirect stdout so any pipeline print() never corrupts JSON-RPC.
    with redirect_stdout(sys.stderr):
        return ask(_graph, query, thread_id=str(uuid.uuid4()))


if __name__ == "__main__":
    # Default transport is stdio — what Claude Desktop launches.
    mcp.run()
