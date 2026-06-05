"""
Phase 5 — Graph node functions

CONCEPT
-------
A node is a plain Python function with signature:

    def node_name(state: State) -> dict:
        ...
        return {"key": new_value, ...}   # partial state update

LangGraph merges the returned dict into the full state before the next node
runs. A node only needs to return the keys it changed — not the full state.

NODES IN THIS GRAPH
  classify_query   — decide which source to search (or skip retrieval entirely)
  retrieve         — call retriever.retrieve() with optional source filter
  grade_documents  — ask Haiku: are these docs relevant to the query?
  rewrite_query    — ask Haiku: rephrase the query differently
  generate         — ask Sonnet: answer the question from the retrieved context

MODEL STRATEGY
  Haiku for classify / grade / rewrite — cheap binary decisions (~$0.001 each)
  Sonnet for generate — the answer the user actually sees

WHY THIN WRAPPERS?
  Every node delegates to an existing module (retriever.py, embedder.py, etc.).
  Nodes contain no retrieval logic. This means you can improve retrieval in
  Phase 3 modules and the graph immediately benefits without touching any node.

RUN
---
  uv run python -m persona_agent.graph.nodes
"""
from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from persona_agent.graph.state import MAX_ITERATIONS, State
from persona_agent.retriever import retrieve

# ── Models ────────────────────────────────────────────────────────────────────

_haiku  = ChatAnthropic(model="claude-haiku-4-5-20251001",  max_tokens=256,  temperature=0)
_sonnet = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=1024, temperature=0.3)

# ── Nodes ─────────────────────────────────────────────────────────────────────

def contextualize_query(state: State) -> dict:
    """
    Rewrite a follow-up question into a standalone query using conversation history.

    WHY: Retrieval operates on `state["query"]` alone — it never sees `messages`.
    A pronoun ("his", "that", "it") or implicit reference ("what about the paper?")
    has no lexical or semantic signal for BM25 or dense retrieval. The retriever
    searches for "his" and finds nothing.

    This node rewrites the query so every reference is explicit before retrieval
    runs. First turn passes through unchanged (no history to resolve against).

    Example:
      History : "What did the owner work on at [Company]?"
      Follow-up: "What were their FY26 accomplishments?"
      Rewritten: "What were the owner's FY26 accomplishments at [Company]?"
    """
    messages = state["messages"]
    if len(messages) <= 1:
        return {}  # first turn — nothing to resolve

    history = "\n".join(
        f"{'User' if m.__class__.__name__ == 'HumanMessage' else 'Assistant'}: {m.content[:300]}"
        for m in messages[:-1][-4:]  # last 4 turns is enough context
    )
    prompt = (
        "Rewrite the follow-up question as a fully self-contained question "
        "that can be understood without reading the conversation history. "
        "Resolve all pronouns and implicit references. "
        "If the question is already standalone, return it unchanged.\n\n"
        f"Conversation history:\n{history}\n\n"
        f"Follow-up question: {state['query']}\n\n"
        "Standalone question:"
    )
    standalone = _haiku.invoke(prompt).content.strip()
    return {"query": standalone}


def classify_query(state: State) -> dict:
    """
    Classify the query to set an optional source filter and detect out-of-scope.

    WHY: Source filtering reduces the candidate pool from 386 chunks to ~50 for
    targeted queries. A question about research papers shouldn't compete against
    resume bullet points. Classification also lets us skip retrieval entirely for
    chitchat or greetings that don't need the knowledge base.
    """
    query = state["query"]
    prompt = (
        "Classify this query into exactly one category. Reply with only the category name.\n\n"
        "Categories:\n"
        "  paper    — about research papers, academic work, JAIR, PNSQC, publications\n"
        "  resume   — about work experience, job roles, companies, skills, projects, FY self-evals\n"
        "  article  — about published articles, blog posts, DevOps, observability, personalization\n"
        "  general  — spans multiple sources or cannot be classified above\n"
        "  off_topic — chitchat, greetings, questions unrelated to this personal knowledge base\n\n"
        f"Query: {query}"
    )
    result   = _haiku.invoke(prompt).content.strip().lower()
    category = result if result in ("paper", "resume", "article", "general", "off_topic") else "general"

    source_filter = {"source": category} if category in ("paper", "resume", "article") else None
    return {
        "source_filter": source_filter,
        "off_topic": category == "off_topic",
        "grade": "not_relevant",
    }


def make_retrieve_node(components: dict):
    """
    Factory that returns a LangGraph-compatible retrieve node.

    WHY A FACTORY?
    LangGraph nodes must have signature (state) -> dict — no extra arguments.
    We need `components` (BM25 index, ChromaDB collection, cross-encoder) at
    call time but can't pass them as arguments. A closure captures them once
    at graph-build time and the returned function has the right signature.

    This is the standard LangGraph pattern for nodes with external dependencies
    (database connections, model objects, API clients).
    """
    def retrieve_node(state: State) -> dict:
        docs = retrieve(components, state["query"], source_filter=state["source_filter"])
        return {"documents": docs}
    return retrieve_node


def grade_documents(state: State) -> dict:
    """
    Ask Haiku: are these retrieved documents relevant to the query?

    WHY: Our eval showed ~7% recall failure. Without grading, the LLM receives
    irrelevant context and generates a fluent-but-wrong answer — the worst
    failure mode. A cheap Haiku call here prevents that before generation.

    Returns grade="relevant" or "not_relevant".
    "not_relevant" triggers rewrite_query → retrieve again (up to MAX_ITERATIONS).
    """
    query    = state["query"]
    snippets = "\n\n".join(
        f"[{c['source']}] {c['title']}: {c['text'][:200]}"
        for c in state["documents"]
    )
    prompt = (
        f"Query: {query}\n\n"
        f"Retrieved documents:\n{snippets}\n\n"
        "Are these documents relevant to answering the query?\n"
        "Reply with exactly 'relevant' or 'not_relevant'."
    )
    result = _haiku.invoke(prompt).content.strip().lower()
    # Match the explicit negative phrase only. A bare "not" substring check is
    # unsafe — it matches "notable", "another", "cannot", "note", so any reply
    # that affirms relevance using such a word would flip to not_relevant and
    # trigger a needless rewrite loop. Default to relevant unless the judge
    # explicitly says otherwise.
    is_negative = "not_relevant" in result or "not relevant" in result
    grade = "not_relevant" if is_negative else "relevant"
    return {"grade": grade}


def rewrite_query(state: State) -> dict:
    """
    Ask Haiku to rephrase the query using different vocabulary.

    WHY: Retrieval failures are often vocabulary gaps — the query uses a word
    that never appears in the right document ("accomplishments" vs "progressive
    onboarding"). Haiku rephrases using synonyms or a more specific framing,
    giving the retriever a second chance to find the right content.
    """
    prompt = (
        "The following query failed to retrieve relevant documents from a personal "
        "knowledge base of personal research papers, work history, and articles.\n\n"
        f"Original query: {state['query']}\n\n"
        "Rewrite it using different vocabulary or a more specific framing. "
        "Return only the rewritten query, nothing else."
    )
    new_query = _haiku.invoke(prompt).content.strip()
    return {
        "query":      new_query,
        "iterations": state["iterations"] + 1,
    }


def generate(state: State) -> dict:
    """
    Ask Sonnet to answer the query from the retrieved context.

    WHY SONNET HERE: This is the answer the user actually reads. Sonnet produces
    more fluent, well-structured answers than Haiku. We use Haiku for the cheap
    routing/grading decisions and save Sonnet for the one call that matters.

    The context includes the full conversation history (state["messages"]) so
    Sonnet can handle follow-up questions coherently.
    """
    # Strip summary chunks — they helped retrieval find this document,
    # but now that content chunks are present they only add noise to generation.
    # state["documents"] is absent on the off-topic path (retrieval was skipped)
    content_chunks = [c for c in state.get("documents", []) if c["heading"] != "__summary__"]
    context = "\n\n---\n\n".join(c["text"] for c in content_chunks)

    insufficient = (
        state["grade"] == "not_relevant" and state["iterations"] >= MAX_ITERATIONS
    )
    system = (
        "You are a knowledgeable assistant with access to a personal "
        "knowledge base: research papers, work history, and published articles. "
        "Answer based on the provided context. Be concise and attribute your "
        "answer to the source document by its title. "
        "Do NOT include author names, affiliations, or publication metadata "
        "(journal, year, venue) unless the user explicitly asks for them — "
        "focus on the substance of the answer.\n\n"
        + (
            "NOTE: The retrieved context may not fully address the query. "
            "Answer as best you can and be transparent about any gaps.\n\n"
            if insufficient else ""
        )
        + f"Context:\n{context}"
    )

    messages = [SystemMessage(system)] + list(state["messages"])
    answer   = _sonnet.invoke(messages).content
    return {
        "answer":   answer,
        "messages": [AIMessage(answer)],
    }


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from persona_agent.retriever import build

    print("=" * 60)
    print("Graph Nodes — standalone demo")
    print("=" * 60)

    print("\nLoading retrieval components ...\n")
    components = build()

    TEST_QUERY = "What did the owner work on at their most recent company before current role?"

    initial_state: State = {
        "messages":      [HumanMessage(TEST_QUERY)],
        "query":         TEST_QUERY,
        "source_filter": None,
        "documents":     [],
        "grade":         "not_relevant",
        "answer":        "",
        "iterations":    0,
    }

    print(f"Query: '{TEST_QUERY}'\n")

    # ── Step through each node manually ───────────────────────────────────────
    print("── Node 1: classify_query ──────────────────")
    state = {**initial_state, **classify_query(initial_state)}
    print(f"  source_filter = {state['source_filter']}\n")

    print("── Node 2: retrieve_node ───────────────────")
    retrieve_node = make_retrieve_node(components)
    state = {**state, **retrieve_node(state)}
    print(f"  retrieved {len(state['documents'])} chunks")
    for c in state["documents"][:3]:
        print(f"    [{c['source']}] {c['title']} | {c['heading'][:50]}")
    print()

    print("── Node 3: grade_documents ─────────────────")
    state = {**state, **grade_documents(state)}
    print(f"  grade = {state['grade']}\n")

    if state["grade"] == "not_relevant":
        print("── Node 4: rewrite_query ───────────────────")
        state = {**state, **rewrite_query(state)}
        print(f"  rewritten query = '{state['query']}'\n")

        state = {**state, **retrieve_node(state)}
        state = {**state, **grade_documents(state)}
        print(f"  grade after retry = {state['grade']}\n")

    print("── Node 5: generate ────────────────────────")
    state = {**state, **generate(state)}
    print(f"\nFinal answer:\n{state['answer']}")
