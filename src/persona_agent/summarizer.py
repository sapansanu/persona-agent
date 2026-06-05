"""
Step 3.5 — LLM-generated document summary chunks

CONCEPT
-------
A retrieval gap exists when a query uses vocabulary that never appears in any
chunk of the right document. Example:

  Query:    "What were the owner's FY25 accomplishments?"
  Document: self_evaluation_fy25.docx
  Headings: "Progressive onboarding", "POC for dynamic GTKM apps", "Agentic AI"

The word "accomplishments" appears nowhere in the document. Dense retrieval
misses it because the BGE embedding can't bridge vocabulary it hasn't seen.
BM25 misses it because the token doesn't exist. The right document is invisible.

FIX: Generate one short LLM summary per document at index time and store it as
a special chunk. The summary is written in query-friendly language — the kind
of natural-language description a person would use when searching. Because the
summary IS indexed, dense retrieval can now match it:

  Summary: "This document is the owner's FY25 self-evaluation, covering key
            project accomplishments and performance metrics for fiscal year 2025."

  Query:   "What were the owner's FY25 accomplishments?"  →  MATCH ✓

The summary chunk pulls the right document into the RRF candidate pool. The
cross-encoder then picks the best content chunk from that document for the
final answer — so the LLM never has to answer from the summary alone.

WHY GENERATE AT INDEX TIME (NOT QUERY TIME)?
  Generating at query time is HyDE (Hypothetical Document Embeddings) — you
  ask the LLM to invent what a good answer would look like and embed that.
  HyDE is expensive (one LLM call per query) and unreliable (hallucinated
  hypotheticals can mislead retrieval).

  Index-time summaries are cheaper (one LLM call per document, done once),
  deterministic, and human-reviewable — you can inspect and fix any bad summary
  without re-running the whole pipeline.

WHY NOT JUST USE THE DOCUMENT TITLE?
  Titles are often opaque: "self_evaluation_fy26.docx.md" says nothing
  about agentic AI or LLM eval harnesses. A summary describes WHAT IS INSIDE.

RUN
---
  uv run python -m persona_agent.summarizer
"""
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

SUMMARY_MODEL = "claude-haiku-4-5-20251001"
_llm = ChatAnthropic(model=SUMMARY_MODEL, max_tokens=200, temperature=0)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_summary(record: dict) -> dict:
    """
    Call the LLM to write a query-friendly description of the document.
    Returns a chunk dict with chunk_index=-1 and heading='__summary__'.
    Store this in ChromaDB alongside the regular chunks.
    """
    summary_text = _llm.invoke(_build_prompt(record)).content.strip()
    return {
        "id":          _summary_id(record["source"], record["title"]),
        "source":      record["source"],
        "title":       record["title"],
        "heading":     "__summary__",
        "chunk_index": -1,
        "text":        summary_text,
    }


def summarize_all(records: list[dict]) -> list[dict]:
    """Generate one summary chunk for every record. Returns a flat list."""
    summaries = []
    for record in records:
        chunk = generate_summary(record)
        summaries.append(chunk)
        print(f"  [{record['source']}] '{record['title']}'")
        print(f"    → {chunk['text'][:120]}...")
    return summaries


# ── Private helpers ───────────────────────────────────────────────────────────

def _build_prompt(record: dict) -> str:
    """
    Build the generation prompt.
    We sample the first 1500 chars — enough to capture title, authors, abstract,
    and opening sections without sending the full document to the LLM.
    """
    sample = _sample_text(record["text"], n_chars=1500)
    return (
        "You are building a search index for a personal knowledge base.\n\n"
        f"Document type : {record['source']}\n"
        f"Document title: {record['title']}\n\n"
        f"Content sample:\n{sample}\n\n"
        "Write a 2-3 sentence description of this document in plain English. "
        "Use the vocabulary someone would naturally use when searching for it. "
        "Include: who created it, what type of document it is, the key topics "
        "or projects it covers, and any important names, companies, or dates. "
        "Write only the description — no preamble, no bullet points."
    )


def _sample_text(text: str, n_chars: int) -> str:
    """Return the first n_chars of text, trimmed to a clean sentence boundary."""
    sample = text[:n_chars]
    last_period = sample.rfind(".")
    return sample[: last_period + 1] if last_period > n_chars // 2 else sample


def _summary_id(source: str, title: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{source}_{title}")[:60]
    return f"{safe}_summary"


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from persona_agent.bm25_index import load_all_chunks

    print("=" * 60)
    print("Document Summarizer — standalone demo")
    print("=" * 60)

    # Reconstruct records from parsed files (summaries need full doc text)
    root = Path(__file__).resolve().parents[2]
    records = []
    for source, dir_name in [("paper", "papers"), ("article", "articles"), ("resume", "resume")]:
        for md_file in sorted((root / "data/parsed" / dir_name).glob("*.md")):
            records.append({
                "source": source,
                "title":  md_file.stem,
                "text":   md_file.read_text(encoding="utf-8"),
            })

    print(f"\nGenerating summaries for {len(records)} documents ...\n")
    t0 = time.perf_counter()
    summaries = summarize_all(records)
    print(f"\n{len(summaries)} summaries generated in {time.perf_counter() - t0:.1f}s")

    # ── Show which previously-failing queries now have a match ────
    print("\n" + "─" * 60)
    print("Queries that previously missed — summary coverage check\n")

    failing_queries = [
        "What were the owner's key accomplishments in FY25?",
        "What are the owner's core technical skills?",
        "What is the difference between correlation and causation in CX analytics?",
    ]

    for query in failing_queries:
        query_lower = query.lower()
        print(f"  Query: '{query}'")
        for s in summaries:
            overlap = [w for w in query_lower.split() if len(w) > 4 and w in s["text"].lower()]
            if overlap:
                print(f"    ✓ '{s['title']}' — matched tokens: {overlap}")
                print(f"      summary: \"{s['text'][:140]}\"")
        print()
