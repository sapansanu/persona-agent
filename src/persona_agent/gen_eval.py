"""
Phase 6 — Generation eval with LangSmith

CONCEPT
-------
Phase 3 eval measured retrieval: did we find the right documents (recall@5, MRR)?
Phase 6 measures generation: given what was retrieved, did we produce a good answer?

These are orthogonal failure modes:
  - Perfect retrieval + poor generation = bad answer
  - Poor retrieval + faithful generation = wrong but confident answer (worst case)

The target function here invokes the FULL CRAG graph — contextualize, classify,
retrieve, grade, rewrite, generate — so every metric reflects what the user
actually experiences, not an isolated pipeline step.

FOUR METRICS (all LLM-as-judge, no gold answers required)
----------------------------------------------------------
  answer_relevancy    Does the answer actually address the question?
                      A faithful answer can still be off-topic if the LLM got
                      distracted by what happened to be in the context.

  context_precision   What fraction of retrieved chunks were useful?
                      Penalises over-retrieval — irrelevant chunks in context
                      increase cost and can dilute the LLM's focus.

  context_sufficiency Was there enough in the retrieved context to fully answer?
                      Catches retrieval gaps where the right document wasn't found.
                      Approximates RAGAS "context recall" without gold answers.

  conciseness         Is the answer appropriately brief?
                      Specific to this use case — long answers hurt usability.

WHY NOT USE THE RAGAS LIBRARY?
  RAGAS implements the same concepts but with strong opinions (e.g. answer
  relevancy via reverse question generation + cosine similarity). Implementing
  them directly teaches what each metric actually measures. In production, use
  RAGAS to skip the implementation work — it integrates with LangSmith natively.

RUN
---
  # Build graph first, then run
  uv run python -m persona_agent.gen_eval
"""
import uuid

from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

DATASET_NAME  = "persona-retrieval-eval"
JUDGE_MODEL   = "claude-sonnet-4-6"

_judge = ChatAnthropic(model=JUDGE_MODEL, max_tokens=16, temperature=0)


# ── Public API ────────────────────────────────────────────────────────────────

def run_gen_eval(graph, experiment_name: str | None = None) -> None:
    """
    Run generation eval against the LangSmith dataset.

    Uses the same 15-query dataset as retrieval eval so you can directly
    compare retrieval quality vs generation quality across experiments.
    Each query gets a fresh conversation thread — no cross-contamination
    from SqliteSaver conversation history.
    """
    from langsmith.evaluation import evaluate

    evaluate(
        _make_gen_target(graph),
        data=DATASET_NAME,
        evaluators=[_answer_relevancy, _context_precision, _context_sufficiency, _conciseness],
        experiment_prefix=experiment_name or "phase6-gen",
        max_concurrency=1,
    )


# ── Private helpers ───────────────────────────────────────────────────────────

def _make_gen_target(graph):
    """
    Return the target function that invokes the full CRAG graph.

    Each call uses a fresh uuid thread_id so SqliteSaver doesn't carry
    conversation history between eval examples — every query is independent.

    Returns both the answer and the retrieved chunks so evaluators can
    assess context quality independently of answer quality.

    Summary chunks are stripped from the returned chunks so the context
    evaluators see exactly what the generate node uses. Summaries exist to help
    retrieval surface the right document; they are not part of the answer
    context, so scoring them as "useful for answering" would unfairly penalise
    context_precision.
    """
    def target(inputs: dict) -> dict:
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke(
            {
                "messages":   [HumanMessage(inputs["query"])],
                "query":      inputs["query"],
                "iterations": 0,
            },
            config=config,
        )
        chunks = [c for c in result.get("documents", []) if c.get("heading") != "__summary__"]
        return {
            "answer": result.get("answer", ""),
            "chunks": chunks,
        }
    return target


def _answer_relevancy(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Does the answer directly address the question asked?

    Faithfulness asks "is the answer grounded in context?"
    Relevancy asks "does the answer actually answer the question?"
    A faithful answer can score low here if the LLM got distracted by
    tangential context and answered a slightly different question.
    """
    prompt = (
        f"Query: {inputs['query']}\n\n"
        f"Answer: {outputs['answer']}\n\n"
        "Does this answer directly and completely address the query?\n"
        "5 = fully addresses — complete and on-topic\n"
        "4 = mostly addresses — minor gap or slight tangent\n"
        "3 = partially addresses — misses a key aspect of the question\n"
        "2 = barely related — answers a different question\n"
        "1 = does not address the query at all\n\n"
        "Reply with a single digit only."
    )
    score = _judge_score(prompt)
    return {"key": "answer_relevancy", "score": round(score / 5.0, 2)}


def _context_precision(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    What fraction of retrieved chunks were actually useful for answering the question?

    A single LLM call estimates precision across all chunks rather than
    scoring each chunk individually (which would be N calls per query).
    The judge sees all snippets and estimates how many are relevant.

    Low precision means over-retrieval — section expansion or document
    promotion pulled in chunks that weren't needed. This wastes tokens
    and can distract the generation model.
    """
    chunks = outputs.get("chunks", [])
    if not chunks:
        return {"key": "context_precision", "score": 0.0}

    # Show the judge the FULL chunk text — the same content generation saw.
    # Truncating to a snippet means the judge scores headers/dates while the
    # answer-relevant content lives further down, producing false 0-precision
    # on chunks that were genuinely useful (same bug class as Phase 3 faithfulness).
    snippets = "\n\n".join(
        f"[{i+1}] {c['text'].replace(chr(10), ' ').strip()}"
        for i, c in enumerate(chunks)
    )
    prompt = (
        f"Query: {inputs['query']}\n\n"
        f"Retrieved context ({len(chunks)} chunks):\n{snippets}\n\n"
        f"Of these {len(chunks)} chunks, how many are genuinely useful for answering the query?\n"
        "Reply with just a number (0 to {len(chunks)})."
    ).replace("{len(chunks)}", str(len(chunks)))

    response = _judge.invoke(prompt).content.strip()
    try:
        useful = int("".join(c for c in response if c.isdigit())[:2])
        useful = min(useful, len(chunks))
    except (ValueError, IndexError):
        useful = len(chunks) // 2

    precision = useful / len(chunks)
    return {"key": "context_precision", "score": round(precision, 2)}


def _context_sufficiency(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Did the retrieved context contain enough information to fully answer the question?

    Approximates RAGAS 'context recall' without reference answers.
    Low sufficiency = retrieval gap — the right content wasn't surfaced,
    forcing the LLM to either say 'I don't know' or hallucinate.
    """
    # Full chunk text — the judge must assess the same context generation used.
    # A 300-char cut shows only the section header, making rich chunks look
    # insufficient (see context_precision for the same fix).
    context = "\n\n---\n\n".join(c["text"] for c in outputs.get("chunks", []))
    if not context:
        return {"key": "context_sufficiency", "score": 0.0}

    prompt = (
        f"Query: {inputs['query']}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Does this context contain sufficient information to fully answer the query?\n"
        "5 = fully sufficient — all necessary information is present\n"
        "4 = mostly sufficient — minor gaps but the core answer is there\n"
        "3 = partially sufficient — key information is missing\n"
        "2 = mostly insufficient — only tangentially related information\n"
        "1 = not sufficient — nothing useful for answering the query\n\n"
        "Reply with a single digit only."
    )
    score = _judge_score(prompt)
    return {"key": "context_sufficiency", "score": round(score / 5.0, 2)}


def _conciseness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Is the answer an appropriate length — complete without unnecessary padding?

    Conciseness failure in this system is usually caused by the LLM receiving
    too much context (e.g. all 12 chunks from section/document expansion) and
    trying to summarise all of it rather than answering the specific question.
    """
    prompt = (
        f"Query: {inputs['query']}\n\n"
        f"Answer: {outputs['answer']}\n\n"
        "Is this answer appropriately concise?\n"
        "5 = perfect length — complete answer, no padding\n"
        "4 = slightly long but acceptable\n"
        "3 = noticeably padded or could be meaningfully shorter\n"
        "2 = much too long — buries the key point\n"
        "1 = too short to be useful, OR so long it is unusable\n\n"
        "Reply with a single digit only."
    )
    score = _judge_score(prompt)
    return {"key": "conciseness", "score": round(score / 5.0, 2)}


def _judge_score(prompt: str) -> int:
    """Call the judge and parse a 1–5 integer from the response."""
    response = _judge.invoke(prompt).content.strip()
    return int(response[0]) if response and response[0].isdigit() else 3


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from langsmith import Client

    from persona_agent.graph.app import build_graph

    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' not found in LangSmith.")
        print("Run first:  uv run python scripts/upload_eval_dataset.py")
        raise SystemExit(1)

    print("=" * 60)
    print("Generation Eval — Phase 6")
    print("=" * 60)
    print(f"\nDataset : {DATASET_NAME}")
    print(f"Metrics : answer_relevancy, context_precision, context_sufficiency, conciseness")
    print(f"Target  : full CRAG graph (contextualize → classify → retrieve → grade → generate)")
    print(f"Judge   : {JUDGE_MODEL}\n")

    print("Building graph ...\n")
    graph = build_graph()

    # ── Quick single-query preview before full eval run ───────────────────────
    print("─" * 60)
    print("Preview — single query through graph + evaluators\n")

    preview_inputs  = {"query": "What research papers have been published?"}
    preview_outputs = _make_gen_target(graph)(preview_inputs)

    print(f"  Query  : {preview_inputs['query']}")
    print(f"  Chunks : {len(preview_outputs['chunks'])} retrieved")
    print(f"  Answer : {preview_outputs['answer'][:200].replace(chr(10), ' ').strip()}...")
    print()
    print(f"  answer_relevancy  : {_answer_relevancy(preview_inputs, preview_outputs, {})['score']}")
    print(f"  context_precision : {_context_precision(preview_inputs, preview_outputs, {})['score']}")
    print(f"  context_sufficiency: {_context_sufficiency(preview_inputs, preview_outputs, {})['score']}")
    print(f"  conciseness       : {_conciseness(preview_inputs, preview_outputs, {})['score']}")

    # ── Full eval run ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("Running full eval against dataset (15 queries × 4 metrics) ...\n")
    run_gen_eval(graph, experiment_name="phase6-gen")

    print("\nDone. View results:")
    print("  https://smith.langchain.com → your project → Experiments")
    print("\nCompare with phase3-hybrid experiments to see retrieval vs generation quality side by side.")
