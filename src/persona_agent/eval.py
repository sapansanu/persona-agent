"""
Step 3.4 — Retrieval eval with LangSmith

CONCEPT
-------
An eval harness answers: "did this change make retrieval better or worse?"
Without it, every tweak is a guess. With it, each experiment is a data point.

The harness has three parts:

  Dataset  — 15 hand-labeled (query, relevant_titles) pairs stored in LangSmith.
             Every experiment runs against the same versioned dataset so results
             are directly comparable across experiments.

  Pipeline — for each query:
               1. retrieve() → top-5 chunks (the retrieval under test)
               2. generate an answer from those chunks (tests end-to-end quality)

  Metrics:

    recall@5   — did any top-5 chunk come from the expected document?
                 0 or 1 per query. Aggregate = fraction of queries that "hit".
                 Measures: can the pipeline find the right document at all?

    mrr        — Mean Reciprocal Rank. 1/rank of the first relevant chunk.
                 If the right chunk is rank 1 → 1.0. Rank 2 → 0.5. Rank 5 → 0.2.
                 Aggregate = mean across all queries.
                 Measures: does the right chunk appear near the top?

    faithfulness — LLM-as-judge. Claude reads the retrieved context and the
                   generated answer and scores 1–5: does the answer stay
                   grounded in the context, or does it hallucinate?
                   Measures: a retrieval bug (wrong context) will surface here
                   even if the LLM sounds confident.

WHY LLM-AS-JUDGE FOR FAITHFULNESS?
  Writing exact-match reference answers for 15 queries is tedious and brittle
  (paraphrases fail). An LLM judge handles natural-language variation and
  scores the property we actually care about: is the answer grounded?
  The risk is judge bias — Claude may be lenient toward Claude-generated answers.
  Mitigations: use a cheap, small model (Haiku) as judge; keep the prompt
  focused on a binary property (grounded vs not) rather than subjective quality.

RUN
---
  # Step 1 (one-time): upload the dataset to LangSmith
  uv run python scripts/upload_eval_dataset.py

  # Step 2: run the eval
  uv run python -m persona_agent.eval
"""
from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic

from persona_agent.retriever import retrieve

DATASET_NAME   = "persona-retrieval-eval"
ANSWER_MODEL   = "claude-haiku-4-5-20251001"
JUDGE_MODEL    = "claude-sonnet-4-6"
_llm           = ChatAnthropic(model=ANSWER_MODEL, max_tokens=256,  temperature=0.7)
_judge         = ChatAnthropic(model=JUDGE_MODEL,  max_tokens=8,    temperature=0)


# ── Public API ────────────────────────────────────────────────────────────────

def run_eval(components: dict, experiment_name: str | None = None) -> None:
    """
    Run the full retrieval eval against the LangSmith dataset.

    Pushes a new experiment to LangSmith on every call. Open
    https://smith.langchain.com → your project → Experiments to see results.
    Compare experiments side-by-side to track the effect of each change.
    """
    from langsmith.evaluation import evaluate

    evaluate(
        _make_target(components),
        data=DATASET_NAME,
        evaluators=[_recall_at_5, _mrr, _faithfulness],
        experiment_prefix=experiment_name or "phase3",
        max_concurrency=1,   # sequential — avoids saturating local CPU with CE model
    )


# ── Private helpers ───────────────────────────────────────────────────────────

def _make_target(components: dict):
    """Return the pipeline function that LangSmith will call for each example."""
    def target(inputs: dict) -> dict:
        query  = inputs["query"]
        chunks = retrieve(components, query)
        answer = _generate_answer(query, chunks)
        return {"chunks": chunks, "answer": answer}
    return target


def _generate_answer(query: str, chunks: list[dict]) -> str:
    """Synthesize an answer from retrieved chunks. Traced to LangSmith automatically."""
    context = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt  = (
        "You are a knowledgeable assistant. Answer the question using the context "
        "provided. Be fluent and concise — you may use your knowledge for transitions "
        "and coherence, but all key facts should come from the context.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    return _llm.invoke(prompt).content


def _recall_at_5(outputs: dict, reference_outputs: dict) -> dict:
    """
    1 if any top-5 chunk belongs to an expected document, else 0.

    We match on document title rather than chunk ID so the label stays
    valid even if chunk boundaries change (e.g. after a chunking tweak).
    """
    retrieved = {c["title"] for c in outputs["chunks"]}
    expected  = set(reference_outputs["relevant_titles"])
    return {"key": "recall_at_5", "score": int(bool(retrieved & expected))}


def _mrr(outputs: dict, reference_outputs: dict) -> dict:
    """
    1/rank of the first chunk that belongs to an expected document.
    Returns 0 if no relevant chunk appears in the top-5.
    """
    expected = set(reference_outputs["relevant_titles"])
    for rank, chunk in enumerate(outputs["chunks"], 1):
        if chunk["title"] in expected:
            return {"key": "mrr", "score": round(1.0 / rank, 4)}
    return {"key": "mrr", "score": 0.0}


def _faithfulness(outputs: dict, reference_outputs: dict) -> dict:
    """
    LLM judge: does the generated answer stay grounded in the retrieved context?

    Score 1–5 (higher = more faithful). Normalized to 0–1 for LangSmith.

    Three design decisions:
    1. Full chunk text (no truncation) — the judge must see exactly what the LLM saw.
       Truncating to 400 chars means the judge penalises facts that ARE in the context
       but past the cutoff, producing false-low scores.
    2. Scale rewards paraphrasing and synthesis — only penalises fabricated facts that
       cannot be traced to the context at all.
    3. "Cannot answer" responses score 4 (honest, grounded) not 5 — so retrieval
       failures don't masquerade as high-quality results.
    """
    # NOTE: faithfulness approaches 1.0 when answer generation uses temperature=0
    # and a strict "ONLY from context" prompt. That is the correct score — the
    # judge is working, the answers genuinely are grounded. This metric becomes
    # more informative in production where answer generation is less constrained
    # (fluent synthesis > paraphrased chunks) and the LLM's background knowledge
    # can drift in. At that point, this judge will catch the gap.
    context = "\n\n---\n\n".join(c["text"] for c in outputs["chunks"])
    prompt  = (
        "You are evaluating whether a generated answer is faithful to its source context.\n\n"
        f"Context:\n{context}\n\n"
        f"Answer: {outputs['answer']}\n\n"
        "Score 1–5. Two rules:\n"
        "  ALLOWED: paraphrasing — restating a context fact in different words.\n"
        "  PENALISE: outside knowledge — facts from the LLM's training that are not\n"
        "            stated anywhere in the context, even if they happen to be true.\n\n"
        "5 = every factual claim in the answer can be traced to a specific statement in the context\n"
        "4 = answer honestly says the context does not contain enough information to answer\n"
        "3 = answer adds 1–2 factual details not stated in the context\n"
        "2 = answer adds several facts from outside the context\n"
        "1 = answer contradicts the context or fabricates most of its content\n\n"
        "Reply with a single digit only."
    )
    response = _judge.invoke(prompt).content.strip()
    score    = int(response[0]) if response and response[0].isdigit() else 3
    return {"key": "faithfulness", "score": round(score / 5.0, 2)}


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from langsmith import Client

    from persona_agent.retriever import build

    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' not found in LangSmith.")
        print("Run this first:  uv run python scripts/upload_eval_dataset.py")
        raise SystemExit(1)

    print("=" * 60)
    print("Retrieval Eval — LangSmith")
    print("=" * 60)
    print(f"\nDataset : {DATASET_NAME}")
    print(f"Metrics : recall@5, mrr, faithfulness (LLM-as-judge)")
    print(f"Model   : {ANSWER_MODEL}\n")

    print("Building retrieval components ...\n")
    components = build()

    print("\nRunning eval (this calls Claude for each query) ...\n")
    run_eval(components, experiment_name="phase3-hybrid")

    print("\nDone. View results:")
    print("  https://smith.langchain.com → your project → Experiments")
