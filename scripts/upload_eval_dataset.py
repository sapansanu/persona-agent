"""
One-time script — upload eval_queries.jsonl to a LangSmith Dataset.

WHY A SEPARATE SCRIPT?
  The dataset is the source of truth for every eval run. Uploading it once
  to LangSmith means every run references the same versioned examples.
  LangSmith tracks which dataset version each experiment ran against, so
  you can always reproduce any experiment's exact inputs.

  Re-running this script is safe — it skips creation if the dataset already
  exists. To add new queries: add them to eval_queries.jsonl and re-run;
  this script will append only the queries not yet in the dataset.

RUN
---
  uv run python scripts/upload_eval_dataset.py
"""
import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "persona-retrieval-eval"
QUERIES_FILE  = Path(__file__).resolve().parents[1] / "data/eval_queries.jsonl"


def load_queries() -> list[dict]:
    return [json.loads(line) for line in QUERIES_FILE.read_text().splitlines() if line.strip()]


def upload(client: Client, queries: list[dict]) -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        existing = list(client.list_examples(dataset_name=DATASET_NAME))
        existing_queries = {e.inputs["query"] for e in existing}
        new_queries = [q for q in queries if q["query"] not in existing_queries]

        if not new_queries:
            print(f"Dataset '{DATASET_NAME}' is up to date ({len(existing)} examples). Nothing to add.")
            return

        client.create_examples(
            inputs=[{"query": q["query"]} for q in new_queries],
            outputs=[{"relevant_titles": q["relevant_titles"]} for q in new_queries],
            dataset_name=DATASET_NAME,
        )
        print(f"Added {len(new_queries)} new examples to '{DATASET_NAME}' (total: {len(existing) + len(new_queries)}).")
    else:
        dataset = client.create_dataset(
            DATASET_NAME,
            description="Hand-labeled retrieval queries for persona-agent eval. "
                        "relevant_titles is the list of document titles expected in the top-5 results.",
        )
        client.create_examples(
            inputs=[{"query": q["query"]} for q in queries],
            outputs=[{"relevant_titles": q["relevant_titles"]} for q in queries],
            dataset_id=dataset.id,
        )
        print(f"Created dataset '{DATASET_NAME}' with {len(queries)} examples.")


if __name__ == "__main__":
    queries = load_queries()
    print(f"Loaded {len(queries)} queries from {QUERIES_FILE.name}\n")
    client = Client()
    upload(client, queries)
    print(f"\nView dataset: https://smith.langchain.com → Datasets → {DATASET_NAME}")
