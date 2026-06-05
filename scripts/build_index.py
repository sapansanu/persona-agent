"""
Build the full knowledge base index from scratch.

This is the only script you need to run after adding your documents.
It runs all five steps in order:

  1. Parse PDFs → markdown  (papers, articles, resume)
  2. Chunk documents         (heading-aware + token-cap fallback)
  3. Generate LLM summaries  (one per document, bridges vocabulary gaps)
  4. Embed everything        (BGE-small-en-v1.5)
  5. Store in ChromaDB       (upsert-safe — safe to re-run)

HOW TO USE
----------
1. Drop your documents into:
     data/papers/    ← research PDFs
     data/articles/  ← saved web articles (PDF)
     data/resume/    ← CV and work history PDFs

2. Run:
     uv run python scripts/build_index.py

3. Start chatting:
     uv run python scripts/chat.py

RE-RUNNING
----------
Safe to re-run at any time. ChromaDB uses upsert so existing chunks are
updated, not duplicated. Delete data/chroma/ first for a completely clean build.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv

load_dotenv()

from persona_agent.chunking import chunk_all
from persona_agent.embedder import embed_documents, embed_query
from persona_agent.ingest.articles import ingest_articles
from persona_agent.ingest.papers import ingest_papers
from persona_agent.ingest.work_history import ingest_work_history
from persona_agent.summarizer import summarize_all
from persona_agent.vectorstore import add_chunks, get_collection, query

ROOT       = Path(__file__).resolve().parents[1]
PAPERS_DIR   = ROOT / "data/papers"
ARTICLES_DIR = ROOT / "data/articles"
RESUME_DIR   = ROOT / "data/resume"
PARSED_DIR   = ROOT / "data/parsed"

t_start = time.perf_counter()

# ── Step 1: Parse ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Step 1 · Parsing source documents")
print("=" * 60)

records = []

papers = list(PAPERS_DIR.glob("*.pdf"))
if papers:
    print(f"\n  Papers ({len(papers)} PDFs) ...")
    records += ingest_papers(PAPERS_DIR, PARSED_DIR / "papers")
else:
    print(f"\n  Papers: no PDFs found in {PAPERS_DIR}")

articles = list(ARTICLES_DIR.glob("*.pdf"))
if articles:
    print(f"\n  Articles ({len(articles)} PDFs) ...")
    records += ingest_articles(ARTICLES_DIR, PARSED_DIR / "articles")
else:
    print(f"\n  Articles: no PDFs found in {ARTICLES_DIR}")

resumes = list(RESUME_DIR.glob("*.pdf"))
if resumes:
    print(f"\n  Resume/work history ({len(resumes)} PDFs) ...")
    records += ingest_work_history(RESUME_DIR, PARSED_DIR / "resume")
else:
    print(f"\n  Resume: no PDFs found in {RESUME_DIR}")

# Also load any pre-existing parsed markdown files not generated above
existing_md = []
for source, dir_name in [("paper", "papers"), ("article", "articles"), ("resume", "resume")]:
    parsed_subdir = PARSED_DIR / dir_name
    if parsed_subdir.exists():
        for md_file in sorted(parsed_subdir.glob("*.md")):
            title = md_file.stem
            if not any(r["title"] == title for r in records):
                existing_md.append({
                    "source": source,
                    "title":  title,
                    "text":   md_file.read_text(encoding="utf-8"),
                })

if existing_md:
    print(f"\n  Found {len(existing_md)} additional pre-parsed markdown files.")
    records += existing_md

if not records:
    print("\nNo documents found. Add PDFs to data/papers/, data/articles/, or data/resume/ and re-run.")
    sys.exit(0)

print(f"\n  Total documents to index: {len(records)}")

# ── Step 2: Chunk ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 2 · Chunking")
print("=" * 60 + "\n")

chunks = chunk_all(records)
print(f"\n  Total chunks: {len(chunks)}")

# ── Step 3: Summarize ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 3 · Generating document summaries (LLM)")
print("=" * 60 + "\n")

summaries = summarize_all(records)
all_chunks = chunks + summaries
print(f"\n  Chunks + summaries: {len(all_chunks)}")

# ── Step 4: Embed ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4 · Embedding")
print("=" * 60 + "\n")

texts      = [c["text"] for c in all_chunks]
embeddings = embed_documents(texts)

# ── Step 5: Store ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 5 · Storing in ChromaDB")
print("=" * 60 + "\n")

collection = get_collection()
add_chunks(collection, all_chunks, embeddings)
print(f"\n  Collection now has {collection.count()} chunks.")

# ── Done ──────────────────────────────────────────────────────────────────────
elapsed = time.perf_counter() - t_start
print("\n" + "=" * 60)
print(f"Index built in {elapsed:.1f}s")
print("=" * 60)
print("\nNext steps:")
print("  Chat:      uv run python scripts/chat.py")
print("  Eval:      uv run python scripts/upload_eval_dataset.py")
print("             uv run python -m persona_agent.eval")
