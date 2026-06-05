"""
Step 1.4 — Article PDFs → markdown

CONCEPT
-------
Same parse_pdf pipeline as papers — the only difference is the source
directory and the 'source' tag on the record.

WHY A SEPARATE MODULE (not just papers.py with a different folder)?
The source tag matters for retrieval. When the system returns a result
we need to know if it came from a research paper vs a technical article
so we can render it differently or filter by type. Keeping the modules
separate makes that distinction explicit and easy to extend.

INSPECT
-------
After running, open data/parsed/articles/<name>.md and compare it to
the original PDF. Notice:
  - Article prose tends to have fewer headings than papers
  - Code blocks may or may not be preserved depending on how the PDF was made
  - Multi-column layouts sometimes confuse the parser (text from two columns
    gets interleaved) — a known limitation of PDF parsing

RUN
---
  uv run python -m persona_agent.ingest.articles
"""
from pathlib import Path

from .utils import parse_pdf, write_text


def pdf_to_record(pdf_path: Path, out_dir: Path) -> dict:
    """Parse one article PDF and return a record."""
    md_text = parse_pdf(pdf_path)
    out_path = write_text(out_dir / (pdf_path.stem + ".md"), md_text)
    return {
        "source": "article",
        "title": pdf_path.stem,
        "path": str(out_path),
        "text": md_text,
    }


def ingest_articles(articles_dir: Path, out_dir: Path) -> list[dict]:
    """Parse all PDFs in articles_dir and return a list of records."""
    records = []
    for pdf in sorted(articles_dir.glob("*.pdf")):
        record = pdf_to_record(pdf, out_dir)
        records.append(record)
        print(f"  [article] {pdf.name} → {len(record['text']):,} chars")
    return records


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]

    print("Parsing article PDFs ...\n")
    records = ingest_articles(
        articles_dir=root / "data/articles",
        out_dir=root / "data/parsed/articles",
    )

    print(f"\n{'─' * 50}")
    print(f"Total articles ingested: {len(records)}")

    if records:
        print(f"\nFirst 500 chars of '{records[0]['title']}':\n")
        print(records[0]["text"][:500])
