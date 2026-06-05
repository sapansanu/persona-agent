"""
Step 1.3 — Research paper PDFs → markdown

CONCEPT
-------
Raw PDF bytes are not useful for retrieval. We convert each paper to markdown
so the rest of the pipeline always works with plain text.

WHY MARKDOWN (not plain text)?
Markdown preserves the *structure* of a paper — section headings become #/##
markers. In Phase 2 we will chunk by heading, so having that structure now
means our chunks will respect section boundaries instead of splitting mid-paragraph.

WHY pymupdf4llm?
  ✓ Fast, local, no API key
  ✓ Infers headings from font-size deltas and emits #/## markers
  ✓ Renders tables as GFM pipe tables
  ✗ Equations become plain text — no LaTeX reconstruction

  Alternatives:
  - LlamaParse  → cloud API, better quality, costs money
  - marker-pdf  → best open-source quality, but heavy ML deps
  - pdfplumber  → great for tables, but you write the markdown yourself

INSPECT
-------
After running, open data/parsed/papers/<name>.md and notice:
  - How headings map to the original PDF sections
  - How equations appear (plain text, not LaTeX)
  - How tables are rendered

RUN
---
  uv run python -m persona_agent.ingest.papers
"""
from pathlib import Path

from .utils import parse_pdf, write_text


def pdf_to_record(pdf_path: Path, out_dir: Path) -> dict:
    """
    Parse one PDF, write its markdown to out_dir, return a record.

    A 'record' is the unit the whole pipeline works with: a plain dict with
    a 'text' field plus metadata. Every ingest module returns the same shape.
    """
    md_text = parse_pdf(pdf_path)
    out_path = write_text(out_dir / (pdf_path.stem + ".md"), md_text)
    return {
        "source": "paper",
        "title": pdf_path.stem,
        "path": str(out_path),
        "text": md_text,
    }


def ingest_papers(papers_dir: Path, out_dir: Path) -> list[dict]:
    """Parse all PDFs in papers_dir and return a list of records."""
    records = []
    for pdf in sorted(papers_dir.glob("*.pdf")):
        record = pdf_to_record(pdf, out_dir)
        records.append(record)
        print(f"  [paper] {pdf.name} → {len(record['text']):,} chars")
    return records


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]

    print("Parsing paper PDFs ...\n")
    records = ingest_papers(
        papers_dir=root / "data/papers",
        out_dir=root / "data/parsed/papers",
    )

    print(f"\n{'─' * 50}")
    print(f"Total papers ingested: {len(records)}")

    if records:
        print(f"\nFirst 500 chars of '{records[0]['title']}':\n")
        print(records[0]["text"][:500])
