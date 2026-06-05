"""
Step 1.5 — Resume PDF → text record

CONCEPT
-------
Your resume is your work history. We parse it as a PDF (same as papers and
articles) and produce a single record. In Phase 2 we will decide how to
chunk it — one chunk for the whole resume, or one chunk per role.

WHY ONE RECORD FOR NOW?
Phase 1 is about inspection: does the parser capture your job titles,
company names, dates, and skills in readable text? Chunking strategy is
a Phase 2 decision that should be driven by eval numbers, not guesswork.

INSPECT
-------
After running, open data/parsed/resume/<name>.md and check:
  - Are your job titles and company names intact?
  - Are dates readable?
  - Are bullet points preserved or collapsed into a single line?
  - Any garbled text from the PDF's font encoding?

These observations will directly inform how you chunk in Phase 2.

RUN
---
  uv run python -m persona_agent.ingest.work_history
"""
from pathlib import Path

from .utils import parse_pdf, write_text


def resume_to_record(pdf_path: Path, out_dir: Path) -> dict:
    """Parse the resume PDF and return a single record."""
    md_text = parse_pdf(pdf_path)
    out_path = write_text(out_dir / (pdf_path.stem + ".md"), md_text)
    return {
        "source": "resume",
        "title": pdf_path.stem,
        "path": str(out_path),
        "text": md_text,
    }


def ingest_work_history(resume_dir: Path, out_dir: Path) -> list[dict]:
    """
    Parse all PDFs in resume_dir (expect one, your CV) and return records.

    Returns a list so the shape is consistent with other ingest modules —
    every module returns list[dict], which makes it easy to combine them.
    """
    records = []
    for pdf in sorted(resume_dir.glob("*.pdf")):
        record = resume_to_record(pdf, out_dir)
        records.append(record)
        print(f"  [resume] {pdf.name} → {len(record['text']):,} chars")
    return records


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]

    print("Parsing resume PDF ...\n")
    records = ingest_work_history(
        resume_dir=root / "data/resume",
        out_dir=root / "data/parsed/resume",
    )

    print(f"\n{'─' * 50}")
    print(f"Total resume files ingested: {len(records)}")

    if records:
        print(f"\nFirst 500 chars of '{records[0]['title']}':\n")
        print(records[0]["text"][:500])
