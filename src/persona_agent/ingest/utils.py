"""
Shared helpers for the ingest package.
Nothing here is conceptually interesting — it's plumbing that would
clutter the main ingest modules.
"""
from pathlib import Path


def parse_pdf(pdf_path: Path) -> str:
    """
    Convert a PDF file to a markdown string using pymupdf4llm.

    Lives here (not in papers.py) because articles and resume also need it.
    Isolated in one place so swapping the parser later is a one-line change.
    """
    import pymupdf4llm
    raw = pymupdf4llm.to_markdown(str(pdf_path))
    return clean_markdown(raw)


def clean_markdown(text: str) -> str:
    """
    Remove picture-block noise from pymupdf4llm output.

    When a PDF is made of screenshots (not real text), pymupdf4llm OCRs each
    image and wraps the result in marker lines:

        **==> picture [...] intentionally omitted <==**
        **----- Start of picture text -----**
        ... OCR of nav bars, sidebars, ads ...
        **----- End of picture text -----**

    The actual article prose sits *outside* these blocks as a proper text layer.
    Stripping the blocks removes the noise while keeping the readable content.
    """
    import re
    # Remove the picture placeholder line
    text = re.sub(r"\*\*==>.*?intentionally omitted.*?<==\*\*\n?", "", text)
    # Remove everything between Start/End of picture text markers (inclusive)
    text = re.sub(
        r"\*\*----- Start of picture text -----\*\*.*?\*\*----- End of picture text -----\*\*\n?",
        "",
        text,
        flags=re.DOTALL,
    )
    # Fix OCR bullet artifacts: "e " at line start is a misread "• "
    # This appears in screenshot-based PDFs where pymupdf OCR reads bullets as "e"
    text = re.sub(r"(?m)^e ([A-Z])", r"- \1", text)
    # Collapse runs of 3+ blank lines down to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def write_text(path: Path, text: str) -> Path:
    """Write text to path, creating parent dirs if needed. Returns path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
