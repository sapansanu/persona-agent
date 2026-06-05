"""
Step 2.1 — Markdown text → chunks

CONCEPT
-------
A chunk is the unit of retrieval. The embedding model encodes each chunk into
a single vector, so everything inside one chunk competes for that one slot.
Too large: the vector averages across unrelated ideas and becomes unfocused.
Too small: the chunk lacks enough context for the LLM to answer from.

STRATEGY: Markdown heading splitter + token cap fallback
  1. Split on #/## headings first — each section is a natural semantic unit.
     We preserved these headings in Phase 1 precisely for this step.
  2. If a section exceeds max_tokens, apply a recursive character splitter
     with overlap inside that section only.

WHY RECURSIVE CHARACTER SPLITTER AS FALLBACK?
  It tries split points in order: paragraph break → line break → sentence →
  word. This means it never cuts a word in half and prefers clean boundaries.

OVERLAP
  We keep 50 tokens of the previous chunk at the start of each new one.
  This ensures a concept that spans a chunk boundary still appears fully
  in at least one chunk.

CHUNK SIZE: 512 tokens
  Sweet spot for technical text with BGE-small-en-v1.5. The model's max
  input is 512 tokens — going over silently truncates the embedding.

RUN
---
  uv run python -m persona_agent.chunking
"""
import re
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

CHUNK_SIZE = 512    # tokens — matches BGE-small-en-v1.5 max input
CHUNK_OVERLAP = 50  # tokens
MIN_CHUNK_CHARS = 150  # fragments shorter than this are buffered and merged with
                       # adjacent short fragments rather than kept standalone
MIN_MERGED_WORDS = 3   # a merged group of short fragments is kept only if it has
                       # this many real words — drops page numbers, horizontal
                       # rules, and bare one-word headings (body is in next chunk)

_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,  # keep the heading text inside the chunk for context
)

_token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)


def split_by_headings(text: str) -> list[dict]:
    """
    Split markdown text on #/## headings.
    Returns a list of {text, heading} dicts — one per section.

    If the document has no headings, returns the whole text as one section.
    This handles yearly summaries and articles with no heading structure.
    """
    docs = _header_splitter.split_text(text)
    sections = []
    for doc in docs:
        heading = " > ".join(
            v for k, v in sorted(doc.metadata.items()) if v
        )
        sections.append({"text": doc.page_content, "heading": heading})
    return sections if sections else [{"text": text, "heading": ""}]


def enforce_token_limit(sections: list[dict]) -> list[dict]:
    """
    Further split any section that exceeds CHUNK_SIZE tokens.
    Sections within the limit pass through unchanged.

    WHY HERE (not inside split_by_headings)?
    Single-responsibility: one function splits by structure, another by size.
    Keeping them separate makes it easy to tune CHUNK_SIZE independently.
    """
    result = []
    for section in sections:
        sub_texts = _token_splitter.split_text(section["text"])
        for sub in sub_texts:
            result.append({"text": sub, "heading": section["heading"]})
    return result


def _make_id(source: str, title: str, index: int) -> str:
    """Build a stable, ChromaDB-safe ID for a chunk."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{source}_{title}")[:60]
    return f"{safe}_{index}"


def _real_word_count(text: str) -> int:
    """Count alphabetic words of 3+ letters. Page numbers, rules, dates score 0."""
    return len(re.findall(r"[A-Za-z]{3,}", text))


def _merge_short_chunks(chunks: list[dict]) -> list[dict]:
    """
    Group CONSECUTIVE short fragments into their own chunk; drop pure noise.

    A short fragment must NOT be glued onto an unrelated long chunk: merging the
    resume's EDUCATION into the preceding Try.com job would preserve the text but
    bury it — the chunk's embedding would represent frontend work, not education,
    so a "master's degree" query never retrieves it.

    Instead we buffer consecutive short fragments and flush them as a single,
    self-contained chunk. The resume's "## EDUCATION" + "Master of Science ...
    University" fragments combine into one ~106-char education chunk with the
    EDUCATION heading — short, but semantically focused and retrievable.

    Short fragments are merged FORWARD into the next long chunk. A bare section
    header ("Technical Leadership & Platform Impact") whose body lives in the
    following chunk rejoins that body, instead of becoming a content-free chunk
    that ranks on topic words but can't answer anything.

    A trailing group with no following long chunk (the resume's EDUCATION, last
    in the document) becomes its own chunk — kept only if it has at least
    MIN_MERGED_WORDS real words, which drops pure noise (page numbers, rules).
    """
    result: list[dict] = []
    buffer: list[dict] = []

    for c in chunks:
        if len(c["text"].strip()) >= MIN_CHUNK_CHARS:
            if buffer:
                # prepend buffered short fragments to this chunk's body;
                # keep this chunk's own (more specific) heading
                prefix = "\n\n".join(b["text"].strip() for b in buffer)
                c = {**c, "text": prefix + "\n\n" + c["text"].strip()}
                buffer = []
            result.append(c)
        else:
            buffer.append(c)

    # trailing shorts with no following content → emit as their own chunk
    if buffer:
        text = "\n\n".join(b["text"].strip() for b in buffer)
        if _real_word_count(text) >= MIN_MERGED_WORDS:
            result.append({**buffer[0], "text": text})

    return result


def _normalize_resume_headings(text: str) -> str:
    """
    Convert bold company lines to ### headings so the heading splitter
    treats each job entry as its own section.

    Resumes use  **Company** | Role  for employers (bold, not a heading).
    Without this, the entire EXPERIENCE section becomes one chunk and
    multiple jobs are mashed together, hurting per-company retrieval.

    Before:  **Ciena** |  Software Engineer II
    After:   ### Ciena |  Software Engineer II
    """
    return re.sub(
        r"^\*\*([^*]+)\*\*(\s*\|.*)$",
        r"### \1\2",
        text,
        flags=re.MULTILINE,
    )


def chunk_record(record: dict) -> list[dict]:
    """
    Take one ingest record and return a list of chunk dicts.

    Each chunk carries the full metadata needed for retrieval:
    source, title, heading, chunk_index, and the text itself.
    The 'id' field is what ChromaDB uses as the primary key.

    Short fragments are MERGED into the previous chunk rather than dropped.
    A blunt length filter discards short-but-meaningful sections — e.g. a
    resume's EDUCATION ("Master of Science ... University", ~90 chars) is real
    content but falls under the threshold. Merging preserves it while still
    keeping the index free of tiny standalone vectors. Only pure noise
    (page numbers, horizontal rules — zero real words) is dropped outright.
    """
    text = _normalize_resume_headings(record["text"]) if record["source"] == "resume" else record["text"]
    sections = split_by_headings(text)
    raw_chunks = enforce_token_limit(sections)
    merged = _merge_short_chunks(raw_chunks)

    return [
        {
            "id": _make_id(record["source"], record["title"], i),
            "source": record["source"],
            "title": record["title"],
            "heading": chunk["heading"],
            "chunk_index": i,
            "text": chunk["text"],
        }
        for i, chunk in enumerate(merged)
    ]


def chunk_all(records: list[dict]) -> list[dict]:
    """Chunk every record and return a flat list of all chunks."""
    all_chunks = []
    for record in records:
        chunks = chunk_record(record)
        all_chunks.extend(chunks)
        print(f"  [{record['source']}] '{record['title']}' → {len(chunks)} chunks")
    return all_chunks


if __name__ == "__main__":
    # Load any parsed markdown file to inspect chunk boundaries
    root = Path(__file__).resolve().parents[2]
    parsed_dirs = [
        root / "data/parsed/papers",
        root / "data/parsed/articles",
        root / "data/parsed/resume",
    ]

    records = []
    for d in parsed_dirs:
        for md_file in sorted(d.glob("*.md")):
            source = d.name  # papers | articles | resume
            records.append({
                "source": source,
                "title": md_file.stem,
                "text": md_file.read_text(encoding="utf-8"),
            })

    if not records:
        print("No parsed files found. Run the ingest modules first.")
    else:
        print(f"Chunking {len(records)} documents ...\n")
        chunks = chunk_all(records)

        print(f"\n{'─' * 50}")
        print(f"Total chunks: {len(chunks)}")

        print("\nFirst 3 chunks of all documents:\n")
        for record in records:
            sample = [c for c in chunks if c["title"] == record["title"]][:6]
            for c in sample:
                print(f"  chunk {c['chunk_index']} | heading: '{c['heading']}'")
                print(f"  {c['text'].strip()}")
                print()
