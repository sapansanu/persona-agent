"""Tests for chunking.py — splitting, short-fragment merging, and ID generation."""
from persona_agent.chunking import (
    MIN_CHUNK_CHARS,
    _make_id,
    _merge_short_chunks,
    _normalize_resume_headings,
    _real_word_count,
    chunk_record,
    split_by_headings,
)


# ── _real_word_count ──────────────────────────────────────────────────────────

def test_real_word_count_counts_alphabetic_words():
    assert _real_word_count("Master of Science Computer University") == 4  # "of" is < 3 chars

def test_real_word_count_ignores_numbers_and_punctuation():
    assert _real_word_count("37") == 0
    assert _real_word_count("3/5/26, 10:18 AM") == 0  # "AM" is 2 chars
    assert _real_word_count("_____ --- ###") == 0


# ── _make_id ──────────────────────────────────────────────────────────────────

def test_make_id_is_chromadb_safe():
    cid = _make_id("resume", "Jane's CV (2026)!", 3)
    assert all(ch.isalnum() or ch in "_-" for ch in cid)
    assert cid.endswith("_3")

def test_make_id_is_stable():
    assert _make_id("paper", "X", 1) == _make_id("paper", "X", 1)


# ── _normalize_resume_headings ────────────────────────────────────────────────

def test_normalize_promotes_bold_company_line_to_heading():
    text = "**Ciena** |  Software Engineer II"
    assert _normalize_resume_headings(text) == "### Ciena |  Software Engineer II"

def test_normalize_leaves_plain_bold_untouched():
    text = "**Languages:** Python, Java"  # no pipe → not a company line
    assert _normalize_resume_headings(text) == text


# ── split_by_headings ─────────────────────────────────────────────────────────

def test_split_by_headings_separates_sections():
    text = "# Intro\nhello\n\n## Details\nworld"
    sections = split_by_headings(text)
    assert len(sections) == 2
    assert "hello" in sections[0]["text"]
    assert "world" in sections[1]["text"]

def test_split_by_headings_no_headings_returns_whole_text():
    sections = split_by_headings("just a paragraph with no headings")
    assert len(sections) == 1
    assert sections[0]["heading"] == ""


# ── _merge_short_chunks ───────────────────────────────────────────────────────

def _short(text, heading="H"):
    return {"text": text, "heading": heading}

def test_short_header_merges_forward_into_following_long_chunk():
    long_body = "x " * MIN_CHUNK_CHARS  # safely over the threshold
    chunks = [_short("## Category Header", "cat"), _short(long_body, "body")]
    merged = _merge_short_chunks(chunks)
    assert len(merged) == 1
    assert "Category Header" in merged[0]["text"]
    assert merged[0]["heading"] == "body"  # keeps the long chunk's own heading

def test_trailing_short_group_becomes_its_own_chunk():
    # mirrors the resume EDUCATION case: short fragments at the end, no following body
    chunks = [
        _short("x " * MIN_CHUNK_CHARS, "experience"),
        _short("## EDUCATION", "edu"),
        _short("Master of Science San Francisco State University", "edu"),
    ]
    merged = _merge_short_chunks(chunks)
    assert len(merged) == 2
    assert "Master of Science" in merged[1]["text"]
    assert merged[1]["heading"] == "edu"

def test_pure_noise_trailing_fragment_is_dropped():
    chunks = [_short("x " * MIN_CHUNK_CHARS, "body"), _short("37", "page")]
    merged = _merge_short_chunks(chunks)
    assert len(merged) == 1  # the "37" page number is dropped, not emitted


# ── chunk_record (integration) ────────────────────────────────────────────────

def test_chunk_record_attaches_metadata_and_ids():
    record = {"source": "paper", "title": "T", "text": "# Head\n" + ("word " * 200)}
    chunks = chunk_record(record)
    assert chunks
    first = chunks[0]
    assert first["source"] == "paper"
    assert first["title"] == "T"
    assert first["chunk_index"] == 0
    assert first["id"].endswith("_0")

def test_chunk_record_preserves_short_trailing_education_section():
    # the bug we fixed: a short EDUCATION section must survive chunking
    record = {
        "source": "resume",
        "title": "CV",
        "text": (
            "## **EXPERIENCE**\n" + ("achievement " * 80) + "\n\n"
            "## **EDUCATION**\n## **Master of Science in Computer Science**\n"
            "_San Francisco State University | May 2018_"
        ),
    }
    chunks = chunk_record(record)
    assert any("Master of Science" in c["text"] for c in chunks)
