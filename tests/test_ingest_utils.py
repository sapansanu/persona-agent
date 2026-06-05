"""Tests for ingest/utils.py — markdown cleaning and file writing."""
from persona_agent.ingest.utils import clean_markdown, write_text


# ── clean_markdown ────────────────────────────────────────────────────────────

def test_clean_removes_picture_text_blocks():
    raw = (
        "Real article prose.\n"
        "**----- Start of picture text -----**\n"
        "nav bar junk and ads\n"
        "**----- End of picture text -----**\n"
        "More real prose."
    )
    out = clean_markdown(raw)
    assert "nav bar junk" not in out
    assert "Real article prose." in out
    assert "More real prose." in out

def test_clean_removes_omitted_picture_placeholder():
    raw = "**==> picture [p1] intentionally omitted <==**\nKeep this."
    out = clean_markdown(raw)
    assert "intentionally omitted" not in out
    assert "Keep this." in out

def test_clean_fixes_ocr_bullet_artifact():
    out = clean_markdown("e Built a thing\ne Shipped it")
    assert "- Built a thing" in out
    assert "- Shipped it" in out

def test_clean_collapses_excess_blank_lines():
    out = clean_markdown("a\n\n\n\n\nb")
    assert out == "a\n\nb"


# ── write_text ────────────────────────────────────────────────────────────────

def test_write_text_creates_parent_dirs(tmp_path):
    target = tmp_path / "nested" / "deep" / "file.md"
    returned = write_text(target, "hello")
    assert returned == target
    assert target.read_text(encoding="utf-8") == "hello"

def test_write_text_overwrites_existing(tmp_path):
    target = tmp_path / "f.md"
    write_text(target, "first")
    write_text(target, "second")
    assert target.read_text(encoding="utf-8") == "second"
