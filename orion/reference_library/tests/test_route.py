"""A retained fetch becomes one shelf file. The same text does not become two."""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.reference_library.route import file_retained_fetch, shelf_markdown, write_retained_fetch
from orion.reference_library.shelf import ShelfError, load_shelf, search


PAPER = "https://arxiv.org/pdf/2310.19279"
NEWS = "https://example.com/news/plasma-voyager"
TEXT = "Voyager crossed the plasma boundary in 2012.\n\nThe instrument kept counting."
SHA = "a" * 64


def test_arxiv_file_is_a_paper_and_search_finds_it(tmp_path: Path) -> None:
    status = write_retained_fetch(tmp_path, text=TEXT, url=PAPER, sha256=SHA)
    assert status == "written"
    page = (tmp_path / f"{SHA}.md").read_text(encoding="utf-8")
    assert page.startswith("# 2310.19279\nAuthor: unspecified\nClass: paper\n")
    assert "Source: " + PAPER in page
    documents, passages = load_shelf(tmp_path, [])
    assert len(documents) == 1
    assert documents[0].author == "unspecified"
    assert documents[0].source_class == "paper"
    found = search(documents, passages, "voyager plasma")
    assert found.status == "hits"
    assert "plasma boundary" in found.hits[0].passage.text


def test_same_text_is_one_file(tmp_path: Path) -> None:
    assert write_retained_fetch(tmp_path, text=TEXT, url=NEWS, sha256=SHA) == "written"
    assert write_retained_fetch(tmp_path, text=TEXT + "\nmore", url=NEWS, sha256=SHA) == "already_there"
    assert list(tmp_path.glob("*.md")) == [tmp_path / f"{SHA}.md"]
    assert "more" not in (tmp_path / f"{SHA}.md").read_text(encoding="utf-8")


def test_news_url_is_an_article(tmp_path: Path) -> None:
    write_retained_fetch(tmp_path, text=TEXT, url=NEWS, sha256="b" * 64)
    assert load_shelf(tmp_path, [])[0][0].source_class == "article"


def test_orion_is_not_an_author() -> None:
    with pytest.raises(ShelfError):
        shelf_markdown(text=TEXT, url=NEWS, author="Orion")


def test_flag_off_writes_nothing(tmp_path: Path) -> None:
    env = {"REFERENCE_LIBRARY_ENABLED": "0", "REFERENCE_LIBRARY_ROOT": str(tmp_path)}
    assert file_retained_fetch(TEXT, NEWS, SHA, environ=env) == "disabled"
    assert list(tmp_path.iterdir()) == []


def test_missing_directory_does_not_raise(tmp_path: Path) -> None:
    missing = tmp_path / "absent"
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(missing)}
    assert file_retained_fetch(TEXT, NEWS, SHA, environ=env, root=missing) == "root_missing"


def test_read_only_directory_does_not_raise(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(locked)}
    try:
        assert file_retained_fetch(TEXT, NEWS, "c" * 64, environ=env, root=locked) == "not_written"
    finally:
        locked.chmod(0o755)


def test_retain_writes_the_shelf_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from orion.schemas.reading import SourceFetchEvidenceV1
    from orion.world_pulse_read.fetch_text import retain_fetch_texts

    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(tmp_path))

    class Conn:
        async def execute(self, *_args: object) -> None:
            return None

    item = SourceFetchEvidenceV1(
        url=NEWS, tool_name="WebFetch", content_chars=len(TEXT), content_text=TEXT,
    )
    kept = asyncio.run(retain_fetch_texts(Conn(), [item]))
    assert kept[0].content_text is None and kept[0].content_sha256
    assert list(tmp_path.glob("*.md")) == [tmp_path / f"{kept[0].content_sha256}.md"]
