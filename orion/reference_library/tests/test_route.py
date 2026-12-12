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
    assert page.startswith(
        "# 2310.19279\nAuthor: unspecified\nClass: paper\nForm: tool_digest\nSource: " + PAPER + "\n"
    )
    documents, passages = load_shelf(tmp_path, [])
    assert documents[0].form == "tool_digest"
    assert all(not p.text.startswith("Source:") for p in passages)
    assert search(documents, passages, "arxiv").status == "no_hits"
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


def test_write_error_is_not_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(self: Path, *_args: object, **_kwargs: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "write_text", denied)
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(tmp_path)}
    assert file_retained_fetch(TEXT, NEWS, "c" * 64, environ=env, root=tmp_path) == "not_written"


def test_seed_title_is_the_heading(tmp_path: Path) -> None:
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(tmp_path)}
    status = file_retained_fetch(
        TEXT, "https://arxiv.org/abs/2310.19279", SHA,
        title="Let's fail step by step", form="tool_digest", environ=env, root=tmp_path,
    )
    assert status == "written"
    page = (tmp_path / f"{SHA}.md").read_text(encoding="utf-8")
    assert page.startswith(
        "# Let's fail step by step\nAuthor: unspecified\nClass: paper\nForm: tool_digest\n"
        "Source: https://arxiv.org/abs/2310.19279\n"
    )


def test_repo_file_is_refused(tmp_path: Path) -> None:
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(tmp_path)}
    url = "file:///mnt/orion-fcc/repo/docs/superpowers/specs/example.md"
    assert file_retained_fetch(TEXT, url, SHA, environ=env, root=tmp_path) == "refused_source"
    assert list(tmp_path.glob("*.md")) == []
    shelf_url = (tmp_path / "note.md").as_uri()
    assert file_retained_fetch(TEXT, shelf_url, "d" * 64, environ=env, root=tmp_path) == "refused_source"
    assert file_retained_fetch(TEXT, NEWS, SHA, environ=env, root=tmp_path) == "written"


def test_root_inside_the_repo_is_refused() -> None:
    repo = Path(__file__).resolve().parents[3]
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(repo)}
    assert file_retained_fetch(TEXT, NEWS, SHA, environ=env, root=repo) == "refused_root"
    assert not (repo / f"{SHA}.md").exists()


def test_a_bad_hash_writes_nothing(tmp_path: Path) -> None:
    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(tmp_path)}
    assert file_retained_fetch(TEXT, NEWS, "../outside", environ=env, root=tmp_path) == "bad_hash"
    assert list(tmp_path.iterdir()) == []


def test_blank_lines_between_header_fields_do_not_quote_the_source(tmp_path: Path) -> None:
    (tmp_path / "placed.md").write_text(
        "# Let's Fail Step by Step\n"
        "\n"
        "Author: Yunjae Won\n"
        "\n"
        "Class: paper\n"
        "\n"
        "Source: arXiv:2612.15491v1, https://arxiv.org/abs/2612.15491. "
        "Text extracted from the PDF with pypdf; math and figure content did not survive extraction.\n"
        "\n"
        "Contrastive distillation trains a student.\n"
        "\n"
        "Source: the paper cites a prior result.\n",
        encoding="utf-8",
    )
    documents, passages = load_shelf(tmp_path, [])
    assert documents[0].form == "unknown"
    assert documents[0].author == "Yunjae Won"
    assert passages[0].text == "Contrastive distillation trains a student."
    assert search(documents, passages, "pypdf").status == "no_hits"
    found = search(documents, passages, "cites")
    assert found.status == "hits"
    assert "prior result" in found.hits[0].passage.text


def test_a_file_without_form_reads_as_unknown(tmp_path: Path) -> None:
    (tmp_path / "placed.md").write_text(
        "# Let's Fail Step by Step\nAuthor: Yunjae Won\nClass: paper\n\nThe paper text.\n",
        encoding="utf-8",
    )
    documents, _passages = load_shelf(tmp_path, [])
    assert documents[0].form == "unknown"


def test_hub_and_harness_name_one_host_directory() -> None:
    from orion.reference_library.route import HUB_SHELF_ROOT

    repo = Path(__file__).resolve().parents[3]
    hub_env = (repo / "services/orion-hub/.env_example").read_text(encoding="utf-8")
    harness_env = (repo / "services/orion-harness-governor/.env_example").read_text(encoding="utf-8")
    compose = (repo / "services/orion-hub/docker-compose.yml").read_text(encoding="utf-8")
    assert f"REFERENCE_LIBRARY_ROOT={HUB_SHELF_ROOT}" in hub_env
    assert "HUB_REFERENCE_LIBRARY_HOST=/mnt/orion-fcc/reference-library" in hub_env
    assert "REFERENCE_LIBRARY_ROOT=/mnt/orion-fcc/reference-library" in harness_env
    assert (
        "${HUB_REFERENCE_LIBRARY_HOST:-/mnt/orion-fcc/reference-library}:" + HUB_SHELF_ROOT
    ) in compose


def test_retain_stores_the_snapshot_and_does_not_file(tmp_path: Path) -> None:
    import asyncio

    from orion.schemas.reading import SourceFetchEvidenceV1
    from orion.world_pulse_read.fetch_text import retain_fetch_texts

    calls: list[tuple[object, ...]] = []

    class Conn:
        async def execute(self, *args: object) -> None:
            calls.append(args)

    item = SourceFetchEvidenceV1(
        url=NEWS, tool_name="WebFetch", content_chars=len(TEXT), content_text=TEXT,
    )
    kept = asyncio.run(retain_fetch_texts(Conn(), [item]))
    assert kept[0].content_text is None and kept[0].content_sha256
    assert calls and "INSERT INTO reading_document_snapshot" in str(calls[0][0])
    assert list(tmp_path.glob("*.md")) == []
