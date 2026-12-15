"""The read pipeline files the seed page under the seed title and leaves siblings to their own URL."""
from __future__ import annotations

from pathlib import Path

from orion.schemas.reading import SourceFetchEvidenceV1
from orion.schemas.world_pulse_read import WorldPulseReadSeedV1
from scripts.world_pulse_read_pipeline import WorldPulseReadPipeline


def _seed() -> WorldPulseReadSeedV1:
    return WorldPulseReadSeedV1(
        seed_id="reading:1",
        kind="reading",
        run_id="run",
        url="https://arxiv.org/abs/2310.19279",
        title="Let's fail step by step",
    )


def test_seed_title_stays_on_the_seed_url(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(tmp_path))
    seed = _seed()
    seed_text = "The seed page says plasma."
    sibling = "The pdf export says figures."
    repo = "The design note stays in the repo."
    evidence = [
        SourceFetchEvidenceV1(
            url=seed.url, tool_name="WebFetch", content_chars=len(seed_text), content_text=seed_text,
        ),
        SourceFetchEvidenceV1(
            url="https://arxiv.org/pdf/2310.19279", tool_name="WebFetch",
            content_chars=len(sibling), content_text=sibling,
        ),
        SourceFetchEvidenceV1(
            url="file:///mnt/orion-fcc/repo/docs/note.md", tool_name="WebFetch",
            content_chars=len(repo), content_text=repo,
        ),
    ]
    WorldPulseReadPipeline._file_reading_on_shelf(object(), seed, evidence, None)
    pages = sorted(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.md"))
    assert len(pages) == 2
    assert pages[0].startswith("# 2310.19279\n")
    assert pages[1].startswith("# Let's fail step by step\n")
    assert "Form: tool_digest" in pages[0] and "Form: tool_digest" in pages[1]
    assert repo not in pages[0] and repo not in pages[1]


def test_document_bytes_use_the_seed_title_and_source_text(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(tmp_path))
    sha = "b" * 64
    WorldPulseReadPipeline._file_reading_on_shelf(
        object(), _seed(), [], (sha, "Hub read these bytes."),
    )
    page = (tmp_path / f"{sha}.md").read_text(encoding="utf-8")
    assert page.startswith("# Let's fail step by step\nAuthor: unspecified\nClass: paper\nForm: source_text\n")
