"""Hub's sync preview: full file list, head SHA, body map, organ ids. A failure is empty organ ids."""
from __future__ import annotations

import re
from pathlib import Path

from app.pr_review_brief_ledger import REVIEWS_BEGAN_AT
from app.pr_review_brief_preview import files_and_head, preview_pr
from app.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


class GitHub:
    def __init__(self, pages: dict[int, list], *, sha: str = "abc123", boom: bool = False):
        self.repo = "junebug-junie/Orion-Sapienform"
        self.pages = pages
        self.sha = sha
        self.boom = boom
        self.calls: list[str] = []

    def pull(self, number: int):
        if self.boom:
            raise RuntimeError("github down")
        return {"number": number, "head": {"sha": self.sha}}

    def _get(self, url: str):
        self.calls.append(url)
        page = int(url.rsplit("page=", 1)[-1])
        return self.pages.get(page, [])


def test_preview_pages_the_file_list_and_returns_organ_ids():
    page1 = [{"filename": f"services/hub/app/f{i}.py"} for i in range(100)]
    page2 = [{"filename": "services/hub/app/last.py"}, {"filename": ""}]
    gh = GitHub({1: page1, 2: page2}, sha="deadbeef")
    seen: list[list[str]] = []

    def mapper(files):
        seen.append(list(files))
        return [{"prefix": "services/hub/", "files": len(files), "organ_id": "organ:0123456789"}]

    out = preview_pr(4242, repo=gh.repo, enabled=True, github=gh, mapper=mapper)
    assert len(seen) == 1 and len(seen[0]) == 101
    assert out["mapped_head_sha"] == "deadbeef"
    assert out["organ_ids"] == ["organ:0123456789"]
    assert out["atlas_unavailable"] is False
    assert out["error"] is None
    assert len(gh.calls) == 2  # a short second page stops the walk
    files, sha = files_and_head(gh, 4242)
    assert sha == "deadbeef" and files[-1] == "services/hub/app/last.py"


def test_a_github_failure_returns_empty_organ_ids():
    gh = GitHub({}, boom=True)
    out = preview_pr(7, repo="o/r", enabled=True, github=gh, mapper=lambda files: [{"organ_id": "organ:0123456789"}])
    assert out["organ_ids"] == [] and out["files"] == [] and out["mapped_head_sha"] == ""
    assert out["error"] and "github down" in out["error"]
    assert out["atlas_unavailable"] is False


def test_an_empty_file_list_is_not_an_atlas_failure():
    gh = GitHub({1: []})
    out = preview_pr(7, repo="o/r", enabled=True, github=gh, mapper=lambda files: [])
    assert out["files"] == [] and out["organ_ids"] == [] and out["error"] is None
    assert out["atlas_unavailable"] is False


def test_atlas_unavailable_stays_the_atlas_read_when_files_exist():
    class Mapped(list):
        atlas_unavailable = True

    gh = GitHub({1: [{"filename": "services/hub/app/main.py"}]})
    out = preview_pr(7, repo="o/r", enabled=True, github=gh, mapper=lambda files: Mapped())
    assert out["files"] == ["services/hub/app/main.py"]
    assert out["atlas_unavailable"] is True and out["error"] is None


def test_the_kill_switch_does_not_call_github():
    gh = GitHub({1: [{"filename": "services/hub/app/main.py"}]})
    out = preview_pr(7, repo="o/r", enabled=False, github=gh, mapper=lambda files: (_ for _ in ()).throw(AssertionError("mapped")))
    assert out["error"] == "disabled" and out["organ_ids"] == []
    assert gh.calls == []


def test_the_route_and_the_cutoff_ship_with_the_service():
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    example = (ROOT / ".env_example").read_text(encoding="utf-8")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert '@app.get("/body-map-preview/{pr_number}")' in main
    keys = [
        "BODY_CHANGE_REVIEW_BRIEF_ENABLED",
        "BODY_CHANGE_REVIEW_NOT_BEFORE",
        "BODY_CHANGE_REVIEW_LEDGER_DIR",
        "ORION_DIG_NOW_ROOT",
        "FALKORDB_URI",
        "FALKORDB_BUS_GRAPH",
    ]
    aliases = {f.alias for f in Settings.model_fields.values()}
    for key in keys:
        assert re.search(rf"^{key}=", example, re.M), key
        assert f"{key}=${{{key}:-" in compose, key
        assert key in aliases, key
    assert re.search(r"^BODY_CHANGE_REVIEW_BRIEF_ENABLED=true$", example, re.M)
    assert "BODY_CHANGE_REVIEW_BRIEF_ENABLED=${BODY_CHANGE_REVIEW_BRIEF_ENABLED:-true}" in compose
    assert f"BODY_CHANGE_REVIEW_NOT_BEFORE={REVIEWS_BEGAN_AT}" in example
    assert f"BODY_CHANGE_REVIEW_NOT_BEFORE=${{BODY_CHANGE_REVIEW_NOT_BEFORE:-{REVIEWS_BEGAN_AT}}}" in compose
    assert "ORION_DIG_NOW_ROOT_HOST=" in example
    assert "${ORION_DIG_NOW_ROOT_HOST:-/mnt/scripts/Orion-Sapienform}:${ORION_DIG_NOW_ROOT:-/mnt/scripts/Orion-Sapienform}:ro" in compose
    assert Settings.model_fields["review_brief_enabled"].default is True
    assert Settings.model_fields["review_brief_not_before"].default.isoformat() == REVIEWS_BEGAN_AT
    assert "ORION_DIG_NOW_ROOT_HOST" not in aliases
