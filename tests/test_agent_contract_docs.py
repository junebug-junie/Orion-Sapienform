"""CLAUDE.md names every docs/agent-contract/*.md it points to; keep the two in step."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAUDE = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
DOCS = ROOT / "docs" / "agent-contract"


def _listed_names() -> set[str]:
    line = next(l for l in CLAUDE.splitlines() if l.startswith("> Long-form procedures live in"))
    tail = line.split("load on demand:", 1)[1].split(". ", 1)[0]
    return {n.strip().rstrip(".") for n in tail.split(",") if n.strip()}


def test_pointer_line_matches_directory() -> None:
    on_disk = {p.stem for p in DOCS.glob("*.md")}
    assert _listed_names() == on_disk


def test_every_doc_path_cited_in_claude_md_exists() -> None:
    cited = set(re.findall(r"docs/agent-contract/([A-Za-z0-9_\-]+\.md)", CLAUDE))
    assert cited, "CLAUDE.md should cite at least one agent-contract doc"
    missing = sorted(n for n in cited if not (DOCS / n).is_file())
    assert not missing, missing


def test_design_mode_headings_match_canonical_doc() -> None:
    line = next(l for l in CLAUDE.splitlines() if l.startswith("Required output headings:"))
    in_claude = [h.strip() for h in line.split(":", 1)[1].split(". ", 1)[0].split(",")]
    doc = (DOCS / "design-mode.md").read_text(encoding="utf-8")
    in_doc = re.findall(r"^## (.+)$", doc, flags=re.M)
    assert in_claude == in_doc


def test_scripts_point_at_their_docs() -> None:
    for script, doc in [
        ("scripts/install_git_safety_hooks.sh", "git-worktree-hooks.md"),
        ("scripts/safe_docker_build.sh", "docker-deploy.md"),
        ("scripts/rebuild_services_from_git_diff.sh", "docker-deploy.md"),
    ]:
        head = "\n".join((ROOT / script).read_text(encoding="utf-8").splitlines()[:4])
        assert f"docs/agent-contract/{doc}" in head, script
