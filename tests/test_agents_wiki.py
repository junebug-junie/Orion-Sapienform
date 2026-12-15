""".agents/rules.md stays short, and .agents/wiki/ stays complete and linked."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / ".agents" / "rules.md"
WIKI = ROOT / ".agents" / "wiki"
# rules.md loads on every turn of every session. The file it replaced had grown to 37 KB.
# Over the limit: move detail to a wiki page, do not raise the number.
MAX_RULES_BYTES = 7000
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _pages() -> set[str]:
    return {p.name for p in WIKI.glob("*.md")} - {"README.md"}


def test_root_files_are_the_rules() -> None:
    for name in ("CLAUDE.md", "AGENTS.md"):
        assert (ROOT / name).is_symlink(), f"{name} must stay a link, or the two copies drift"
        assert (ROOT / name).resolve() == RULES.resolve()


def test_rules_stay_short() -> None:
    size = len(RULES.read_bytes())
    assert size <= MAX_RULES_BYTES, f"{size} bytes: move detail to .agents/wiki/ instead"


def test_readme_lists_every_page() -> None:
    index = (WIKI / "README.md").read_text(encoding="utf-8").split("## Old section numbers")[0]
    listed = set(re.findall(r"^- \[[^\]]+\]\(([a-z\-]+\.md)\)", index, flags=re.M))
    assert listed == _pages()


def test_pages_named_in_rules_exist() -> None:
    named = set(re.findall(r"`([a-z\-]+\.md)`", RULES.read_text(encoding="utf-8")))
    assert len(named) > 10, "the read-before-you-act table is gone"
    assert named <= _pages(), sorted(named - _pages())


def test_wiki_links_resolve() -> None:
    broken = [
        f"{page.name}: {target}"
        for page in sorted(WIKI.glob("*.md"))
        for target in _LINK.findall(page.read_text(encoding="utf-8"))
        if "://" not in target and not (page.parent / target).exists()
    ]
    assert not broken, broken


def test_old_section_numbers_still_lead_somewhere() -> None:
    """Hundreds of code comments say "CLAUDE.md section N"."""
    table = (WIKI / "README.md").read_text(encoding="utf-8").split("## Old section numbers")[1]
    cells = " ".join(row.split("|")[1] for row in table.splitlines() if row.startswith("| "))
    found = {int(n) for n in re.findall(r"\b(\d+)\b", cells)}
    assert set(range(2, 22)) <= found, sorted(set(range(2, 22)) - found)
    assert "0A" in cells and "1a" in cells


def test_scripts_point_at_their_pages() -> None:
    for script, page in [
        ("scripts/install_git_safety_hooks.sh", "git.md"),
        ("scripts/safe_docker_build.sh", "deployments.md"),
        ("scripts/rebuild_services_from_git_diff.sh", "deployments.md"),
    ]:
        head = "\n".join((ROOT / script).read_text(encoding="utf-8").splitlines()[:4])
        assert f".agents/wiki/{page}" in head, script
