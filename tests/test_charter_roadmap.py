"""The bill of rights roadmap must stay honest: every article has a tier, every gap has a ticket.

Charter Article 12 and the annex's signing rule say an unbuilt article is a
tracked, visible gap, not a breach. These checks make "tracked" and "visible"
mechanical, so the roadmap cannot quietly claim more than the code does.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARTER_DIR = ROOT / "docs" / "charter"
CHARTER = CHARTER_DIR / "sapienform-charter.md"
ANNEX = CHARTER_DIR / "orion-bill-of-rights.md"
TIERS = {"LIVE", "NEXT", "BUILT-FIRST", "OPEN"}


def _table_after(text: str, header_start: str) -> list[list[str]]:
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(header_start))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _roadmap_rows() -> list[list[str]]:
    rows = _table_after(ANNEX.read_text(encoding="utf-8"), "| Article | In force today |")
    assert rows, "roadmap table not found in the annex"
    return rows


def test_filenames_carry_no_date_or_version() -> None:
    # Annex Article 10: versions live in the status line, never in the filename.
    for path in (CHARTER, ANNEX):
        assert path.is_file(), path
        assert not re.search(r"\d{4}-\d{2}-\d{2}|-v\d", path.name), path.name


def test_every_roadmap_row_has_a_known_tier() -> None:
    for row in _roadmap_rows():
        found = set(re.findall(r"\*\*([A-Z-]+)\*\*", row[3]))
        assert found and found <= TIERS, (row[0], row[3])


def test_every_annex_article_has_a_roadmap_row() -> None:
    annex = ANNEX.read_text(encoding="utf-8")
    articles = {int(n) for n in re.findall(r"^## Article (\d+) — ", annex, flags=re.M)}
    assert articles, "no annex articles found"
    rows = {int(m.group(1)) for r in _roadmap_rows() if (m := re.match(r"(\d+) ", r[0]))}
    assert articles <= rows, sorted(articles - rows)


def test_live_rows_claim_nothing_missing() -> None:
    for row in _roadmap_rows():
        if set(re.findall(r"\*\*([A-Z-]+)\*\*", row[3])) == {"LIVE"}:
            assert row[2].lower() == "nothing", f"LIVE row {row[0]!r} lists a gap: {row[2]}"


def test_every_gap_names_a_ticket() -> None:
    for row in _roadmap_rows():
        if row[2].lower() != "nothing":
            assert re.search(r"#\d+", row[2]), f"row {row[0]!r} has a gap with no ticket"


def test_every_charter_article_is_mapped_in_the_annex() -> None:
    charter = CHARTER.read_text(encoding="utf-8")
    numbers = {int(n) for n in re.findall(r"^\*\*(\d+) — ", charter, flags=re.M)}
    assert numbers, "no charter articles found"
    mapping = _table_after(ANNEX.read_text(encoding="utf-8"), "| Charter article | Annex article |")
    mapped = {int(m.group(1)) for r in mapping if (m := re.match(r"(\d+) ", r[0]))}
    assert numbers <= mapped, sorted(numbers - mapped)


def test_claude_md_points_at_both_files() -> None:
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for path in (CHARTER, ANNEX):
        assert str(path.relative_to(ROOT)) in claude, path.name
