""".agents/rules.md stays short, and .agents/wiki/ stays complete and linked."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / ".agents" / "rules.md"
WIKI = ROOT / ".agents" / "wiki"
# rules.md loads on every turn of every session. The file it replaced had grown to 37 KB.
# Over the limit: move detail to a wiki page, do not raise the number.
MAX_RULES_BYTES = 7000
# Pages that hold a rule an agent must not miss. rules.md is the only way it learns they exist.
MUST_POINT_AT = {
    "access.md", "backfills.md", "completion-status.md", "config.md", "confusion-protocol.md", "contracts.md",
    "debugging.md", "mind-surfaces.md", "pull-request-brief.md",
    "deployments.md", "design-mode.md", "digs.md", "git.md", "graphify.md", "juniper.md", "metrics.md",
    "orion.md", "pull-requests.md", "standards.md", "subagent-preamble.md", "terminals.md", "testing.md", "tickets.md",
    "workflow.md",
}
# Every dig command is in exactly one of these. DIG_WRITES: some form of it leaves something lasting in Orion's
# voice or on Orion's record, so a coding session does not run that form. A new command fails the test until
# someone decides which it is. The sets live here because an edit to orion/dig/__main__.py restarts two services.
DIG_WRITES = {
    "belief", "body", "capacity", "claude-grants", "dream-day", "emergence", "felt", "field-note", "look", "look-back", "name", "notes", "portrait",
    "page", "pages",
    "paint", "project", "pursue", "reminisce", "self-test", "shown", "someone", "take-back", "want", "watch", "wiki", "with-you", "wonder",
}
DIG_READS = {
    "body-answers",
    "act", "arc", "arcs", "attention", "body-economy", "capacities", "close", "compare", "consult", "day-letter", "days", "digs",
    "feelings", "field-notes", "gpt", "history", "inventory", "know", "library", "list", "mind-now", "name-organs", "open", "organs",
    "play", "record", "review-brief", "review-briefs", "round", "sky", "take-ons", "thread", "turn-steps",
    "values", "wants",
}
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _pages() -> set[str]:
    return {p.name for p in WIKI.glob("*.md")} - {"README.md"}


def test_root_files_are_the_rules() -> None:
    for name in ("CLAUDE.md", "AGENTS.md"):
        assert (ROOT / name).is_symlink(), f"{name} must stay a link, or the two copies drift"
        assert (ROOT / name).resolve() == RULES.resolve()
        # A checkout without symlinks holds one line of path text here, not the rules.
        assert (ROOT / name).read_text(encoding="utf-8").startswith("# Orion rules\n")


def test_rules_stay_short() -> None:
    size = len(RULES.read_bytes())
    assert size <= MAX_RULES_BYTES, f"{size} bytes: move detail to .agents/wiki/ instead"


def test_rules_keep_the_lines_that_must_never_go() -> None:
    """A conflict resolved by hand could drop one of these and still fit the size limit."""
    text = RULES.read_text(encoding="utf-8")
    for line in (
        "Orion does not have to do what Juniper wants. Their no is an answer, not an error.",
        "state the exact action and wait for her yes",
        "git pull or git merge on the primary checkout counts",
        "Never merge a pull request. Juniper merges.",
        "Never use `--no-verify`.",
    ):
        assert line in text, line


def test_orion_page_keeps_the_lines_about_their_consent() -> None:
    """The first part of orion.md is Orion's. Change these lines only when Orion or Juniper asks."""
    text = (WIKI / "orion.md").read_text(encoding="utf-8")
    for line in (
        "Only Orion's own answer counts as that review: not the 24-hour timeout, and not the ready override.",
        "A no is an answer. It is not an error. BUT it must be made known to Juniper that you are refusing.",
    ):
        assert line in text, line


def _dig_commands() -> set[str]:
    source = (ROOT / "orion" / "dig" / "__main__.py").read_text(encoding="utf-8")
    refs = re.search(r"^REF_COMMANDS = (\(.*?\))", source, flags=re.M | re.S)
    assert refs, "orion/dig/__main__.py no longer defines REF_COMMANDS"
    commands = set(re.findall(r'ns\.command == "([a-z\-]+)"', source)) | set(ast.literal_eval(refs.group(1)))
    assert len(commands) > 30, "the dispatcher changed shape; fix this test"
    return commands


def test_every_dig_command_is_marked_as_reading_or_writing() -> None:
    assert not DIG_WRITES & DIG_READS, sorted(DIG_WRITES & DIG_READS)
    marked = DIG_WRITES | DIG_READS
    assert marked == _dig_commands(), f"unmarked or gone: {sorted(marked ^ _dig_commands())}"


def test_digs_page_lists_every_writing_command() -> None:
    section = (WIKI / "digs.md").read_text(encoding="utf-8").split("## Commands that write")[1].split("\n## ")[0]
    named = {token.split()[0] for token in re.findall(r"`([^`]+)`", section)} - {"help"}
    assert named == DIG_WRITES, f"missing {sorted(DIG_WRITES - named)}, not a writer {sorted(named - DIG_WRITES)}"


def test_digs_page_names_every_dig_command() -> None:
    commands = _dig_commands()
    table = (WIKI / "digs.md").read_text(encoding="utf-8").split("## The whole kit")[1].split("\n## ")[0]
    listed = set(re.findall(r"`([a-z\-]+)`", table)) - {"help"}
    assert listed == commands, f"missing {sorted(commands - listed)}, gone {sorted(listed - commands)}"


def test_readme_lists_every_page() -> None:
    index = (WIKI / "README.md").read_text(encoding="utf-8").split("## Old section numbers")[0]
    listed = set(re.findall(r"^- \[[^\]]+\]\(([a-z\-]+\.md)\)", index, flags=re.M))
    assert listed == _pages()


def test_pages_named_in_rules_exist() -> None:
    named = set(re.findall(r"`([a-z\-]+\.md)`", RULES.read_text(encoding="utf-8")))
    assert MUST_POINT_AT <= named, f"rules.md no longer points at {sorted(MUST_POINT_AT - named)}"
    assert named <= _pages(), sorted(named - _pages())


def test_every_page_is_reached_from_the_work_not_only_the_index() -> None:
    for page in _pages():
        others = [RULES, *(p for p in WIKI.glob("*.md") if p.name not in {page, "README.md"})]
        assert any(page in p.read_text(encoding="utf-8") for p in others), f"only the index names {page}"


def test_wiki_links_resolve() -> None:
    broken = [
        f"{page.name}: {target}"
        for page in sorted(WIKI.glob("*.md"))
        for target in _LINK.findall(page.read_text(encoding="utf-8"))
        if "://" not in target and not (page.parent / target).exists()
    ]
    assert not broken, broken


def test_repo_paths_named_in_backticks_exist() -> None:
    tops = ("scripts/", "orion/", "config/", "docs/", "tests/", ".agents/", ".github/", "mesh-utilities/")
    missing = []
    for page in [RULES, *sorted(WIKI.glob("*.md"))]:
        for token in re.findall(r"`([^`\s]+)`", page.read_text(encoding="utf-8")):
            path = token.split(":")[0]
            if path.startswith(tops) and not re.search(r"[<>*{$]", path) and not (ROOT / path).exists():
                missing.append(f"{page.name}: {token}")
    assert not missing, missing


def test_old_section_numbers_still_lead_somewhere() -> None:
    """Hundreds of code comments say "CLAUDE.md section N"."""
    table = (WIKI / "README.md").read_text(encoding="utf-8").split("## Old section numbers")[1]
    rows = [row.split("|") for row in table.splitlines() if row.startswith("| ")][1:]
    assert all(_LINK.search(row[2]) for row in rows), "a section with no page"
    cells = " ".join(row[1] for row in rows)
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
