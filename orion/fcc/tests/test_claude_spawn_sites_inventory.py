"""Every place that starts `claude -p` is listed here. A new one fails this test until someone decides
whether it can reach git or GitHub (then it must blank Claude Code's signature) or writes down why not."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SPAWN = re.compile(r'\[\s*(?:claude_bin|claude_path|self\.claude_bin|"claude"|\'claude\')\s*,\s*"(?:-p|--print)"')

# file -> None when it blanks the signature, or the reason it does not need to.
SITES: dict[str, str | None] = {
    "orion/harness/fcc_motor.py": None,
    "services/orion-room-companion/app/claude_session.py": (
        "companion runs with --tools '' and consult with Read,Grep,Glob: no Bash, so it cannot commit or open a PR; "
        "it already passes its own --settings (deny list), and a second flag broke its tests"
    ),
    "scripts/check_cortex_routing.py": (
        "a CI gate, not a spawn: only a comment there quotes the argv shape it looks for, so it runs no claude"
    ),
}


def _spawn_files() -> set[str]:
    out: set[str] = set()
    for pattern in ("orion/**/*.py", "services/*/**/*.py", "scripts/**/*.py"):
        for path in REPO.glob(pattern):
            rel = path.relative_to(REPO).as_posix()
            if "/tests/" in rel or "/evals/" in rel or "node_modules" in rel:
                continue
            try:
                if SPAWN.search(path.read_text(encoding="utf-8")):
                    out.add(rel)
            except (OSError, UnicodeDecodeError):
                continue
    return out


def test_every_claude_spawn_site_is_inventoried() -> None:
    assert _spawn_files() == set(SITES), (
        "A new `claude -p` spawn site appeared (or one went away). Add it to SITES: blank the signature "
        "with orion.fcc.claude_spawn.ATTRIBUTION_BLANK, or write why it cannot reach git or GitHub."
    )


def test_sites_marked_as_blanking_actually_reference_it() -> None:
    for rel, exempt_reason in SITES.items():
        text = (REPO / rel).read_text(encoding="utf-8")
        if exempt_reason is None:
            assert "attribution_argv" in text or "ATTRIBUTION_BLANK" in text, rel
        else:
            assert len(exempt_reason) > 20
