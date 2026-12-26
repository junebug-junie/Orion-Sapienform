"""Whatever installs psycopg2 and not psycopg must stay on SQLAlchemy 2.0.

SQLAlchemy 2.1 opens a plain postgresql:// URL with psycopg. 2.0 opens it with psycopg2. On 2026-12-25 a loose pin
(>=2.0,<3) put 2.1 into the orion-body-roam image, and its place memory was down from the first start.

Read here: every requirements file of the repo root, orion/ and services/, and every pip install line of a workflow,
with the files it names after -r.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*([^#;]*)")


def _requirements(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for m in filter(None, (_LINE.match(line) for line in text.splitlines())):
        found.setdefault(m[1].lower().replace("_", "-"), []).append(m[2].strip())
    return found


def _may_get_2_1(text: str) -> bool:
    reqs = _requirements(text)
    if "sqlalchemy" not in reqs or not {"psycopg2", "psycopg2-binary"} & reqs.keys():
        return False
    if {"psycopg", "psycopg-binary"} & reqs.keys():
        return False
    # Named twice: pip keeps to every bound, so one tight one is enough.
    return not any(re.search(r"==\s*2\.0\.|<\s*2\.1(?:\.0)?(?![\d.])|~=\s*2\.0\.", pin) for pin in reqs["sqlalchemy"])


def _installs(workflow: str, root: Path = REPO) -> list[str]:
    """Each pip install line of a workflow as requirements text, one package per line."""
    out = []
    for line in re.sub(r"\\\n", " ", workflow).splitlines():
        if line.lstrip().startswith("#") or "pip install" not in line:
            continue
        words = shlex.split(line.split("pip install", 1)[1], comments=True)
        named = [root / f for flag, f in zip(words, words[1:]) if flag in ("-r", "--requirement")]
        out.append("\n".join([w for w in words if not w.startswith("-")]
                             + [f.read_text(encoding="utf-8") for f in named if f.is_file()]))
    return out


def test_the_rule_sees_a_loose_pin():
    assert _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg2-binary>=2.9,<3\n")
    assert _may_get_2_1("sqlalchemy\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy>=2.0,<2.10\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy<2.1.5\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<2.1\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy==2.0.*\npsycopg2-binary>=2.9,<3\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg[binary]>=3.2\npsycopg2-binary\n")


def test_the_rule_reads_an_install_line(tmp_path):
    (tmp_path / "r.txt").write_text("psycopg2-binary>=2.9\n")
    loose = "      - run: pip install -r r.txt pytest \\\n          sqlalchemy\n"
    assert [_may_get_2_1(t) for t in _installs(loose, tmp_path)] == [True]
    tight = loose.replace("sqlalchemy", '"sqlalchemy==2.0.*"')
    assert [_may_get_2_1(t) for t in _installs(tight, tmp_path)] == [False]


def test_no_requirements_file_with_only_psycopg2_can_get_sqlalchemy_2_1():
    files = sorted({*REPO.glob("requirements*.txt"), *REPO.glob("orion/**/requirements*.txt"),
                    *REPO.glob("services/**/requirements*.txt")})
    assert files
    assert [str(f.relative_to(REPO)) for f in files if _may_get_2_1(f.read_text(encoding="utf-8"))] == []


def test_no_workflow_with_only_psycopg2_can_get_sqlalchemy_2_1():
    lines = [(f.name, text) for f in sorted((REPO / ".github/workflows").glob("*.yml"))
             for text in _installs(f.read_text(encoding="utf-8"))]
    assert lines
    assert [(name, text[:200]) for name, text in lines if _may_get_2_1(text)] == []
