"""A service that installs psycopg2 and not psycopg must stay on SQLAlchemy 2.0.

SQLAlchemy 2.1 opens a plain postgresql:// URL with psycopg. 2.0 opens it with psycopg2. On 2026-12-25 a loose pin
(>=2.0,<3) put 2.1 into the orion-body-roam image, and its place memory was down from the first start.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*([^#;]*)")


def _requirements(text: str) -> dict[str, str]:
    found = (_LINE.match(line) for line in text.splitlines())
    return {m[1].lower().replace("_", "-"): m[2].strip() for m in found if m}


def _may_get_2_1(text: str) -> bool:
    reqs = _requirements(text)
    if "sqlalchemy" not in reqs or not {"psycopg2", "psycopg2-binary"} & reqs.keys():
        return False
    if {"psycopg", "psycopg-binary"} & reqs.keys():
        return False
    return not re.search(r"==\s*2\.0\.|<\s*2\.1(?:\.0)?(?![\d.])|~=\s*2\.0\.", reqs["sqlalchemy"])


def test_the_rule_sees_a_loose_pin():
    assert _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg2-binary>=2.9,<3\n")
    assert _may_get_2_1("sqlalchemy\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy>=2.0,<2.10\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy<2.1.5\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<2.1\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy==2.0.*\npsycopg2-binary>=2.9,<3\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg[binary]>=3.2\npsycopg2-binary\n")


def test_no_service_with_only_psycopg2_can_get_sqlalchemy_2_1():
    files = sorted(REPO.glob("services/**/requirements*.txt"))
    assert files
    assert [str(f.relative_to(REPO)) for f in files if _may_get_2_1(f.read_text(encoding="utf-8"))] == []
