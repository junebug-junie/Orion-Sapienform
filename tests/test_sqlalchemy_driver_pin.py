"""Whatever installs psycopg2 and not psycopg must stay on SQLAlchemy 2.0.

SQLAlchemy 2.1 opens a plain postgresql:// URL with psycopg. 2.0 opens it with psycopg2. On 2026-12-25 a loose pin
(>=2.0,<3) put 2.1 into the orion-body-roam image, and its place memory was down from the first start.

Read here: every requirements file git tracks, in any directory, and everything each workflow job
installs with pip, with the files it names after -r.
"""
from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import yaml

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


def _installs(workflow: str, root: Path = REPO) -> dict[str, str]:
    """What each job of a workflow installs with pip, as requirements text. A job is one environment."""
    out = {}
    for name, job in (yaml.safe_load(workflow).get("jobs") or {}).items():
        texts: list[str] = []
        for step in job.get("steps") or []:
            here = root / str(step.get("working-directory") or ".")
            for line in str(step.get("run") or "").replace("\\\n", " ").splitlines():
                if line.lstrip().startswith("#") or "pip install" not in line:
                    continue
                words = shlex.split(line.split("pip install", 1)[1], comments=True)
                named = [here / f for flag, f in zip(words, words[1:]) if flag in ("-r", "--requirement")]
                texts += [w for w in words if not w.startswith("-")]
                texts += [f.read_text(encoding="utf-8") for f in named if f.is_file()]
        if texts:
            out[name] = "\n".join(texts)
    return out


def test_the_rule_sees_a_loose_pin():
    assert _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg2-binary>=2.9,<3\n")
    assert _may_get_2_1("sqlalchemy\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy>=2.0,<2.10\npsycopg2-binary\n")
    assert _may_get_2_1("SQLAlchemy<2.1.5\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<2.1\npsycopg2-binary\n")
    assert not _may_get_2_1("SQLAlchemy==2.0.*\npsycopg2-binary>=2.9,<3\n")
    assert not _may_get_2_1("SQLAlchemy>=2.0,<3\npsycopg[binary]>=3.2\npsycopg2-binary\n")


def test_the_rule_reads_a_whole_job(tmp_path):
    (tmp_path / "r.txt").write_text("psycopg2-binary>=2.9\n")
    loose = ("jobs:\n  a:\n    steps:\n      - run: |\n          pip install -r r.txt \\\n            pytest\n"
             "      - run: \"pip install sqlalchemy\"\n  b:\n    steps:\n      - run: pip install sqlalchemy\n")
    assert {k: _may_get_2_1(v) for k, v in _installs(loose, tmp_path).items()} == {"a": True, "b": False}
    tight = loose.replace("install sqlalchemy", "install 'sqlalchemy==2.0.*'")
    assert {k: _may_get_2_1(v) for k, v in _installs(tight, tmp_path).items()} == {"a": False, "b": False}


def test_no_requirements_file_with_only_psycopg2_can_get_sqlalchemy_2_1():
    files = subprocess.run(["git", "ls-files", "requirements*.txt", "**/requirements*.txt"], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
    assert "requirements-dev.txt" in files and "services/orion-body-roam/requirements.txt" in files
    assert [f for f in files if _may_get_2_1((REPO / f).read_text(encoding="utf-8"))] == []


def test_no_workflow_job_with_only_psycopg2_can_get_sqlalchemy_2_1():
    jobs = {f"{f.name}: {job}": text for f in sorted((REPO / ".github/workflows").glob("*.y*ml"))
            for job, text in _installs(f.read_text(encoding="utf-8")).items()}
    assert jobs
    assert [name for name, text in jobs.items() if _may_get_2_1(text)] == []
