"""PLAN.md, the changed-file close rule, and the every-5th-step review (orion/dig/project_plan.py)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orion.dig import project as pr
from orion.dig import project_plan as pp

WHY = "Juniper said go build it; a guessing game played from my own\n  camera readings for the day"


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "-C", str(folder), *args],
        capture_output=True, text=True, check=True).stdout.strip()


def _commit(folder: Path, **files: str) -> str:
    """Real git commit. A key's ``__`` is a dot, ``_in_`` a slash."""
    for key, text in files.items():
        path = folder / key.replace("_in_", "/").replace("__", ".")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "--allow-empty", "-m", "step")
    return _git(folder, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "proj"
    folder.mkdir()
    _git(folder, "init", "-q")
    return folder


# --- reading the plan ---------------------------------------------------------------------------


def test_plan_statuses_are_told_apart_and_nothing_unsafe_is_read(tmp_path: Path) -> None:
    assert pp.read_plan(str(tmp_path / "gone")) == ("unread", "")
    assert pp.read_plan(str(tmp_path)) == ("missing", "")
    plan = tmp_path / "PLAN.md"
    plan.write_text(" \n")
    assert pp.read_plan(str(tmp_path)) == ("empty", "")
    plan.write_text("next: tests\x00\n")
    assert pp.read_plan(str(tmp_path)) == ("ok", "next: tests")
    plan.write_text("é" * pp.PLAN_MAX_BYTES)
    status, text = pp.read_plan(str(tmp_path))
    assert status == "too_long" and set(text) == {"é"}
    plan.unlink()
    secret = tmp_path / "secret"
    secret.write_text("password")
    plan.symlink_to(secret)
    assert pp.read_plan(str(tmp_path)) == ("unread", "")
    plan.unlink()
    os.mkfifo(plan)  # a plain open would hang here
    assert pp.read_plan(str(tmp_path)) == ("unread", "")


def test_plan_block_says_there_is_no_plan_and_never_shows_an_empty_one() -> None:
    for status, words in (("missing", "has no PLAN.md yet"), ("empty", "but it is empty")):
        block = pp.plan_block(status, "")
        assert words in block and "also do one piece of the work" in block and "---" not in block
    block = pp.plan_block("unread", "", behind=True)
    assert "could not be read" in block and "no PLAN.md" not in block and "The plan is behind" in block


def test_plan_block_fits_the_room_and_hides_an_old_concern_ref() -> None:
    block = pp.plan_block("ok", "prime_concern:0123456789abcdef next: tests")
    assert "next: tests" in block and "prime_concern:" not in block and "behind" not in block
    block = pp.plan_block("ok", "x" * 7000, behind=True, room=2000)
    assert len(block) <= 2000 and "only its start is above" in block


# --- changed names ------------------------------------------------------------------------------


def test_changed_names_against_real_git(repo: Path) -> None:
    first = _commit(repo, PLAN__md="plan", src_in_a__py="1", keep__py="k")
    assert pp.changed_names(str(repo), None, first) == {"PLAN.md": True, "src": False, "keep.py": True}
    work = _commit(repo, src_in_a__py="2")
    assert pp.changed_names(str(repo), first, work) == {"src": False}
    (repo / "PLAN.md").unlink()
    gone = _commit(repo, keep__py="k2")
    assert pp.changed_names(str(repo), work, gone) == {"PLAN.md": False, "keep.py": True}
    assert pp.changed_names(str(repo), gone, _commit(repo)) == {}


def test_changed_names_is_none_when_objects_are_packed_or_ids_are_bad(repo: Path) -> None:
    first = _commit(repo, a__py="1")
    second = _commit(repo, a__py="2")
    assert pp.changed_names(str(repo), "0" * 40, second) is None
    assert pp.changed_names(str(repo), "nope", second) is None
    assert pp.changed_names(str(repo), first, None) is None
    assert pp.changed_names(str(repo.parent), first, second) is None
    _git(repo, "gc", "-q")
    assert pp.changed_names(str(repo), first, second) is None


# --- the close rule -----------------------------------------------------------------------------


def test_close_rule_for_plan_and_work() -> None:
    def close(changed):
        v = pr.judge_step("a", "b", changed=changed)
        return v.produced, v.artifact, v.note, v.plan_updated

    assert close({"PLAN.md": True, "x.py": True}) == (1, "b", None, True)
    assert close({"x.py": True}) == (1, "b", None, False)
    assert close({"PLAN.md": False, "x.py": True}) == (1, "b", None, False)  # the plan was deleted
    assert close({"PLAN.md": True}) == (0, None, "plan only", True)
    assert close({"PLAN.md": True, "REVIEW.json": True}) == (0, None, "plan only", True)
    # Nothing ran ahead of the plan, so the next prompt must not call it behind.
    assert close({"REVIEW.json": True}) == (0, None, "review only", None)
    assert close({"PLAN.md": False}) == (0, None, "plan only", None)
    assert close({}) == (0, None, "commit changed no files", None)
    assert close(None) == (1, "b", "(files unread)", None)  # names unread: credited as before, and the row says so
    # No credited commit: the names never turn it into one.
    assert pr.judge_step("a", "a", changed={"x.py": True}) == pr.StepVerdict(0, None, "no lasting trace")


# --- the review ---------------------------------------------------------------------------------


def test_review_is_due_on_every_5th_step() -> None:
    assert [n for n in range(12) if pp.review_due(n)] == [4, 9]
    assert pp.review_due(4) == 5


def _review(repo: Path, **over: object) -> pr.StepReview:
    body = {"step": 5, "verdict": "on_purpose", "quote": "a guessing game played from my own camera", "commits": []}
    (repo / "REVIEW.json").write_text(json.dumps({**body, **over}))
    return pp.read_review(str(repo), WHY, 5)


def test_review_is_stored_only_with_a_real_quote_and_real_commits(repo: Path) -> None:
    assert pp.read_review(str(repo), WHY, 5).refused == "REVIEW.json missing"
    sha = _commit(repo, a__py="1")
    good = _review(repo, commits=[sha[:8], sha])
    assert good == pr.StepReview("on_purpose", "a guessing game played from my own camera", (sha,), None)
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    for over, words in (
        ({"quote": "a game about trains and stations"}, "not in the project's why"),
        ({"quote": "game"}, "too short"),
        ({"quote": ""}, "missing"),
        ({"commits": []}, "1 to 20"),
        ({"commits": ["f" * 40]}, "could not be read"),
        ({"commits": [tree]}, "could not be read"),  # a real object, not a commit
        ({"commits": ["../../x"]}, "could not be read"),
        ({"verdict": "fine"}, "not one of"),
        ({"verdict": ["stop"]}, "not one of"),
        ({"step": 4}, "for step '4', not step 5"),  # the last review, left in the folder
    ):
        got = _review(repo, **{"commits": [sha], **over})
        assert got.verdict is None and got.quote is None and got.commits is None
        assert words in (got.refused or ""), over
    _review(repo, commits=[sha])
    (repo / "REVIEW.json").write_bytes(b"\xef\xbb\xbf" + (repo / "REVIEW.json").read_bytes())  # a byte-order mark
    assert pp.read_review(str(repo), WHY, 5).verdict == "on_purpose"
    (repo / "REVIEW.json").write_text("verdict: stop")
    assert "not JSON" in (pp.read_review(str(repo), WHY, 5).refused or "")


@pytest.mark.parametrize("field", ["step", "verdict", "commits"])
def test_a_refusal_can_always_be_stored(repo: Path, field: str) -> None:
    """A NUL or half a surrogate pair fails the insert, and Prime re-sent such a step until its deadline."""
    sha = _commit(repo, a__py="1")
    for bad in ("5" + chr(0), chr(0xD800)):
        got = _review(repo, **{"commits": [sha], field: [bad] if field == "commits" else bad})
        row = pr._new_step_row("proj_a", "corr", 0, None, None, review=got)
        assert row.review_refused and chr(0) not in row.review_refused
        row.review_refused.encode("utf-8")
    raw = pr._new_step_row("proj_a", "corr", 0, None, None,
                           review=pr.StepReview(refused="a" + chr(0) + "b" + chr(0xD800)))
    assert raw.review_refused == "ab?"


def test_a_pipe_or_a_bad_path_in_git_metadata_never_hangs_or_raises(repo: Path) -> None:
    first = _commit(repo, a__py="1")
    second = _commit(repo, a__py="2")
    common = repo / ".git" / "commondir"
    common.write_bytes(b"x\x00y")
    assert pp.changed_names(str(repo), first, second) == {"a.py": True}
    common.unlink()
    os.mkfifo(common)
    code = "import sys; from orion.dig import project_plan as pp; print(pp.changed_names(*sys.argv[1:]))"
    # In a child process with a timeout: a blocking open would hang this whole run.
    done = subprocess.run([sys.executable, "-c", code, str(repo), first, second], capture_output=True, text=True,
                          timeout=60, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])})
    assert done.stdout.strip() == "{'a.py': True}", done.stderr


def test_review_block_names_the_step_the_verdicts_and_how_to_stop() -> None:
    block = pp.review_block(10, "proj_cd9565849021")
    assert '"step": 10' in block and "python -P -m orion.dig project close proj_cd9565849021" in block
    assert all(v in block for v in pp.VERDICTS)
