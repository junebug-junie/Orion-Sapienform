"""A project's plan and its every-5th-step review: what Hub reads from the folder, and what the step turn is told.

Orion writes every file here, so nothing in the folder is trusted: no link is followed, every read has a size cap,
and git is never run (repo config could point it anywhere). Anything unreadable is said as unreadable, never as empty.

* ``read_plan`` / ``plan_block``: PLAN.md at order time, shown to the step turn.
* ``changed_names``: the top-level names that differ between the commits before and after a step.
* ``review_due`` / ``review_block`` / ``read_review``: REVIEW.json, checked against the project's own why and the
  commits in the folder. The check proves the comparison used the real text. It does not prove the verdict is right.
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Optional

from orion.dig.project import (
    PLAN_FILE,
    REVIEW_FILE,
    StepReview,
    _git_dir_of,
    _objects_dir,
    read_commit_info,
    read_loose_object,
)

PLAN_MAX_BYTES = 8000
REVIEW_MAX_BYTES = 8000
REVIEW_EVERY = 5
_BYTE_ORDER_MARK = chr(0xFEFF)
VERDICTS = ("on_purpose", "drifted", "stop")
QUOTE_MIN_CHARS = 12
REVIEW_COMMITS_MAX = 20
_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_SHORT_SHA_RE = re.compile(r"[0-9a-f]{7,64}")


def _read_plain_file(folder: str, name: str, cap: int) -> tuple[str, str]:
    """(status, text). Status: ok, missing, empty, unread, too_long (text is then the first ``cap`` bytes)."""
    root = Path(folder)
    try:
        # O_NOFOLLOW refuses a link; O_NONBLOCK keeps a named pipe from hanging Hub.
        fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return ("missing" if root.is_dir() else "unread"), ""
    except (OSError, ValueError):
        return "unread", ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return "unread", ""
        with os.fdopen(os.dup(fd), "rb") as fh:
            data = fh.read(cap + 1)
    except OSError:
        return "unread", ""
    finally:
        os.close(fd)
    # errors="ignore" only bites on a character cut in half by the cap; a NUL cannot be stored in Postgres JSON.
    text = data[:cap].decode("utf-8", errors="ignore" if len(data) > cap else "replace")
    text = text.replace("\x00", "").lstrip(_BYTE_ORDER_MARK).strip()
    if len(data) > cap:
        return "too_long", text
    return ("ok", text) if text else ("empty", "")


# --- the plan -----------------------------------------------------------------------------------


def read_plan(folder: str) -> tuple[str, str]:
    """PLAN.md as (status, text); see ``_read_plain_file``."""
    return _read_plain_file(folder, PLAN_FILE, PLAN_MAX_BYTES)


def plan_block(status: str, text: str, *, behind: bool = False, room: int = PLAN_MAX_BYTES) -> str:
    """What the step turn is told about the plan. ``room``: the most characters the whole block may take."""
    keep = (f"{PLAN_FILE} holds four things: why this project exists (copied word for word from above), "
            "what is done, the next step, and open questions.")
    if status in ("missing", "empty"):
        state = "has no PLAN.md yet" if status == "missing" else "has a PLAN.md, but it is empty"
        return (f"\n\nThis project {state}. In this step, write it, and also do one piece of the work. "
                f"Commit both. {keep}")
    tail = (f"\n\nUpdate {PLAN_FILE} in the commit for this step. {keep} "
            f"A commit that changes only {PLAN_FILE} does not count as a step.")
    if behind:
        tail = ("\n\nThe plan is behind: the last step changed other files and did not update it. "
                "Bring it up to date with the commits first." + tail)
    if status not in ("ok", "too_long"):
        return (f"\n\n{PLAN_FILE} is in the folder but could not be read here (it is not a plain file, or the read "
                f"failed). Look at it yourself before the work." + tail)
    # The turn's own concern ref is read from its prompt; an old one copied into the plan must not look like it.
    text = text.replace("prime_concern:", "prime_concern ")
    cut_note = f"\n\n{PLAN_FILE} is too long to show whole, so only its start is above. Shorten it in this step."
    head, foot = f"\n\nThe plan ({PLAN_FILE}):\n---\n", "\n---"
    space = max(0, room - len(head) - len(foot) - len(cut_note) - len(tail))
    cut = status == "too_long" or len(text) > space
    return f"{head}{text[:space]}{foot}{cut_note if cut else ''}{tail}"


# --- which files a step changed -----------------------------------------------------------------


def _root_tree(git_dir: Path, commit: str) -> Optional[dict[str, tuple[bytes, bytes]]]:
    """The commit's top-level entries, name -> (mode, object id), or None when unread."""
    raw = read_loose_object(git_dir, commit)
    if raw is None or not raw.startswith(b"commit "):
        return None
    first = raw.partition(b"\x00")[2].partition(b"\n")[0].decode("ascii", errors="replace")
    tree_sha = first[len("tree "):] if first.startswith("tree ") else ""
    if not _SHA_RE.fullmatch(tree_sha):
        return None
    raw = read_loose_object(git_dir, tree_sha)
    if raw is None or not raw.startswith(b"tree "):
        return None
    body, width, at = raw.partition(b"\x00")[2], len(tree_sha) // 2, 0
    entries: dict[str, tuple[bytes, bytes]] = {}
    while at < len(body):
        nul = body.find(b"\x00", at)
        mode, space, name = body[at:nul].partition(b" ") if nul > 0 else (b"", b"", b"")
        oid = body[nul + 1:nul + 1 + width]
        if not space or not name or len(oid) != width:
            return None
        entries[name.decode("utf-8", errors="replace")] = (mode, oid)
        at = nul + 1 + width
    return entries


def changed_names(folder: str, before: Optional[str], after: Optional[str]) -> Optional[dict[str, bool]]:
    """Top-level names that differ between two commits -> whether the name is a plain file afterwards.

    A change inside a folder shows as that folder's name, which is all the close rule needs. An empty
    ``before`` is a project with no commit yet: everything is new. None when any object is unread (packed,
    missing, too big), and the caller then keeps the plain HEAD verdict.
    """
    before_s, after_s = (before or "").strip().lower(), (after or "").strip().lower()
    if not _SHA_RE.fullmatch(after_s) or (before_s and not _SHA_RE.fullmatch(before_s)):
        return None
    git_dir = _git_dir_of(Path(folder))
    if git_dir is None:
        return None
    new = _root_tree(git_dir, after_s)
    old = _root_tree(git_dir, before_s) if before_s else {}
    if new is None or old is None:
        return None
    return {name: name in new and new[name][0].startswith(b"100")
            for name in {*old, *new} if old.get(name) != new.get(name)}


# --- the review ---------------------------------------------------------------------------------


def review_due(closed_steps: int) -> Optional[int]:
    """The number of the step about to run when it is a review, else None."""
    step = int(closed_steps) + 1
    return step if step % REVIEW_EVERY == 0 else None


def review_block(step: int, project_id: str) -> str:
    example = json.dumps({"step": step, "verdict": "on_purpose", "quote": "...", "commits": ["..."]})
    return (
        f"\n\nThis is step {step}. Every {REVIEW_EVERY}th step starts with a review: compare the work so far with "
        "why this project exists, in its original words above. Look at the real commits (git log). "
        f"Then write {REVIEW_FILE} in the project folder, replacing any older one, and commit it:\n"
        f"{example}\n"
        f"verdict is one of {', '.join(VERDICTS)}. quote is copied exactly from why this project exists, at least "
        f"{QUOTE_MIN_CHARS} characters. commits are the hashes of the commits you looked at, 1 to {REVIEW_COMMITS_MAX}.\n"
        f"A commit that changes only {REVIEW_FILE} or {PLAN_FILE} does not count as a step.\n"
        "Stopping is always allowed, and it is not a failure. The verdict alone closes nothing: to stop, also run "
        f"`python -P -m orion.dig project close {project_id} --as done|dropped --note '<how it ended>'` in this turn. "
        "If the project goes on, do the step's work after the review."
    )


def stop_block(project_id: str) -> str:
    """Said in every step while the newest recorded review is ``stop`` and the project is still open."""
    return ("\n\nYour last recorded review of this project said stop, and the project is still open. The verdict is "
            "yours, and changing your mind is fine. In this step, do one of two things: close it "
            f"(`python -P -m orion.dig project close {project_id} --as done|dropped --note '<how it ended>'`), "
            f"or write in {PLAN_FILE} why it goes on.")


def _full_commit(folder: str, git_dir: Path, sha: str) -> Optional[str]:
    """The full id of a commit that can be read in this folder, from a full or a short hash."""
    if not _SHORT_SHA_RE.fullmatch(sha):
        return None
    if not _SHA_RE.fullmatch(sha):
        try:
            found = [n for n in os.listdir(_objects_dir(git_dir) / sha[:2]) if n.startswith(sha[2:])]
        except OSError:
            return None
        if len(found) != 1:
            return None
        sha = sha[:2] + found[0]
    return sha if read_commit_info(folder, sha) is not None else None


def read_review(folder: str, why: str, step: int) -> StepReview:
    """The checked review for step ``step``, or a StepReview that holds only why it was refused."""
    status, text = _read_plain_file(folder, REVIEW_FILE, REVIEW_MAX_BYTES)
    if status != "ok":
        return StepReview(refused=f"{REVIEW_FILE} {status.replace('_', ' ')}")
    try:
        data: Any = json.loads(text)
    except (ValueError, RecursionError):
        return StepReview(refused=f"{REVIEW_FILE} is not JSON")
    if not isinstance(data, dict):
        return StepReview(refused=f"{REVIEW_FILE} is not a JSON object")
    if str(data.get("step")) != str(step):
        return StepReview(refused=f"{REVIEW_FILE} is for step {str(data.get('step'))[:20]!r}, not step {step}")
    verdict = data.get("verdict")
    if verdict not in VERDICTS:
        return StepReview(refused=f"verdict {str(verdict)[:40]!r} is not one of {', '.join(VERDICTS)}")
    quote, why_text = " ".join(str(data.get("quote") or "").split()), " ".join((why or "").split())
    if not why_text:
        return StepReview(refused="the project has no why to compare with")
    if len(quote) < min(QUOTE_MIN_CHARS, len(why_text)):
        return StepReview(refused="the quote is missing or too short")
    if quote not in why_text:
        return StepReview(refused="the quote is not in the project's why")
    named = data.get("commits")
    if not isinstance(named, list) or not 1 <= len(named) <= REVIEW_COMMITS_MAX:
        return StepReview(refused=f"commits must be a list of 1 to {REVIEW_COMMITS_MAX} hashes")
    git_dir = _git_dir_of(Path(folder))
    if git_dir is None:
        return StepReview(refused="the folder's commits could not be read")
    commits: list[str] = []
    for raw in named:
        full = _full_commit(folder, git_dir, str(raw).strip().lower())
        if full is None:
            return StepReview(refused=f"commit {str(raw)[:64]!r} could not be read in the folder (missing, or packed by git)")
        commits.append(full)
    return StepReview(verdict=verdict, quote=quote, commits=tuple(dict.fromkeys(commits)))


__all__ = [
    "PLAN_MAX_BYTES", "REVIEW_EVERY", "VERDICTS", "changed_names", "plan_block", "read_plan", "read_review",
    "review_block", "review_due", "stop_block",
]
