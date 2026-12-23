"""Pure text of a ``body_change`` fence. No body atlas, no database.

Hub peels this before it decides ``NO QUESTIONS``, counts question lines, or posts a PR comment.
The brief module imports the same functions so the two sides cannot drift.
A fence is one closed markdown block whose info string is exactly ``body_change``.
"""
from __future__ import annotations

import re

FENCE_KEYS = ("impact", "organs", "unverifiable", "empty_shell_risk", "live_checks")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class _Fence:
    def __init__(self, start: int, end: int, info: str, inner: str):
        self.start = start
        self.end = end
        self.info = info
        self.inner = inner


def _closed_fences(text: str) -> list[_Fence]:
    """Closed markdown fences. The close line is only the fence marks.

    An opening line that never gets that close is left out (an unclosed fence is missing).
    """
    lines = text.split("\n")
    out: list[_Fence] = []
    start: int | None = None
    mark = ""
    info = ""
    for i, line in enumerate(lines):
        matched = _FENCE_RE.match(line)
        if matched and start is None:
            start, mark, info = i, matched.group(1), matched.group(2).strip()
        elif (matched and start is not None and matched.group(1)[0] == mark[0]
              and len(matched.group(1)) >= len(mark) and not matched.group(2).strip()):
            inner = "\n".join(lines[start + 1:i])
            out.append(_Fence(start, i, info, inner))
            start = None
    return out


def _yes_no(value: str, key: str) -> bool:
    low = value.strip().lower()
    if low == "yes":
        return True
    if low == "no":
        return False
    raise ValueError(f"{key} must be yes or no")


def _none_or_text(value: str) -> str | None:
    if value.strip().upper() == "NONE":
        return None
    if not value.strip():
        raise ValueError("impact is empty")
    return value.strip()


def _none_or_list(value: str, *, sep: str, key: str) -> list[str]:
    if value.strip().upper() == "NONE":
        return []
    parts = [part.strip() for part in value.split(sep) if part.strip()]
    if not parts:
        raise ValueError(f"{key} is empty")
    return parts


def parse_fence_body(inner: str) -> dict:
    """The five ``key: value`` lines. ``NONE`` becomes None or an empty list. yes/no become bools.

    Raises ``ValueError`` when the block is not that shape. Callers that want a typed brief error
    wrap this.
    """
    found: dict[str, str] = {}
    for raw in inner.splitlines():
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError("a fence line must be key: value")
        key, _, value = line.partition(":")
        key = key.strip()
        if key not in FENCE_KEYS:
            raise ValueError(f"unknown fence key {key}")
        if key in found:
            raise ValueError(f"duplicate fence key {key}")
        found[key] = value.strip()
    missing = [key for key in FENCE_KEYS if key not in found]
    if missing:
        raise ValueError("fence is missing " + ", ".join(missing))
    return {
        "impact": _none_or_text(found["impact"]),
        "organs": _none_or_list(found["organs"], sep=",", key="organs"),
        "unverifiable": _yes_no(found["unverifiable"], "unverifiable"),
        "empty_shell_risk": _yes_no(found["empty_shell_risk"], "empty_shell_risk"),
        "live_checks": _none_or_list(found["live_checks"], sep=";", key="live_checks"),
    }


def peel_body_change_fence_result(text: str) -> tuple[str, dict | None, str | None]:
    """``(remainder, parsed, error)``.

    ``error`` is set only when one closed ``body_change`` fence was cut and its inside did not
    parse. Zero fences, or more than one, leave the text unchanged and set no error (an unclosed
    fence counts as none). A closed fence that does not parse is still cut, so it cannot leak
    into the no-questions check or the PR comment, and ``error`` says why.
    """
    raw = str(text or "")
    norm = raw.replace("\r\n", "\n").replace("\r", "\n")
    chosen = [fence for fence in _closed_fences(norm) if fence.info == "body_change"]
    if len(chosen) != 1:
        return raw, None, None
    fence = chosen[0]
    error: str | None = None
    try:
        parsed: dict | None = parse_fence_body(fence.inner)
    except ValueError as exc:
        parsed = None
        error = str(exc)
    lines = norm.split("\n")
    remainder = "\n".join(lines[:fence.start] + lines[fence.end + 1:])
    return remainder, parsed, error


def peel_body_change_fence(text: str) -> tuple[str, dict | None]:
    """Cut the one closed fence whose info string is exactly ``body_change``.

    Returns ``(remainder, parsed)``. See ``peel_body_change_fence_result`` for the parse error.
    """
    remainder, parsed, _error = peel_body_change_fence_result(text)
    return remainder, parsed


def body_change_answer_format_line(no_questions: str = "NO QUESTIONS") -> str:
    """One answer-format bullet. The top of the prompt and the thread note both use it.

    The top-level format block is what Orion follows literally, including on ``NO QUESTIONS``.
    A tag splits on whitespace. Two paths are written ``a.py b.py``. The word ``and`` is
    checked as a filename and the impact is dropped, so the example must not contain it.
    """
    # Kept short on purpose. This line is in every round-up prompt. The packing test
    # uses a 10500-character budget so two spec threads still fit and the third stays
    # held. A longer lesson drops the second thread.
    return (
        f"- One `body_change` fence on a diff, even `{no_questions}`. "
        "`[pr_diff a.py b.py] changed.` "
        "Paths are space-split. Never the word and.\n"
    )


def _clip(text: str, limit: int = 240) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def strip_public_body_change_fences(text: str) -> str:
    """Remove every closed or unclosed fence whose info string is exactly ``body_change``.

    This is for the public PR comment only. It does not parse the fence and it does not
    change ``peel_body_change_fence``: zero fences or more than one still mean no brief.
    An unclosed fence drops through the end of the text, the same way markdown would.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    skipping = False
    mark = ""
    for line in raw.split("\n"):
        matched = _FENCE_RE.match(line)
        if not skipping:
            if matched and matched.group(2).strip() == "body_change":
                skipping = True
                mark = matched.group(1)
                continue
            out.append(line)
            continue
        if (matched and matched.group(1)[0] == mark[0] and len(matched.group(1)) >= len(mark)
                and not matched.group(2).strip()):
            skipping = False
    return "\n".join(out).strip()


def body_change_fence_note(
    organ_ids: list[str] | None,
    *,
    no_questions: str = "NO QUESTIONS",
    atlas_unavailable: bool = False,
    prior_reason: str | None = None,
    map_error: str | None = None,
) -> str:
    """Hub's lines for a thread that carries a code diff.

    ``organ_ids`` None: the preview failed. The note names no organ id and tells Orion to write
    ``organs: NONE``. A list, even an empty one, is a preview that worked. ``atlas_unavailable``
    means the atlas read failed: ``(none)`` is not "this pull request touches nothing."
    ``prior_reason`` is the last brief or fence failure on this thread, so the next round can
    say why the previous fence was not kept. ``map_error`` is Hub's plain reason for a failed preview.
    """
    lines = [
        "[Hub] This thread has a pull request code diff. After your questions "
        f"(or the single line `{no_questions}`), end this thread's section with one markdown fence. "
        "The opening line's info string is exactly body_change and nothing else. The closing line is "
        "only the fence marks. Inside, only these five lines:",
        "impact: one to three sentences, or NONE. Each sentence starts with a label: "
        "[pr_diff path ...] (files this PR changed), [review_answer] or [reflection]. "
        "At least one is [pr_diff] or [review_answer].",
        "organs: comma-separated organ ids from the list below, or NONE",
        "unverifiable: yes or no",
        "empty_shell_risk: yes or no",
        "live_checks: semicolon-separated checks, or NONE",
        body_change_answer_format_line(no_questions).strip(),
    ]
    if organ_ids is None:
        lines.append(
            "Hub could not read a body map for this pull request"
            + (f" ({map_error})" if map_error else "")
            + ". This round goes without it; Hub asks again in this thread's next round. "
            "Write `organs: NONE`. Do not invent organ ids."
        )
    elif atlas_unavailable:
        lines.append(
            "The body map could not be built (atlas unavailable). "
            "Organ ids: (none) means the map failed. It does not mean this pull request touches nothing of mine. "
            "The failure is not kept: the next request builds a new map. "
            "Write `organs: NONE`. Do not invent organ ids."
        )
    elif not organ_ids:
        lines.append(
            "Body map organ ids: (none). The map was built and this pull request touches no organ on it. "
            "Write `organs: NONE`."
        )
    else:
        lines.append("Body map organ ids (use only these, or NONE): " + ", ".join(organ_ids))
    if prior_reason and str(prior_reason).strip():
        lines.append(
            "The last body_change brief on this thread was not kept as you wrote it: "
            + _clip(prior_reason)
            + ". Write the fence again."
        )
    return "\n".join(lines)
