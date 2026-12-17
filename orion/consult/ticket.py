"""The GitHub issue a consult brief turns into when Juniper answers it. Pure: no I/O.

Juniper, 2026-12-17: a yes "just files to the git board", and a fourth button, "Needs discussion",
"also gets flagged as a ticket". Nothing here starts a build.

One consult has at most one issue. "Needs discussion" opens it with ``needs-juniper``; a later yes
or no updates that same issue (``answer_patch``), it never opens a second one.

The repo is public, so the issue carries the proposal only: not the proofs (they can hold live
readings), not either side's position, not her reason for a no. ``scrub`` then withholds words on
the hashed personal-terms list and sentences the mesh-edge guard knows.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional

from orion.memory.mesh_edge import REDACTION_MARKER
from orion.privacy.personal_terms import LINE_WITHHELD, REPLACEMENT, redact_terms

YES_LABELS = ("follow-up",)
DISCUSSION_LABELS = ("design", "needs-juniper")
DISCUSSION_TITLE = "Needs discussion: "
YES_TITLE = "Juniper said yes: "
TITLE_MAX = 120
# What the public copy shows in place of withheld words. It does not say why they are missing: a
# stranger must not learn that private memory or a private name stood there (Orion, PR #5354).
LEFT_OUT = "[not copied here]"
_MENTION = re.compile(r"@(?=[A-Za-z0-9])")
# An "@" followed by a zero-width space notifies nobody on GitHub.
_QUIET_AT = "@" + chr(0x200B)


class TicketRefused(RuntimeError):
    """The text could not be made safe for a public issue. The message is for Juniper."""


def marker(consult_id: str) -> str:
    """The line that names the consult in its issue: how a retry finds one that was already made."""
    return f"<!-- orion-consult:{consult_id} -->"


def answer_marker(consult_id: str) -> str:
    return f"<!-- orion-consult-answer:{consult_id} -->"


def _brief(row: Mapping[str, Any]) -> Mapping[str, Any]:
    brief = row.get("brief_json")
    return brief if isinstance(brief, Mapping) else {}


def yes_has_work(row: Mapping[str, Any]) -> bool:
    """False only when the brief itself says a yes leaves nothing to do. A brief from before
    ``work_if_yes`` existed counts as work: a spare ticket is cheaper than a lost yes."""
    work = _brief(row).get("work_if_yes")
    return not (isinstance(work, Mapping) and work.get("needed") is False)


def wants_issue(row: Mapping[str, Any]) -> bool:
    """Whether an issue should be OPENED for this answer (an existing one is updated either way)."""
    decision = row.get("decision")
    if decision:
        return decision == "yes" and yes_has_work(row)
    return bool(row.get("discussion_at"))


def _day(value: Any) -> str:
    return f"{value:%Y-%m-%d}" if hasattr(value, "strftime") else str(value or "")[:10]


def _short(text: Any, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    first = re.split(r"(?<=[.!?])\s", flat, maxsplit=1)[0]
    return first if len(first) <= limit else first[: limit - 1].rstrip() + "…"


def _work_text(row: Mapping[str, Any]) -> str:
    work = _brief(row).get("work_if_yes")
    if isinstance(work, Mapping) and str(work.get("what") or "").strip():
        return str(work["what"]).strip()
    return ""


def _cost(line: Any) -> str:
    line = line if isinstance(line, Mapping) else {}
    value = str(line.get("value") or "").strip()
    if value and value.lower() != "unknown":
        return f"{value} (source: {str(line.get('source') or '').strip()})"
    return f"unknown: {str(line.get('unknown_reason') or 'the brief gives no reason').strip()}"


def _proposal(row: Mapping[str, Any]) -> list[str]:
    brief = _brief(row)
    impact = brief.get("impact") if isinstance(brief.get("impact"), Mapping) else {}
    cost = brief.get("cost") if isinstance(brief.get("cost"), Mapping) else {}
    work = _work_text(row) or ("The brief is from before briefs had to say this. Read the question and the "
                               "recommendation, and check with Juniper if the work is not plain from them.")
    return [
        f"**The question.** {brief.get('question_for_juniper') or row.get('question') or ''}", "",
        f"**What a yes asks for.** {work}", "",
        f"**Recommendation.** {brief.get('recommendation') or ''}", "",
        f"**Why it matters.** {brief.get('why_it_matters') or ''}", "",
        f"**What changes.** {impact.get('what_changes') or ''}", "",
        f"**How to check it.** {impact.get('how_we_see_it') or ''} Number to watch: "
        f"{impact.get('number_to_watch') or ''}", "",
        f"**Cost of the work.** {_cost(cost.get('doing_the_work'))}", "",
    ]


def _source(row: Mapping[str, Any]) -> list[str]:
    cid = row["consult_id"]
    return [f"**The whole conversation.** `python -P -m orion.dig consult {cid}`. It is not copied here "
            "because this board is public.", "",
            "Hub filed this from Juniper's answer. Filing it started no work."]


def _ended(row: Mapping[str, Any]) -> str:
    ended = "disagreed and asked Juniper" if row.get("ending") == "disagree" else "brought Juniper a proposal"
    return f"Orion and Claude {ended} (consult {row['consult_id']})."


def _discussion_head(row: Mapping[str, Any]) -> str:
    return (f"Juniper wants to discuss this before she answers ({_day(row.get('discussion_at'))}). "
            f"{_ended(row)} Do not build it yet.")


def _answered_head(row: Mapping[str, Any]) -> str:
    return (f"Juniper asked to discuss this first ({_day(row.get('discussion_at'))}) and has answered since. "
            f"Her answer is at the end. {_ended(row)}")


def _title(kind: str, text: Any, consult_id: str, clean: Callable[[str], str]) -> str:
    """The title, cut to length only after the whole text is cleaned. A cut inside a private sentence
    or a listed name leaves a piece that neither check knows, so cutting first would publish it."""
    whole = clean(" ".join(str(text or "").split()))
    title = kind + _short(whole, TITLE_MAX)
    if LEFT_OUT in whole or LEFT_OUT in clean(title):
        return f"{kind}consult {consult_id}"
    return title


def issue_for(row: Mapping[str, Any], *, clean: Callable[[str], str]) -> tuple[str, str, list[str]]:
    """(title, body, labels) of a new issue, ready to post. ``clean`` (``scrub``) runs on every word the
    brief or Juniper wrote, uncut. Hub's own lines skip it: they hold only dates and the consult id,
    and the marker and the opening line must stay exactly as written, or ``find`` and
    ``answer_patch`` would miss them."""
    cid = row["consult_id"]
    if row.get("decision") == "yes":
        head = f"Juniper said yes on {_day(row.get('decided_at'))}. {_ended(row)}"
        title = _title(YES_TITLE, _work_text(row) or _brief(row).get("recommendation"), cid, clean)
        # The answer is already in this issue: a retry that finds it has nothing to add.
        first, text, labels = [answer_marker(cid), head], _proposal(row), list(YES_LABELS)
    else:
        head = _discussion_head(row)
        title = _title(DISCUSSION_TITLE, _brief(row).get("question_for_juniper") or row.get("question"), cid, clean)
        note = str(row.get("discussion_note") or "").strip()
        text = [*([f"**What she wants to discuss.** {note}", ""] if note else []), *_proposal(row)]
        first, labels = [head], list(DISCUSSION_LABELS)
    return title, "\n".join([marker(cid), *first, "", clean("\n".join(text)), *_source(row)]), labels


def answer_patch(row: Mapping[str, Any], issue: Mapping[str, Any]) -> Optional[dict]:
    """The change that puts her later yes or no on the consult's existing issue, or None when it is
    already there. GitHub fields only. Adds to the body, and replaces Hub's own opening line, which
    says not to build it yet; never rewrites what people wrote. Every new word is Hub's own."""
    cid, decision = row["consult_id"], row.get("decision")
    if not decision or answer_marker(cid) in str(issue.get("body") or ""):
        return None
    day = _day(row.get("decided_at"))
    labels = [str(x.get("name") if isinstance(x, Mapping) else x) for x in issue.get("labels") or []]
    labels = [x for x in labels if x not in DISCUSSION_LABELS]
    out: dict[str, Any] = {}
    if decision == "yes" and yes_has_work(row):
        text = f"Juniper said yes on {day}. This is ready to be worked on."
        labels += [x for x in YES_LABELS if x not in labels]
        out["state"] = "open"
        title = str(issue.get("title") or "")
        if title.startswith(DISCUSSION_TITLE):
            out["title"] = YES_TITLE + title[len(DISCUSSION_TITLE):]
    elif decision == "yes":
        text = f"Juniper said yes on {day}. The brief says that leaves nothing to build."
        out.update(state="closed", state_reason="completed")
    else:
        text = f"Juniper said no on {day}."
        if decision == "no_because":
            text += f" Her reason is on the consult: `python -P -m orion.dig consult {cid}`."
        out.update(state="closed", state_reason="not_planned")
    out["labels"] = labels
    body = str(issue.get("body") or "").rstrip().replace(_discussion_head(row), _answered_head(row), 1)
    out["body"] = f"{body}\n\n{answer_marker(cid)}\n## Juniper's answer\n\n{text}"
    return out


def scrub(text: str, *, hashes: set[str], guard: Any) -> str:
    """``text`` as it may appear on the public board. Raises ``TicketRefused`` when private memory is
    still in it after redaction. The guard reads the text as written, so it goes first: with a name
    already replaced, a private sentence holding that name no longer matches the stored one."""
    out, _ = guard.redact(text)
    out = _MENTION.sub(_QUIET_AT, redact_terms(out, hashes))
    for mark in (REDACTION_MARKER, LINE_WITHHELD, REPLACEMENT):
        out = out.replace(mark, LEFT_OUT)
    if guard.find(out):
        raise TicketRefused("the text quotes private memory that could not be taken out cleanly")
    return out
