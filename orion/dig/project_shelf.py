"""The idea shelf and the choosing record (issue #5273).

Pure checks. ``orion.dig.project`` loads the rows and publishes the event. Code checks that a card
is filled in, that a title or a want is not already on the shelf, and that a choice names ids that
were shown. It does not judge the words.

A turn changes something only when it starts an idea, fills a card, or ends a project. The choice
row stores that. Choosing nothing, a bad answer, and a missing row do not.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

from orion.schemas.orion_project_shelf import OrionProjectChoiceV1, OrionProjectIdeaV1
from orion.schemas.orion_want import WANT_ID_RE

IDEA_ID_RE = re.compile(r"idea_[0-9a-f]{12}")
PROJECT_ID_RE = re.compile(r"proj_[0-9a-f]{12}")
CARD_FIELDS = ("first_step", "done_when", "stop_when", "needs_hecate")
FULL_LIMIT = 20
TITLE_MAX = 200
WHY_MAX = 2000
END_AS = {"done": "closed", "dropped": "closed", "paused": "paused"}

IDEAS_READ_SQL = (
    "SELECT row_to_json(t) FROM ("
    "SELECT idea_id, title, why, from_want_id, created_at, created_corr, "
    "first_step, done_when, stop_when, needs_hecate, started_project_id, card_corr, started_corr "
    "FROM orion_project_idea ORDER BY created_at ASC) t"
)
PROJECTS_READ_SQL = (
    "SELECT row_to_json(t) FROM ("
    "SELECT project_id, title, why, status, workdir, opened_at, closed_at, "
    "last_step_corr, opened_corr, idea_id, close_note, close_corr "
    "FROM orion_project ORDER BY opened_at ASC) t"
)
CHOICES_READ_SQL = (
    "SELECT row_to_json(t) FROM ("
    "SELECT choice_id, shown_full, shown_title, rank_order, unranked, pick, reason, "
    "correlation_id, started_by, created_at, changed "
    "FROM orion_project_choice ORDER BY created_at ASC) t"
)

# What Hub reads to see whether the turn changed a row, when no choice row was written.
TURN_CHANGED_IDEA_SQL = (
    "SELECT 1 FROM orion_project_idea WHERE started_corr = $1 "
    "OR (card_corr = $1 AND btrim(first_step) <> '' AND btrim(done_when) <> '' "
    "AND btrim(stop_when) <> '' AND btrim(needs_hecate) <> '') LIMIT 1"
)
TURN_CHANGED_PROJECT_SQL = "SELECT 1 FROM orion_project WHERE close_corr = $1 LIMIT 1"
CHOICE_BY_CORR_SQL = "SELECT changed FROM orion_project_choice WHERE correlation_id = $1"


class ShelfError(ValueError):
    pass


def _text(value: Any) -> str:
    return str(value or "").strip()


def card_complete(idea: dict[str, Any]) -> bool:
    return all(_text(idea.get(name)) for name in CARD_FIELDS)


def rows_changed(ideas: list[dict[str, Any]], projects: list[dict[str, Any]], corr: str) -> bool:
    """True when this turn started an idea, filled a card, or ended a project."""
    corr = _text(corr)
    if not corr:
        return False
    for idea in ideas:
        if _text(idea.get("started_corr")) == corr:
            return True
        if _text(idea.get("card_corr")) == corr and card_complete(idea):
            return True
    return any(_text(p.get("close_corr")) == corr for p in projects)


def shelf_lines(ideas: list[dict[str, Any]], *, last_full: set[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    """(full lines, title lines, ids in full, ids by title).

    Ideas that were not shown in full last time come first, then older ones.
    """
    pending = [i for i in ideas if not _text(i.get("started_project_id"))]

    def rank(idea: dict[str, Any]) -> tuple[int, str]:
        iid = _text(idea.get("idea_id"))
        return (0 if iid not in last_full else 1, _text(idea.get("created_at")))

    full, titles, full_ids, title_ids = [], [], [], []
    for idea in sorted(pending, key=rank):
        iid = _text(idea.get("idea_id"))
        title = _text(idea.get("title")) or iid
        if len(full_ids) < FULL_LIMIT:
            card = ", ".join(f"{name}: {_text(idea.get(name)) or '(empty)'}" for name in CARD_FIELDS)
            why = _text(idea.get("why")) or "(no why)"
            want = _text(idea.get("from_want_id"))
            full.append(f"- {iid} {title}. Why: {why}. Card: {card}."
                        + (f" From want {want}." if want else ""))
            full_ids.append(iid)
        else:
            titles.append(f"- {iid} {title}")
            title_ids.append(iid)
    return full, titles, full_ids, title_ids


def _cap(name: str, text: str, cap: int) -> None:
    if len(text) > cap:
        raise ShelfError(f"refused: {name} is {len(text)} characters, the most is {cap}")


def build_idea(ideas: list[dict[str, Any]], *, title: str, why: str, want_id: Optional[str],
               want_exists: bool, corr: str, now: datetime) -> OrionProjectIdeaV1:
    title, why = _text(title), _text(why)
    if not title:
        raise ShelfError("project title is required")
    if not why:
        raise ShelfError("--why is required")
    _cap("title", title, TITLE_MAX)
    _cap("--why", why, WHY_MAX)
    want = _text(want_id) or None
    if want is not None and not WANT_ID_RE.fullmatch(want):
        raise ShelfError(f"--from must be a want id (want_<12 hex>), got {want_id!r}")
    if want is not None and not want_exists:
        raise ShelfError(f"no want {want} in orion_want_event")
    for idea in ideas:
        if _text(idea.get("title")) == title:
            raise ShelfError(f"refused: title already on the shelf as {idea.get('idea_id')}")
        if want is not None and _text(idea.get("from_want_id")) == want:
            raise ShelfError(f"refused: want {want} already on the shelf as {idea.get('idea_id')}")
    return OrionProjectIdeaV1(
        title=title, why=why, from_want_id=want, created_at=now, created_corr=_text(corr))


def apply_scope(idea: dict[str, Any], *, first: str, done: str, stop: str, hecate: str,
                corr: str) -> OrionProjectIdeaV1:
    if _text(idea.get("started_project_id")):
        raise ShelfError(f"idea {idea.get('idea_id')} already started as {idea.get('started_project_id')}")
    fields = {
        "first_step": _text(first), "done_when": _text(done),
        "stop_when": _text(stop), "needs_hecate": _text(hecate),
    }
    for name, text in fields.items():
        if not text:
            raise ShelfError(f"{name} is required")
        _cap(name, text, WHY_MAX)
    created = idea.get("created_at")
    if isinstance(created, str):
        created = datetime.fromisoformat(created.replace("Z", "+00:00"))
    complete = all(fields.values())
    return OrionProjectIdeaV1(
        idea_id=_text(idea.get("idea_id")), title=_text(idea.get("title")), why=_text(idea.get("why")),
        from_want_id=_text(idea.get("from_want_id")) or None, created_at=created,
        created_corr=_text(idea.get("created_corr")), started_project_id=None,
        card_corr=_text(corr) if complete else None, started_corr=_text(idea.get("started_corr")) or None,
        **fields)


def mark_started(idea: dict[str, Any], project_id: str, corr: str) -> OrionProjectIdeaV1:
    scoped = apply_scope(
        idea, first=idea.get("first_step"), done=idea.get("done_when"),
        stop=idea.get("stop_when"), hecate=idea.get("needs_hecate"), corr=idea.get("card_corr") or "")
    # apply_scope would set card_corr to "" when corr is empty and the card is complete. Keep the old one.
    return scoped.model_copy(update={
        "started_project_id": project_id,
        "started_corr": _text(corr),
        "card_corr": _text(idea.get("card_corr")) or None,
    })


def end_fields(how: str, note: str) -> tuple[str, str]:
    """(status, close_note). Dropped is closed, with the note saying so."""
    how = _text(how)
    note = _text(note)
    if how not in END_AS:
        raise ShelfError("end --as must be done, paused, or dropped")
    if not note:
        raise ShelfError("--note is required")
    _cap("--note", note, WHY_MAX)
    return END_AS[how], f"{how}: {note}"


def _ids(raw: str) -> list[str]:
    out = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if part in out:
            raise ShelfError(f"{part} is in the order twice")
        out.append(part)
    return out


def build_choice(ideas: list[dict[str, Any]], projects: list[dict[str, Any]],
                 choices: list[dict[str, Any]], *, pick: str, why: str, started_by: str,
                 order: str, corr: str, now: datetime, active_n: int, max_active: int = 3,
                 ) -> OrionProjectChoiceV1:
    pick, why, started_by, corr = _text(pick), _text(why), _text(started_by), _text(corr)
    if started_by not in ("prime", "backstop"):
        raise ShelfError("--by must be prime or backstop")
    if not why:
        raise ShelfError("--why is required")
    if not corr:
        raise ShelfError("no turn id (ORION_TURN_CORRELATION_ID); nothing was recorded")
    if any(_text(c.get("correlation_id")) == corr for c in choices):
        raise ShelfError(f"this turn already recorded a choice ({corr})")
    ranked = _ids(order)
    last_full: set[str] = set()
    if choices:
        shown = choices[-1].get("shown_full") or []
        if isinstance(shown, str):
            shown = [p.strip() for p in shown.strip("{}").split(",") if p.strip()]
        last_full = {_text(i) for i in shown}
    # An idea this turn already started has left the shelf. It was shown before that start.
    visible = []
    for idea in ideas:
        if _text(idea.get("started_corr")) == corr and _text(idea.get("started_project_id")):
            visible.append({**idea, "started_project_id": ""})
        else:
            visible.append(idea)
    _full, _titles, full_ids, title_ids = shelf_lines(visible, last_full=last_full)
    shown_ids = full_ids + title_ids
    shown = set(shown_ids)
    for iid in ranked:
        if iid not in shown:
            raise ShelfError(f"{iid} was not shown")
    if IDEA_ID_RE.fullmatch(pick):
        idea = next((i for i in ideas if _text(i.get("idea_id")) == pick), None)
        if idea is None:
            raise ShelfError(f"no idea {pick}")
        if not card_complete(idea):
            raise ShelfError(f"{pick} has an empty card")
        if _text(idea.get("started_corr")) != corr or not _text(idea.get("started_project_id")):
            raise ShelfError(f"start {pick} in this turn before recording it, or pick nothing")
        if pick not in ranked:
            raise ShelfError("the pick must be in the order")
        if ranked[0] != pick and not why:
            raise ShelfError("the pick is not first, so --why must say why")
    elif pick == "nothing":
        pass
    elif PROJECT_ID_RE.fullmatch(pick):
        proj = next((p for p in projects if _text(p.get("project_id")) == pick), None)
        if proj is None:
            raise ShelfError(f"no project {pick}")
        if _text(proj.get("close_corr")) != corr:
            raise ShelfError(f"end {pick} in this turn before choosing it")
    else:
        raise ShelfError("pick must be an idea id, a project id, or nothing")
    if IDEA_ID_RE.fullmatch(pick) and active_n > max_active:
        raise ShelfError(f"refuse: {active_n} active project(s) (max {max_active})")
    unranked = [iid for iid in shown_ids if iid not in ranked]
    return OrionProjectChoiceV1(
        shown_full=full_ids, shown_title=title_ids, rank_order=ranked, unranked=unranked,
        pick=pick, reason=why, correlation_id=corr, started_by=started_by, created_at=now,
        changed=rows_changed(ideas, projects, corr))
