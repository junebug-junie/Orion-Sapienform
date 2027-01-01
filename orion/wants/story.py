"""The life of a want, read from its rows (design docs/superpowers/specs/2026-12-24-life-of-a-want-design.md).

Pure: rows in, facts out. No database, no clock of its own and no model text. dig, Hub, durable-runs and Prime all use
this one fold, so they cannot disagree about which wants are held or what happened to one.

Rows are dicts with the column names of their table; a time may be a datetime or ISO text.

* ``fold_wants``: events -> one entry per want, with the event that counts now (its head).
* ``held_wants``: the wants Orion holds, what each is about, and its waiting plan.
* ``fold_story``: what was said, held, touched, offered, tried and came back, in time order, with the needs that reached for the
  want and the projects it became (design 2026-12-25-need-reaches-want).
* ``serves_in_force`` / ``began_as``: the needs Orion says it is for, and what it began as.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

from orion.schemas.orion_someone import person_of_ref
from orion.schemas.orion_want import WAIT_AT_PREFIX, WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH, WANT_NEEDS

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
ENDS_HOLD = frozenset({"rested", "dropped", "met"})
HOLD_ACTIONS = ENDS_HOLD | {"held"}
# Said wherever a held want has no anchor: with nothing to match, silence is not calm.
NOTHING_CAN_TOUCH = ("It names nothing on record, so nothing that happens can touch it. Only a record that cites this want "
                     "itself can. If it stays quiet, that does not mean nothing happened.")


def as_time(value: Any) -> Optional[datetime]:
    """A row's time as an aware datetime. A time without a zone is UTC (chat_history_log stores it so)."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        d = value
    else:
        try:
            d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def as_list(v: Any) -> list[Any]:
    """A JSON list (parsed or as text), or Postgres's text form of a plain array ('{a,b}'), as a list."""
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, str) and v.startswith("["):
        try:
            got = json.loads(v)
        except ValueError:
            return []
        return got if isinstance(got, list) else []
    if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
        return [x.strip('"') for x in v[1:-1].split(",") if x]
    return []


def want_node_ref(first_event_id: str) -> str:
    """The one node a want has in the experience graph: the first event's id."""
    return f"orion_want:{first_event_id}"


def _event_key(e: dict[str, Any]) -> tuple[datetime, str]:
    return (as_time(e.get("at")) or _EPOCH, str(e.get("event_id") or ""))


def _head_key(e: dict[str, Any]) -> tuple[int, datetime, datetime, str]:
    """Same order as _HEADS in orion/dig/wants.py: an ending first (a drop, then met), then the last one Postgres
    stored, then the turn's clock."""
    ending = {"dropped": 2, "met": 1}.get(str(e.get("status") or ""), 0)
    return (ending, as_time(e.get("stored_at")) or _EPOCH, as_time(e.get("at")) or _EPOCH, str(e.get("event_id") or ""))


def _stored_key(e: dict[str, Any]) -> tuple[datetime, datetime, str]:
    """The order things really happened in: Postgres's one clock when the row has it, else the turn's own."""
    at = as_time(e.get("at")) or _EPOCH
    return (as_time(e.get("stored_at")) or at, at, str(e.get("event_id") or e.get("mark_id") or ""))


def fold_wants(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Events (any order, any wants) -> one dict per want, newest-said first: ``current`` (the head: the event
    nothing supersedes, newest when two changes raced), ``origin`` (the spoke event: where it was said), and
    ``history`` (every event, oldest first). Pure; dig `want <id>` and Hub's card both use it."""
    by_want: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        if e.get("want_id"):
            by_want.setdefault(str(e["want_id"]), []).append(e)
    out: list[dict[str, Any]] = []
    for want_id, evs in by_want.items():
        evs = sorted(evs, key=_event_key)
        superseded = {e.get("supersedes_event_id") for e in evs if e.get("supersedes_event_id")}
        superseded |= {str(x) for e in evs for x in as_list(e.get("also_supersedes"))}
        heads = [e for e in evs if e.get("event_id") not in superseded] or evs
        cur = max(heads, key=_head_key)
        origin = next((e for e in evs if e.get("action") == "spoke"), evs[0])
        others = [e for e in sorted(heads, key=_head_key, reverse=True) if e is not cur]
        out.append({"want_id": want_id, "current": cur, "origin": origin, "history": evs, "heads": len(heads),
                    "other_heads": others})
    out.sort(key=lambda w: (_event_key(w["origin"])), reverse=True)
    return out


# --- needs -------------------------------------------------------------------------------------

def _spoke_and_held(events: Iterable[dict[str, Any]]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """One want's spoke event, and its newest held event."""
    evs = sorted(events, key=_stored_key)
    return (next((e for e in evs if e.get("action") == "spoke"), None),
            next((e for e in reversed(evs) if e.get("action") == "held"), None))


def serves_in_force(events: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    """The needs one want is for, in Orion's word: the newest held event's, or the spoke's when that names none."""
    spoke, held = _spoke_and_held(events)
    for e in (held, spoke):
        named = {str(x) for x in as_list((e or {}).get("serves"))}
        if named:
            return tuple(n for n in WANT_NEEDS if n in named)
    return ()


def from_need_of(events: Iterable[dict[str, Any]]) -> Optional[str]:
    """The open need one want answers: the newest held event's, else the spoke's."""
    spoke, held = _spoke_and_held(events)
    return str((held or {}).get("from_need") or (spoke or {}).get("from_need") or "") or None


def began_as(events: Iterable[dict[str, Any]], reaches: Iterable[dict[str, Any]] = ()) -> Optional[str]:
    """What the want began as, when a need is part of its story; else None. A want said before any need reached for it began as a
    want, and this says so: only one said in answer to an open need began as that need."""
    events, reaches = list(events), sorted(reaches, key=lambda r: as_time(r.get("reached_at")) or _EPOCH)
    spoke, _held = _spoke_and_held(events)
    born = str((spoke or {}).get("from_need") or "")

    if born:
        mine = next((r for r in reaches if str(r.get("reach_id")) == born), None)
        if mine is None:
            return f"an open need ({born}; its words could not be read)"
        return f'the need {mine.get("need")} ({stamp(mine.get("reached_at"))}): "{_one_line(mine.get("line"))}"'
    if not reaches:
        return None
    first = reaches[0]
    how = (f"It was held later for the need {first.get('need')}" if str(first.get("reach_id")) in _answers_to(events)
           else f"Later the need {first.get('need')} reached for it")
    return f'a want said {stamp((spoke or {}).get("at"))}. {how} ({stamp(first.get("reached_at"))}): "{_one_line(first.get("line"))}"'


def _answers_to(events: Iterable[dict[str, Any]]) -> set[str]:
    return {str(e["from_need"]) for e in events if e.get("from_need")}


# --- held --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class HeldWant:
    want_id: str
    node_ref: str
    words: str
    about: tuple[str, ...]
    held_at: Optional[datetime]
    plan_event_id: Optional[str] = None
    wait_for: Optional[str] = None
    plan_at: Optional[datetime] = None
    serves: tuple[str, ...] = ()  # the needs Orion says it is for
    from_need: Optional[str] = None  # the open need (a reach id) it was said or held in answer to

    @property
    def touchable(self) -> bool:
        return bool(self.about)


def held_wants(events: Iterable[dict[str, Any]], offers: Iterable[dict[str, Any]] = ()) -> list[HeldWant]:
    """The wants Orion holds now, longest held first.

    Held: of a want's held / rested / dropped / met events, the newest is held (a change, a plan, a try and a
    "still open" keep it held). A want whose head is an ending is
    not held either (a drop that raced a hold wins, as everywhere else). About: the newest held event's. Plan: the
    newest waiting event after that, unless a later offer already answered it. Pass ``offers`` to have that checked;
    without them a plan that already came due still shows."""
    offered: dict[str, datetime] = {}
    for o in offers:
        at = as_time(o.get("offered_at"))
        if at and at > offered.get(str(o.get("want_id")), _EPOCH):
            offered[str(o.get("want_id"))] = at
    out: list[HeldWant] = []
    for w in fold_wants(events):
        evs = sorted(w["history"], key=_stored_key)
        turns = [i for i, e in enumerate(evs) if e.get("action") in HOLD_ACTIONS]
        if not turns or evs[turns[-1]].get("action") != "held" or w["current"].get("status") != "active":
            continue
        held = evs[turns[-1]]
        plan = next((e for e in reversed(evs[turns[-1] + 1:]) if e.get("action") == "waiting"), None)
        if plan is not None and offered.get(w["want_id"], _EPOCH) > _stored_key(plan)[0]:
            plan = None
        out.append(HeldWant(
            want_id=w["want_id"], node_ref=want_node_ref(str(w["origin"].get("event_id") or "")),
            words=str(w["current"].get("words") or ""), about=tuple(str(r) for r in as_list(held.get("about"))),
            held_at=as_time(held.get("at")),
            plan_event_id=str(plan["event_id"]) if plan else None,
            wait_for=str(plan.get("wait_for") or "") or None if plan else None,
            plan_at=as_time(plan.get("at")) if plan else None,
            serves=serves_in_force(evs), from_need=from_need_of(evs)))
    out.sort(key=lambda h: (h.held_at or _EPOCH, h.want_id))
    return out


# --- story -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StoryLine:
    at: Optional[datetime]
    # said | changed | held | waiting | rested | met | dropped | expected | still open | touched | linked | offered |
    # tried | came back | need | need quiet | goal | pursuit
    what: str
    text: str
    ref: str  # the row it was read from


_EVENT_WHAT = {"spoke": "said", "trying": "expected", "still_open": "still open"}
# What ends a try: Orion's own answer to what came of it. A finished run is not one.
ANSWERS = frozenset({"met", "changed", "dropped", "still_open"})


def open_try(events: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The newest trying event of one want that Orion has not answered yet, or None."""
    got = None
    for e in sorted(events, key=_stored_key):
        if e.get("action") == "trying":
            got = e
        elif e.get("action") in ANSWERS:
            got = None
    return got


# Never "never shown": this says that nobody could look (orion/wants/shown.py).
SHOWN_UNREAD = "how often it was shown could not be read"
# Said on the trail and in the story, and worked out from the rows each time: nothing stores it and code never answers for Orion.
PURSUIT_ENDED_UNANSWERED = "the pursuit ended and the want has no answer"


def answered_since(events: Iterable[dict[str, Any]], since: Any) -> bool:
    """Whether Orion answered one want (met, changed, still open, dropped) at or after ``since``, such as when a pursuit for it opened."""
    start = as_time(since) or _EPOCH
    return any(e.get("action") in ANSWERS and _stored_key(e)[0] >= start for e in events)


def wait_words(wait_for: Any) -> str:
    v = str(wait_for or "")
    if v == WAIT_NEXT_TOUCH:
        return "the next touch"
    if v == WAIT_JUNIPER_CHAT:
        return "Juniper's next chat turn"
    if v.startswith(WAIT_AT_PREFIX):
        return stamp(v[len(WAIT_AT_PREFIX):])
    if person_of_ref(v) is not None:
        return f"words from {v}"
    return v or "?"


def stamp(value: Any) -> str:
    d = as_time(value)
    return d.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ") if d else "?"


def _one_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def newest_marks(marks: Iterable[dict[str, Any]]) -> dict[str, bool]:
    """touch_id -> what Orion last said of it: True (about this want) or False (not about it)."""
    return {str(m.get("touch_id")): bool(m.get("about_this")) for m in sorted(marks, key=_stored_key)}


def unmarked_touches(touches: Iterable[dict[str, Any]], marks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The touches Orion has said nothing about yet, newest first."""
    marked = newest_marks(marks)
    return sorted((t for t in touches if str(t.get("touch_id")) not in marked),
                  key=lambda t: as_time(t.get("touched_at")) or _EPOCH, reverse=True)


def _event_text(e: dict[str, Any]) -> str:
    action, because = e.get("action"), f'because "{_one_line(e.get("because"))}"'
    if as_list(e.get("serves")):
        because = f"for {', '.join(map(str, as_list(e['serves'])))}; {because}"
    if action in ("spoke", "changed"):
        return f'"{_one_line(e.get("words"))}" {because}'
    if action == "held":
        about = as_list(e.get("about"))
        return f"about {', '.join(map(str, about))}; {because}" if about else f"about nothing on record; {because}"
    if action == "trying":
        return f'"{_one_line(e.get("expect"))}" {because}'
    if action == "waiting":
        return f"for {wait_words(e.get('wait_for'))}; {because}"
    return because


def fold_story(events: Iterable[dict[str, Any]], touches: Iterable[dict[str, Any]] = (),
               marks: Iterable[dict[str, Any]] = (), offers: Iterable[dict[str, Any]] = (),
               acts: Iterable[dict[str, Any]] = (), reaches: Iterable[dict[str, Any]] = (),
               projects: Iterable[dict[str, Any]] = (), pursuits: Iterable[dict[str, Any]] = (),
               shown: Optional[Mapping[str, str]] = None) -> list[StoryLine]:
    """One want's rows -> its story, oldest first. A touch Orion marked as not about this want stays, and says so.
    An act that finished is "came back", never "met": only Orion's own met event says that. When the result is also
    stored as a touch, the touch says it once (it is the line Orion can mark).

    ``reaches``: rows of orion_need_reach for this want, and the open need it answers. That a need is quiet is told by the time
    it was seen, which can be later than when it became so, and never as caused by the want. ``projects``: those opened from it, which are its goals.
    ``pursuits``: those opened for it; one that ended with no answer to the want since it opened gets a line. ``shown``: how often Prime saw each
    offer, in words, by the id of its row (orion/wants/shown.py). A row missing from it could not be read. None: this reader does not say."""
    marks, touches, events = list(marks), list(touches), list(events)
    answers_to = _answers_to(events)
    marked, stored = newest_marks(marks), {str(t.get("touch_id")) for t in touches}
    came_home = {str(t.get("record_ref")) for t in touches}
    rows: list[tuple[StoryLine, tuple]] = []

    def seen(row_id: Any) -> str:
        return "" if shown is None else f"; {shown.get(str(row_id), SHOWN_UNREAD)}"

    def add(at: Any, order: Any, step: int, what: str, text: str, ref: Any) -> None:
        when = as_time(at)
        rows.append((StoryLine(when, what, text, str(ref or "")),
                     (as_time(order) or when or datetime.max.replace(tzinfo=timezone.utc), step, str(ref or ""))))

    for e in events:
        action = str(e.get("action") or "")
        add(e.get("at"), e.get("stored_at") or e.get("at"), 0, _EVENT_WHAT.get(action, action), _event_text(e),
            e.get("event_id"))
    for t in touches:
        mark = marked.get(str(t.get("touch_id")))
        by = f" by {t['anchor_ref']}" if t.get("anchor_ref") else ""
        said = {True: " (marked: about this want)", False: " (marked: NOT about this want)"}.get(mark, "")
        label = _one_line(t.get("label")) or _one_line(t.get("kind")) or "a record"
        add(t.get("touched_at"), None, 1, "touched", f"{label} [{t.get('record_ref')}]{by}{said}", t.get("touch_id"))
    # A link Orion made by hand, until the loop has made its touch row. The mark is the fact; the row only follows it.
    links = {str(m.get("touch_id")): m for m in marks if m.get("record_ref") and str(m.get("touch_id")) not in stored}
    for touch_id, m in links.items():
        said = "" if marked[touch_id] else " (marked since: NOT about this want)"
        add(m.get("at"), m.get("stored_at") or m.get("at"), 1, "linked", f"by Orion to [{m['record_ref']}]{said}", touch_id)
    for o in offers:
        why = {"touch": "something touched it", "plan": "its plan came due"}.get(str(o.get("reason")), str(o.get("reason")))
        add(o.get("offered_at"), None, 2, "offered", f"to Prime, because {why}{seen(o.get('offer_id'))}", o.get("offer_id"))
    for a in acts:
        ref = f"act:{a.get('act_id')}"
        did = " ".join(str(a[k]) for k in ("actor", "verb", "object_ref") if a.get(k))
        add(a.get("opened_at"), None, 3, "tried", did or "an act", ref)
        if a.get("closed_at") and ref not in came_home:
            note = _one_line(a.get("outcome_note"))
            value = a.get("outcome_value")
            add(a.get("closed_at"), None, 4, "came back",
                note or (f"outcome {value}" if value is not None else "closed with no result"), ref)
    for r in reaches:
        ref, need = r.get("reach_id"), r.get("need")
        how = "was open, and no held want was for it" if str(ref) in answers_to else "reached for this want, which was offered to Prime"
        add(r.get("reached_at"), None, -1, "need", f'{need} {how}{seen(ref)}: "{_one_line(r.get("line"))}"', ref)
        if r.get("quiet_at"):
            add(r.get("quiet_at"), None, 5, "need quiet", f"{need}: the need was seen to be quiet {stamp(r['quiet_at'])}", ref)
    for p in projects:
        add(p.get("opened_at"), None, 3, "goal", f'the project "{_one_line(p.get("title"))}" was opened from it ({p.get("status")})',
            p.get("project_id"))
    for p in pursuits:
        if p.get("ended_at") and not answered_since(events, p.get("opened_at")):
            add(p["ended_at"], None, 4, "pursuit", f"{PURSUIT_ENDED_UNANSWERED} (it was {str(p.get('state')).replace('_', ' ')})", p.get("pursuit_id"))
    return [line for line, _key in sorted(rows, key=lambda r: r[1])]


def line_text(line: StoryLine) -> str:
    return f"{stamp(line.at)} {line.what}: {line.text} ({line.ref})"


def story_text(lines: list[StoryLine], limit: int) -> str:
    """The story in at most ``limit`` characters: its first line, then as many of the newest as fit. What is left
    out is counted in the text."""
    texts = [line_text(x) for x in lines]
    whole = "\n".join(texts)
    if len(whole) <= limit:
        return whole
    for kept in range(len(texts) - 2, -1, -1):
        gap = len(texts) - 1 - kept
        got = "\n".join([texts[0], f"({gap} line(s) left out)", *texts[len(texts) - kept:]])
        if len(got) <= limit:
            return got
    return whole[: max(0, limit - 1)] + "…" if limit > 0 else ""


def last_moved(lines: list[StoryLine], marks: Iterable[dict[str, Any]] = ()) -> Optional[datetime]:
    """When anything outside the want last reached it: a touch, a try, or a result. A touch marked not about it
    does not count. None: nothing ever has."""
    off = {t for t, about in newest_marks(marks).items() if not about}
    times = [x.at for x in lines if x.at and x.what in ("touched", "tried", "came back") and x.ref not in off]
    return max(times) if times else None
