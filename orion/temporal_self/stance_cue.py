"""``project_stance_cue``: where Orion is in its day, one short paragraph for stance_react. Pure.

A fixed template over the current ``TemporalSelfFrameV1`` (orion-durable-runs
``GET /temporal-self/frame``). No model writes it. Every clause after the clock line carries the
``[arc:<id>]`` it came from; a clause whose data is missing is left out, never filled in.

Render nothing (``text == ""``, with ``skip_reason``) when the frame is missing or invalid, is
for another local day, or is older than ``max_age_sec``. A dict that fails
``TemporalSelfFrameV1`` because one arc or one event ref will not parse drops that
item and keeps the rest. One bad item does not blank the cue. A fresh frame with no open arc is a
real rest state and renders as one ("No attention or conversation arc is open right now.").
A frame warning "broadcast log silent" drops the attention clauses (the record of what Orion
attends to has stopped) and keeps the rest.

An open ``company`` arc (seam S1: someone at the room camera) adds "Someone has been here since
21:02 [arc:<id>]", or, when the visit's own row says who is there now, "Someone has been here since
21:02, now Juniper (from the face)": the ground stays beside the name.

A strain arc (strain loop part 1) adds "Strained since Sat 12:07 (GPU jobs backed up, cabinet too
hot) [arc:<id>]" while it is open, or "Was strained 12:07 to 14:30 (...) [arc:<id>]" for today's
latest closed one. The time is when the episode began, even on an earlier day. Once the arc knows
which causes are present now, a cause that cleared is named as earlier: "(now: GPU jobs backed up;
earlier: cabinet too hot)", or "(no cause right now, settling; earlier: ...)" while it holds.

Binding arcs (felt state, body economy Organ 5) add one clause sibling to the strain clause:
"Binding now: cabinet running hot (32.4 °C, line 31 °C) since 14:02 [arc:<id>]" for one constraint, or
"Binding now: cabinet running hot since 14:02 [arc:<id>]; my agent GPU lane full since 13:10 [arc:<id>]
(out of my hands: Claude limit reached [arc:<id>])." At most two
constraints are named, the highest price / ceiling first; out-of-hands (``exogenous_bind``) ones
follow in the trailing part. Energy's exogenous bind is the always-on body, not the room, so it is
named rather than called out of Orion's hands (Juniper, 2026-10-30, ``orion/physiology/
report_text.py``). With none open, the latest one that ended in the last 6 h reads "Was binding
14:02 to 14:30: cabinet running hot [arc:<id>]" (or "Last read binding at 14:30: ..." when it went
unread and the stale timeout closed it). To fit the 400-char cap, numbers are shown only when one
constraint is named, and energy's standing bind only when nothing else binds.

A play arc (Orion plays Zelda, section F) adds today's latest finished Retro session: "Played The
Legend of Zelda solo, 14 of 31 predictions met (14:02 to 14:24) [arc:<id>]" ("together" when a human
drove more than half of the frames). It ranks above the thread and sleep clauses: on the real
2026-10-11 frames, as the last clause it was dropped by the length cap every time
(orion/temporal_self/evals/run_play_cue_eval.py).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from orion.schemas.temporal_self import (
    STANCE_CUE_MAX_CHARS,
    ArcSummaryV1,
    ExpectationRefV1,
    OpenThreadV1,
    TemporalSelfFrameV1,
    TemporalSelfStanceCueV1,
)
from orion.retro.sitting import SITTING_SUBJECT_PREFIX
from orion.vision.room_visit import NOW_PREFIX
from orion.temporal_self.day import DEFAULT_TZ, as_utc, day_id_for, day_phase_for, day_window

DEFAULT_MAX_AGE_SEC = 900.0
MAX_FUTURE_SKEW_SEC = 60.0
MAX_THREAD_REFS = 5
SILENT_BROADCAST_WARNING = "broadcast log silent"

PHASE_WORDS = {
    "pre_dawn": "Pre-dawn",
    "dawn": "Dawn",
    "morning": "Morning",
    "midday": "Midday",
    "afternoon": "Afternoon",
    "dusk": "Dusk",
    "night": "Night",
}


def span_words(seconds: float) -> str:
    """A duration in plain words: "under a minute", "25 min", "2 h", "5 h 13 min"."""
    minutes = int(max(0.0, seconds) // 60)
    if minutes < 1:
        return "under a minute"
    hours, rest = divmod(minutes, 60)
    if hours == 0:
        return f"{rest} min"
    return f"{hours} h" if rest == 0 else f"{hours} h {rest} min"


def _ago(now: datetime, at: datetime | None) -> str | None:
    if at is None:
        return None
    return span_words((now - at).total_seconds())


def _ref(arc: ArcSummaryV1) -> str:
    return f"[arc:{arc.arc_id}]"


def _subject(arc: ArcSummaryV1) -> str:
    return arc.subject_label.strip() or arc.subject_ref


def _skip(now: datetime, reason: str, frame: TemporalSelfFrameV1 | None = None) -> TemporalSelfStanceCueV1:
    return TemporalSelfStanceCueV1(
        rendered_at=now, skip_reason=reason,
        day_id=frame.day_id if frame else None, frame_as_of=frame.as_of if frame else None,
    )


def _active_clause(now: datetime, arc: ArcSummaryV1 | None) -> str:
    if arc is None:
        return "No attention or conversation arc is open right now."
    if arc.kind == "conversation":
        last = _ago(now, arc.last_seen_at)
        if last is not None:
            return f"On now: talking with Juniper, last turn {last} ago {_ref(arc)}."
        return f"On now: a conversation with Juniper, open for {span_words((now - arc.began_at).total_seconds())} {_ref(arc)}."
    returns = ""
    if arc.attention_returns > 0:
        returns = f", back to it {arc.attention_returns} time{'s' if arc.attention_returns != 1 else ''} today"
    return (f"On now: attention on {_subject(arc)} for {span_words((now - arc.began_at).total_seconds())}"
            f"{returns} {_ref(arc)}.")


_PREVIOUS_WORDS = {
    "conversation": "a conversation with Juniper",
    "curiosity": "a curiosity run",
    "sleep": "a sleep cycle",
    "imagery": "an image attempt",
    "roam": "a car roam",
}


def _previous_clause(now: datetime, arc: ArcSummaryV1) -> str:
    what = f"attention on {_subject(arc)}" if arc.kind == "attention" else _PREVIOUS_WORDS.get(arc.kind, f"a {arc.kind} arc")
    if arc.ended_at is not None:
        return f"Before that: {what}, ended {_ago(now, arc.ended_at)} ago {_ref(arc)}."
    if arc.last_seen_at is not None:  # suspended: set aside, may still return
        return f"Before that: {what}, set aside {_ago(now, arc.last_seen_at)} ago {_ref(arc)}."
    return f"Before that: {what} {_ref(arc)}."


def _company_clause(frame: TemporalSelfFrameV1, tz_name: str) -> tuple[str, list[ArcSummaryV1]] | None:
    """Someone at the room camera right now (an open company arc). Says who only when the arc has a
    label: a name from a confirmed identity row, or the visit's own words with their ground, "now:
    Juniper (from the face)", which durable-runs adds while serving the frame. Those are about the last
    minutes and the stretch may be hours, so they are said apart. Otherwise "Someone". A stretch
    carried over midnight began before the day did: said so, not "00:00"."""
    arc = frame.active_by_kind.get("company")
    if arc is None or arc.status != "open":
        opened = [a for a in frame.arcs_today if a.kind == "company" and a.status == "open"]
        arc = min(opened, key=lambda a: (a.began_at, a.arc_id), default=None)
    if arc is None:
        return None
    label = arc.subject_label.strip()
    now_words = label[len(NOW_PREFIX):] if label.startswith(NOW_PREFIX) else ""
    who = (label[:1].upper() + label[1:]) if label and not now_words else "Someone"
    began = as_utc(arc.began_at)
    assert began is not None
    if began <= day_window(frame.day_id, tz_name)[0]:
        since = "before midnight"
    else:
        since = began.astimezone(ZoneInfo(tz_name)).strftime("%H:%M")
    # The laptop travels: someone in front of it is not "here" in any room Orion knows.
    where = "in front of the laptop" if arc.subject_ref == "carbon" else "here"
    now_text = f", now {now_words}" if now_words else ""
    return f"{who} has been {where} since {since}{now_text} {_ref(arc)}.", [arc]


# The regulation step's strain causes (``orion.regulation.arousal.STRAIN_CAUSES``) in plain words.
STRAIN_CAUSE_WORDS = {"cabinet_hot": "cabinet too hot", "gpu_queue_sustained": "GPU jobs backed up"}


def strain_cause_text(label: str) -> str:
    """A strain arc's label ("gpu_queue_sustained+cabinet_hot") as words; an unknown code stays as
    it is, never dropped."""
    return ", ".join(STRAIN_CAUSE_WORDS.get(c, c) for c in label.split("+") if c)


def _strain_clause(frame: TemporalSelfFrameV1, tz_name: str) -> tuple[str, list[ArcSummaryV1]] | None:
    tz = ZoneInfo(tz_name)
    strains = [a for a in frame.arcs_today if a.kind == "strain"]
    active = frame.active_by_kind.get("strain")
    arc = active if active is not None and active.status == "open" else None
    if arc is None:
        opened = [a for a in strains if a.status == "open"]
        arc = max(opened, key=lambda a: (a.began_at, a.arc_id), default=None)
    closed = arc is None
    if closed:
        arc = max((a for a in strains if a.status == "closed"),
                  key=lambda a: (a.ended_at or a.began_at, a.arc_id), default=None)
    if arc is None:
        return None
    began = as_utc(arc.episode_began_at or arc.began_at)
    assert began is not None

    def clock(at) -> str:
        local = as_utc(at).astimezone(tz)
        return local.strftime("%H:%M") if local.date().isoformat() == frame.day_id else local.strftime("%a %H:%M")

    if closed or arc.causes_now is None:
        causes = strain_cause_text(arc.subject_label)
        why = f" ({causes})" if causes else ""
    else:
        # Say what is true now: the label keeps every cause seen in the episode, and one that
        # cleared (the cabinet cooled) must not read as present.
        seen = [c for c in arc.subject_label.split("+") if c]
        # In the order each cause joined the episode (the label's order), then any not in it.
        now = strain_cause_text("+".join([c for c in seen if c in arc.causes_now]
                                         + [c for c in arc.causes_now if c not in seen]))
        earlier = strain_cause_text("+".join(c for c in seen if c not in arc.causes_now))
        parts = ([f"now: {now}"] if now else ["no cause right now, settling"]) + (
            [f"earlier: {earlier}"] if earlier else [])
        why = f" ({now})" if now and not earlier else f" ({'; '.join(parts)})"
    if closed:
        return f"Was strained {clock(began)} to {clock(arc.ended_at or arc.began_at)}{why} {_ref(arc)}.", [arc]
    return f"Strained since {clock(began)}{why} {_ref(arc)}.", [arc]


BINDING_PAST_SEC = 6 * 3600.0
MAX_BINDING_NAMED = 2
_LANE_PREFIX = "lane:"


def _n(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "?"
    return f"{x:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{x:.0f}"


def binding_words(b: Any, *, short: bool = False) -> str:
    """One binding constraint in plain words (``ArcBindingV1``). ``short``: without the numbers.
    Every phrase says only what ``bind_state`` means (orion/physiology/budget.py): energy and the
    Juniper cap bind on a forecast pace, not on spend already over the line. An unknown constraint
    id stays as it is, never dropped."""
    c, state = b.constraint, b.bind_state
    exo = state == "exogenous_bind"
    nums = ""
    if c == "heat":
        words = "cabinet hot without my load" if exo else "cabinet running hot"
        nums = f" ({_n(b.level)} °C, line {_n(b.line)} °C)" if b.level is not None else ""
    elif c == "energy":
        words = ("my always-on body alone on pace to reach this month's electricity allowance" if exo
                 else "on pace to go over this month's electricity allowance")
    elif c.startswith(_LANE_PREFIX):
        # exogenous_bind on a lane: a seat holding a lease with no live slot (budget.py lane_ask).
        words = f"my {c[len(_LANE_PREFIX):]} GPU lane {'has no live slot' if exo else 'full'}"
    elif c == "attention:juniper":
        # Binding means the day-end pace is over the cap; the cap itself may not be reached yet.
        spent = b.level is not None and b.line is not None and b.level >= b.line
        words = "used today's messages to Juniper" if spent else "messages to Juniper over today's pace"
        nums = (f" ({_n(b.level, 0)} of {_n(b.line, 0)} sent)" if b.level is not None and b.line is not None else "")
    elif c == "claude":
        words = "Claude limit reached"
    else:
        words = c
    return words if short else words + nums


def _standing(a: ArcSummaryV1) -> bool:
    """Energy's always-on bind: open most of the month (86% of ticks over 10-27..11-03)."""
    return a.binding is not None and a.binding.constraint == "energy" and a.binding.bind_state == "exogenous_bind"


def _binding_rank(a: ArcSummaryV1) -> tuple:
    b = a.binding
    ratio = (b.price / b.ceiling) if b is not None and b.price is not None and b.ceiling else 0.0
    # Energy's always-on bind sits at its ceiling all month: ranked after the constraints Orion's
    # own load is pushing now, so it never crowds them out.
    return (_standing(a), -ratio, a.arc_id)


def _binding_clause(frame: TemporalSelfFrameV1, now: datetime, tz_name: str,
                    limit: int = MAX_BINDING_NAMED) -> tuple[str, list[ArcSummaryV1]] | None:
    tz = ZoneInfo(tz_name)

    def clock(at) -> str:
        local = as_utc(at).astimezone(tz)
        if local.date().isoformat() == frame.day_id:
            return local.strftime("%H:%M")
        # A weekday is ambiguous past six days (a month-long energy bind): the date instead.
        return local.strftime("%a %H:%M") if (now - as_utc(at)).total_seconds() < 6 * 86400 else local.strftime("%b %d %H:%M")

    opened = {a.arc_id: a for a in frame.active_by_kind.values()
              if a.kind == "binding" and a.status == "open" and a.binding is not None}
    opened.update({a.arc_id: a for a in frame.arcs_today
                   if a.kind == "binding" and a.status == "open" and a.binding is not None})
    if opened:
        arcs = list(opened.values())
        out_of_hands = sorted((a for a in arcs if a.binding.bind_state == "exogenous_bind"
                               and a.binding.constraint != "energy"), key=_binding_rank)
        named_all = sorted((a for a in arcs if a not in out_of_hands), key=_binding_rank)
        # The 400-char cap drops whole clauses: the standing energy bind is named only when nothing
        # else binds, and numbers only when one constraint is named.
        if any(not _standing(a) for a in named_all):
            named = [a for a in named_all if not _standing(a)][:max(1, limit)]
        else:
            named = named_all[:max(1, limit)]
        short = len(named) + len(out_of_hands) > 1
        parts = [f"{binding_words(a.binding, short=short)} since {clock(a.episode_began_at or a.began_at)} {_ref(a)}"
                 for a in named]
        if len(named_all) > len(named):
            parts.append(f"and {len(named_all) - len(named)} more")
        text = "Binding now: " + "; ".join(parts) if parts else "Binding now"
        if out_of_hands:
            text += (" (out of my hands: " + ", ".join(f"{binding_words(a.binding, short=short)} {_ref(a)}"
                                                       for a in out_of_hands) + ")")
        return text + ".", named + out_of_hands
    recent = [a for a in frame.arcs_today if a.kind == "binding" and a.status == "closed" and a.binding is not None
              and a.ended_at is not None and 0.0 <= (now - as_utc(a.ended_at)).total_seconds() <= BINDING_PAST_SEC]
    if not recent:
        return None
    arc = max(recent, key=lambda a: (as_utc(a.ended_at), a.arc_id))
    began = arc.episode_began_at or arc.began_at
    what = binding_words(arc.binding, short=True)
    if arc.binding.released:
        return f"Was binding {clock(began)} to {clock(arc.ended_at)}: {what} {_ref(arc)}.", [arc]
    # Closed by the stale timeout (unread): when it stopped binding is not known.
    return f"Last read binding at {clock(arc.ended_at)}: {what} {_ref(arc)}.", [arc]


def _play_clause(frame: TemporalSelfFrameV1, tz_name: str) -> tuple[str, list[ArcSummaryV1]] | None:
    """Today's latest play of Orion's own ("Played ...") and today's latest sitting of a person ("On
    your Retro service: ..."), each when there is one. They are two facts: a person's sitting never
    pushes Orion's own play out of the cue, and is never worded as Orion's play."""
    plays = [a for a in frame.arcs_today if a.kind == "play" and a.subject_label.strip()]
    tz = ZoneInfo(tz_name)
    parts: list[str] = []
    cited: list[ArcSummaryV1] = []
    for person in (False, True):
        mine = [a for a in plays if a.subject_ref.startswith(SITTING_SUBJECT_PREFIX) == person]
        if not mine:
            continue
        arc = max(mine, key=lambda a: (a.ended_at or a.began_at, a.arc_id))
        began = as_utc(arc.began_at).astimezone(tz).strftime("%H:%M")
        ended = as_utc(arc.ended_at or arc.last_seen_at or arc.began_at).astimezone(tz).strftime("%H:%M")
        # A sitting's label says who played (orion.temporal_self.sources.retro_play_label).
        lead = "On your Retro service: " if person else "Played "
        parts.append(f"{lead}{arc.subject_label.strip()} ({began} to {ended}) {_ref(arc)}.")
        cited.append(arc)
    return (" ".join(parts), cited) if parts else None


def _thread_arc(thread: OpenThreadV1, concern: dict[str, ArcSummaryV1]) -> ArcSummaryV1 | None:
    """The arc a thread cites: its own ``arc_id`` (frames since thread arc ids), else the open
    concern arc of the same subject in ``arcs_today`` (older frames; may have fallen off the cap)."""
    if thread.arc_id:
        return ArcSummaryV1(
            arc_id=thread.arc_id, kind="concern", subject_ref=thread.subject_ref,
            subject_label=thread.subject_label, began_at=thread.first_seen_today, status="open",
            attention_returns=thread.returns_today, last_seen_at=thread.last_returned,
        )
    return concern.get(thread.subject_ref)


def _threads_clause(frame: TemporalSelfFrameV1, limit: int = MAX_THREAD_REFS) -> tuple[str, list[ArcSummaryV1]] | None:
    """Every open thread with its own citation, most recently returned first.

    Over ``MAX_THREAD_REFS`` threads the clause says how many it lists ("the 5 most recent"), so
    every thread it renders is cited and the count stays true. A thread with no arc to cite (an
    older frame whose concern arc fell off ``arcs_today``) is counted, not cited. ``limit`` shrinks
    when the cue is over its length cap, before the clause itself would be dropped."""
    if not frame.open_threads:
        return None
    concern = {a.subject_ref: a for a in frame.arcs_today if a.kind == "concern" and a.status != "closed"}
    ordered = sorted(frame.open_threads, key=lambda t: (t.last_returned, t.subject_ref), reverse=True)
    arcs = [a for a in (_thread_arc(t, concern) for t in ordered) if a is not None]
    if not arcs:
        return None
    n = len(frame.open_threads)
    listed = arcs[:max(1, limit)]
    refs = " ".join(_ref(a) for a in listed)
    if len(listed) == n:
        cited = ""
    elif len(arcs) == n:
        cited = ", the most recent" if len(listed) == 1 else f", the {len(listed)} most recent"
    elif len(listed) == 1:
        cited = ", 1 with its record"
    else:
        cited = f", {len(listed)} with their records"
    return f"{n} open thread{'s' if n != 1 else ''} from conversation{cited} {refs}.", listed


_FRAME_LISTS = {
    "arcs_today": ArcSummaryV1,
    "expectations_pending": ExpectationRefV1,
    "expectations_resolved_today": ExpectationRefV1,
    "open_threads": OpenThreadV1,
}
_FRAME_ONES = {
    "active_arc": ArcSummaryV1,
    "previous_arc": ArcSummaryV1,
}


def _parses(model: type, item: Any) -> bool:
    try:
        model.model_validate(item)
    except ValidationError:
        return False
    return True


def coerce_temporal_frame(raw: dict[str, Any]) -> TemporalSelfFrameV1 | None:
    """Parse a frame. Skip an item this model cannot parse instead of rejecting the frame.

    ``TemporalSelfFrameV1`` forbids unknown fields and unknown nested values. One
    bad arc, one bad expectation (an event ref), or a key this build does not
    know used to make ``model_validate`` throw and blank the cue. Those items
    are dropped. A body that is still not a frame returns None.
    """

    try:
        return TemporalSelfFrameV1.model_validate(raw)
    except ValidationError:
        pass
    cleaned = {key: value for key, value in raw.items() if key in TemporalSelfFrameV1.model_fields}
    for key, model in _FRAME_LISTS.items():
        items = cleaned.get(key)
        if not isinstance(items, list):
            continue
        cleaned[key] = [item for item in items if _parses(model, item)]
    for key, model in _FRAME_ONES.items():
        item = cleaned.get(key)
        if item is not None and not _parses(model, item):
            cleaned[key] = None
    by_kind = cleaned.get("active_by_kind")
    if isinstance(by_kind, dict):
        cleaned["active_by_kind"] = {
            name: item for name, item in by_kind.items() if _parses(ArcSummaryV1, item)
        }
    try:
        return TemporalSelfFrameV1.model_validate(cleaned)
    except ValidationError:
        return None


def project_stance_cue(
    frame: TemporalSelfFrameV1 | dict[str, Any] | None,
    now: datetime,
    *,
    max_age_sec: float = DEFAULT_MAX_AGE_SEC,
    tz_name: str = DEFAULT_TZ,
    max_chars: int = STANCE_CUE_MAX_CHARS,
) -> TemporalSelfStanceCueV1:
    now = now.astimezone(timezone.utc)
    if frame is None:
        return _skip(now, "fetch_failed")
    if not isinstance(frame, TemporalSelfFrameV1):
        if not isinstance(frame, dict):
            return _skip(now, "invalid_frame")
        parsed = coerce_temporal_frame(frame)
        if parsed is None:
            return _skip(now, "invalid_frame")
        frame = parsed
    if frame.day_id != day_id_for(now, tz_name):
        return _skip(now, "wrong_day", frame)
    as_of = as_utc(frame.as_of)
    assert as_of is not None
    if (now - as_of).total_seconds() > max_age_sec:
        return _skip(now, "stale", frame)
    if (as_of - now).total_seconds() > MAX_FUTURE_SKEW_SEC:
        # A frame "from the future" means one of the two clocks is wrong: no ages can be trusted.
        return _skip(now, "clock_skew", frame)

    silent = any(w.startswith(SILENT_BROADCAST_WARNING) for w in frame.warnings)
    dropped = 0
    local = now.astimezone(ZoneInfo(tz_name))
    phase = PHASE_WORDS.get(day_phase_for(now, tz_name), day_phase_for(now, tz_name))
    head = (f"{phase}, {local.strftime('%a %H:%M')} local "
            f"(day record as of {as_of.astimezone(ZoneInfo(tz_name)).strftime('%H:%M')}).")

    # (clause, arcs it cites). Order is priority: the cap drops from the bottom.
    clauses: list[tuple[str, list[ArcSummaryV1]]] = []
    active = frame.active_arc
    if active is not None and active.kind == "attention" and silent:
        dropped += 1
        active = None
    elif active is None and silent:
        # No open arc while the attention log is silent is not rest: the instrument stopped.
        dropped += 1
    else:
        clauses.append((_active_clause(now, active), [active] if active else []))

    previous = frame.previous_arc
    if previous is not None and not (silent and previous.kind == "attention"):
        clauses.append((_previous_clause(now, previous), [previous]))
    elif previous is not None:
        dropped += 1

    if active is None or active.kind != "conversation":
        talks = [a for a in frame.arcs_today if a.kind == "conversation" and a.last_seen_at is not None]
        if talks:
            last = max(talks, key=lambda a: (a.last_seen_at, a.arc_id))
            if previous is None or last.arc_id != previous.arc_id:
                clauses.append((f"Juniper last spoke {_ago(now, last.last_seen_at)} ago {_ref(last)}.", [last]))

    strain = _strain_clause(frame, tz_name)
    if strain is not None:
        clauses.append(strain)

    company = _company_clause(frame, tz_name)
    if company is not None:
        clauses.append(company)

    play = _play_clause(frame, tz_name)
    if play is not None:
        clauses.append(play)

    # Below company and play (rare, short, and play was dropped by the cap on every real 10-11 frame
    # when it sat last), above threads and sleep. A busy cue drops threads and sleep first.
    binding = _binding_clause(frame, now, tz_name)
    if binding is not None:
        clauses.append(binding)

    thread_clause = _threads_clause(frame)
    if thread_clause is not None:
        clauses.append(thread_clause)

    sleeps = [a for a in frame.arcs_today if a.kind == "sleep"]
    if sleeps:
        last_sleep = max(sleeps, key=lambda a: (a.ended_at or a.last_seen_at or a.began_at, a.arc_id))
        if last_sleep.status == "open":
            clauses.append((f"Asleep since {_ago(now, last_sleep.began_at)} ago {_ref(last_sleep)}.", [last_sleep]))
        else:
            woke = last_sleep.ended_at or last_sleep.last_seen_at or last_sleep.began_at
            clauses.append((f"Last slept {_ago(now, woke)} ago {_ref(last_sleep)}.", [last_sleep]))

    kept = list(clauses)
    thread_limit = MAX_THREAD_REFS
    binding_limit = MAX_BINDING_NAMED
    while kept and len(" ".join([head] + [c for c, _ in kept])) > max_chars:
        if thread_clause is not None and kept[-1] is thread_clause and len(thread_clause[1]) > 1:
            # Cite fewer threads (the count stays true) before dropping the clause.
            thread_limit = len(thread_clause[1]) - 1
            thread_clause = _threads_clause(frame, thread_limit)
            kept[-1] = thread_clause
            continue
        if binding is not None and kept[-1] is binding and binding_limit > 1:
            # Name one binding constraint (the rest counted as "and N more") before dropping it.
            binding_limit -= 1
            binding = _binding_clause(frame, now, tz_name, limit=binding_limit)
            kept[-1] = binding
            continue
        kept.pop()
        dropped += 1
    text = " ".join([head] + [c for c, _ in kept])
    if len(text) > max_chars:  # the head alone cannot overrun; belt and braces
        text = head[:max_chars]

    arc_ids: list[str] = []
    labels: dict[str, list[str]] = {}
    for _, arcs in kept:
        for arc in arcs:
            if arc.arc_id not in arc_ids:
                arc_ids.append(arc.arc_id)
            if arc.kind == "company":
                # A person's name is not a label of Orion's day: matching it would mark every
                # uncited mention of Juniper as an unverified day claim.
                continue
            label = arc.subject_label.strip()
            if label and label in text:  # only what Orion was actually shown is a match label
                labels.setdefault(label, [])
                if arc.arc_id not in labels[label]:
                    labels[label].append(arc.arc_id)
    return TemporalSelfStanceCueV1(
        text=text, day_id=frame.day_id, frame_as_of=as_of, rendered_at=now,
        arc_ids=arc_ids, labels=labels, clauses_dropped=dropped,
    )
