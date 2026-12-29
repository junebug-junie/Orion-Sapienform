"""One roam, as one experience, built only from stored rows.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Experience").

Input: the rows of one roam from embodied_roam_segment and body_roam_decision.
Output: a summary dict whose every number comes from those rows, and that
carries the segment ids and decision ids it was built from. A thing no row
holds is None or an empty list here, never a made-up value.

The Temporal Self adapter (orion/temporal_self/sources.py embodied_roam) calls
roam_summary() and roam_label(). The label never says the car "moved" from a
motor command: it reports camera shift, which is what the camera saw.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.embodiment.roam.house_map import UNSURE_LOOKS_TOLD
from orion.embodiment.roam.trace import segment_samples

THINGS_KEPT = 8
# End reasons where the body or the operator cut the roam short. The roam act is void on these
# (orion/grammar/body_roam_acts.py) and the now ranks them highest (orion/temporal_self/now.py).
ROAM_CUT_REASONS = frozenset({
    "rc_takeover", "window_closed", "camera_blind", "bus_lost", "link_lost", "uno_session_changed",
    "estop", "fault", "runtime_restart",
})


# The Pi puts this event on the closing segment it writes at the next start, when its program died in a roam.
END_NOT_OBSERVED = "end_not_observed"


def _json(v: Any) -> Any:
    if isinstance(v, (str, bytes)):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _ts(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    if isinstance(v, str) and v:
        try:
            t = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return None


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _lost_spells(decs: Sequence[Mapping[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """The times the car did not know where it was for UNSURE_LOOKS_TOLD looks in a row or more, from place_sure.
    A row that does not say (no look, a refused place, older than the map) neither ends nor lengthens a run.
    None when no row says."""
    said = [d for d in decs if d.get("place_sure") is not None]
    if not said:
        return None
    spells: list[dict[str, Any]] = []
    run: list[str] = []
    for d in [*said, None]:
        if d is not None and d["place_sure"] is False:
            run.append(d["decision_id"])
            continue
        if len(run) >= UNSURE_LOOKS_TOLD:
            spells.append({"looks": len(run), "from_decision_id": run[0],
                           "found_decision_id": d["decision_id"] if d is not None else None})
        run = []
    return spells


def roam_summary(segments: Sequence[Mapping[str, Any]],
                 decisions: Sequence[Mapping[str, Any]] = ()) -> Optional[dict[str, Any]]:
    """The summary of one roam, or None when there is no segment row."""
    segs = sorted((dict(s) for s in segments if s.get("segment_id")), key=lambda s: (s.get("seq_no") or 0))
    if not segs:
        return None
    first, last = segs[0], segs[-1]
    starts = [t for t in (_ts(s.get("started_at")) for s in segs) if t is not None]
    ends = [t for t in (_ts(s.get("ended_at")) for s in segs) if t is not None]
    started_at, ended_at = (min(starts) if starts else None), (max(ends) if ends else None)

    seg_seconds = driven_seconds = 0.0
    for s in segs:
        a, b = _ts(s.get("started_at")), _ts(s.get("ended_at"))
        share = _num(s.get("driven_share"))
        if a is not None and b is not None and share is not None:
            dur = max(0.0, (b - a).total_seconds())
            seg_seconds += dur
            driven_seconds += dur * share
    # Free floor ahead, averaged over the trace samples the Pi kept.
    free_sum = free_n = 0.0
    shift_measured = False
    for s in segs:
        for sample in segment_samples({"trace": _json(s.get("trace")), "events": _json(s.get("events"))}):
            shift_measured = shift_measured or sample.shift_px is not None
            if sample.free_ahead is not None:
                free_sum += sample.free_ahead * sample.dt_s
                free_n += sample.dt_s
    shift_total = round(sum(_num(s.get("shift_px_total")) or 0.0 for s in segs), 1)
    if not shift_total and not shift_measured:
        shift_total = None  # never measured is not 0
    seqs = [s.get("seq_no") for s in segs if isinstance(s.get("seq_no"), int)]
    missing = (max(seqs) + 1 - len(set(seqs))) if seqs else None
    # A steer the car did not take (held up, or the two clocks disagree). The planner's row does not know.
    steers_refused = sum(1 for s in segs for e in (_json(s.get("events")) or [])
                         if isinstance(e, (list, tuple)) and len(e) > 1 and e[1] == "steer_refused")

    decs = sorted((dict(d) for d in decisions if d.get("decision_id")), key=lambda d: str(d.get("decided_at") or ""))
    chosen = Counter(str(d["chosen"]) for d in decs if d.get("chosen_by") == "kev" and d.get("chosen"))
    reflex = Counter(str(d.get("outcome") or "no_reason") for d in decs if d.get("chosen_by") == "reflex_only")
    # The planner writes a save_place time only when the save was confirmed in time (a slow one can still land later).
    # Without the table, a place it
    # knew from an earlier start can count as new.
    places_unsaved = sum(1 for d in decs if d.get("place_id") and "save_place" not in (_json(d.get("timings_ms")) or {}))
    new_places: list[str] = []
    known_places: list[str] = []
    for d in decs:
        pid = d.get("place_id")
        if not isinstance(pid, str) or not pid:
            continue
        if d.get("place_is_new") is True:
            if pid not in new_places:
                new_places.append(pid)
        elif pid not in new_places and pid not in known_places:
            known_places.append(pid)
    things: Counter[str] = Counter()
    for d in decs:
        for opt in _json(d.get("options")) or []:
            if isinstance(opt, Mapping):
                for t in opt.get("things") or []:
                    if isinstance(t, str) and t.strip():
                        things[t.strip()] += 1

    intents: list[str] = []
    for s in segs:
        i = s.get("intent")
        if isinstance(i, str) and i.strip() and i not in intents:
            intents.append(i)
    return {
        "roam_id": first.get("roam_id"),
        "started_by": first.get("started_by"),
        "intent": intents[0] if intents else None,
        # The intent can be changed mid-roam (set_intent). Every wording, in order.
        "intents": intents,
        "why": first.get("why"),
        "lease_id": first.get("lease_id"),
        "correlation_id": first.get("correlation_id"),
        "started_at": started_at.isoformat() if started_at else None,
        "ended_at": ended_at.isoformat() if ended_at else None,
        "duration_s": round((ended_at - started_at).total_seconds(), 1) if started_at and ended_at else None,
        "driven_share": round(driven_seconds / seg_seconds, 3) if seg_seconds > 0 else None,
        "shift_px_total": shift_total,
        "free_ahead_mean": round(free_sum / free_n, 3) if free_n > 0 else None,
        "stuck_count": sum(int(s.get("stuck_count") or 0) for s in segs),
        "escapes": sum(int(s.get("escapes") or 0) for s in segs),
        "ended_reason": last.get("roam_ended_reason"),
        # False: the car's program died in the roam. ended_at is then only the last stored moment.
        "end_observed": not any(isinstance(e, (list, tuple)) and len(e) > 1 and e[1] == END_NOT_OBSERVED
                                for e in (_json(last.get("events")) or [])),
        "segment_ids": [s["segment_id"] for s in segs],
        "segments_missing": missing,
        "decision_ids": [d["decision_id"] for d in decs],
        "kev_choices": dict(chosen),
        "reflex_only": dict(reflex),
        "steers_refused": steers_refused,
        # Counts, never ids: this summary is kept on Orion's timeline, and a place can be forgotten.
        "places_new": len(new_places),
        "places_known": len(known_places),
        "places_unsaved": places_unsaved,
        "things_seen": [t for t, _ in things.most_common(THINGS_KEPT)],
        "looks_in_refused_places": sum(1 for d in decs if d.get("place_refused") is True),
        "lost": _lost_spells(decs),
        "map_ended_no_verdict": any(d.get("map_state") == "ended_now" for d in decs),
    }


def _duration_words(seconds: Optional[float]) -> str:
    if seconds is None:
        return "an unknown time"
    s = int(round(seconds))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60} s"


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def roam_label(summary: Mapping[str, Any]) -> str:
    """One plain line for the Temporal Self. Each clause is a number or word from the summary."""
    who = "I chose to roam" if summary.get("started_by") == "orion" else "Juniper started a roam of my car"
    seen, duration = summary.get("end_observed") is not False, summary.get("duration_s")
    length = _duration_words(duration if seen or duration else None)  # an unseen end after 0 s is not a length
    parts = [f"{who} for {'at least ' if not seen and duration else ''}{length}"]
    if summary.get("intent"):
        parts[0] += f" ({summary['intent']})"
    # Second, not last: a long line is cut from its end.
    reason = summary.get("ended_reason")
    if not seen:
        parts.append("the end was not seen: the car's program stopped in the middle of the roam")
    else:
        parts.append(f"ended: {str(reason).replace('_', ' ')}" if reason else "no end recorded")
    if summary.get("segments_missing"):
        parts.append(f"{_count(int(summary['segments_missing']), 'stretch', 'stretches')} of it not stored when this was written")
    if summary.get("map_ended_no_verdict"):
        parts.append("my house map stopped: its time ran out and no verdict was made")
    lost = summary.get("lost") or []
    if lost:
        looks = sum(int(s["looks"]) for s in lost)
        times = "" if len(lost) == 1 else f" ({len(lost)} times)"
        parts.append(f"the car did not know where it was for {looks} looks{times}, "
                     + ("then knew again" if lost[-1]["found_decision_id"] else "and did not find out"))
    share = summary.get("driven_share")
    drive = f"motors on {round(share * 100)}% of the time" if share is not None else "motor time not recorded"
    shift = summary.get("shift_px_total")
    parts.append(f"{drive}, camera shift {'not measured' if shift is None else f'{shift:g} px'}")
    if summary.get("stuck_count") or summary.get("escapes"):
        parts.append(f"stuck {_count(int(summary.get('stuck_count') or 0), 'time', 'times')}, "
                     f"{_count(int(summary.get('escapes') or 0), 'escape', 'escapes')}")
    n_dec = len(summary.get("decision_ids") or [])
    if n_dec:
        kev = sum((summary.get("kev_choices") or {}).values())
        # Orion chose to roam and why. The turns are the car's reflex and Kev, and the line says so.
        parts.append(f"the car steered itself: {_count(n_dec, 'look', 'looks')}, Kev picked the way {_count(kev, 'time', 'times')}")
        if summary.get("steers_refused"):
            parts.append(f"the car refused {_count(int(summary['steers_refused']), 'steer', 'steers')}")
        refused = int(summary.get("looks_in_refused_places") or 0)
        new, known = int(summary.get("places_new") or 0), int(summary.get("places_known") or 0)
        if new or known:
            parts.append(f"{_count(new, 'new place', 'new places')}, {known} known")
            if summary.get("places_unsaved"):
                parts.append(f"place memory not confirmed saved on {_count(int(summary['places_unsaved']), 'look', 'looks')}")
        elif not refused:
            parts.append("no place was read")
        if refused:
            parts.append(f"{_count(refused, 'look', 'looks')} in a place I refused, not described")
    else:
        parts.append("the planner stored no looks")
    if summary.get("things_seen"):
        parts.append("saw " + ", ".join(summary["things_seen"]))
    return "; ".join(parts)
