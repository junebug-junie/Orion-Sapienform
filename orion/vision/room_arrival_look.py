"""Room-arrival look act: hedge, expect signal, rate limits (issue #4537, patches 3-4).

Pure helpers shared by substrate-runtime (trigger) and orion-vision-council (executor).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

LOOK_DISPATCH_KIND = "look"
LOOK_TARGET_ID = "camera:cam0"
LOOK_ACTOR = "vision.room_arrival"
LOOK_OBJECT_REF = "camera:cam0"
LOOK_SIGNAL_ID = "look_face_verdict_possible"
LOOK_HORIZON_SEC = 300.0
# Produced closes on a grounded named_scene (Orion PR #4627 r2 q10). The
# PredictableSignal id stays look_face_verdict_possible until a rename patch;
# the basis text is the live contract for this act.
LOOK_BASIS = (
    "grounded named_scene narrative stored within 300s from the arrival still "
    "(detector-grounded caption; face hedge is metadata only)"
)

FACE_VERDICT_POSSIBLE = frozenset({"possible", "probable"})


def look_face_verdict_possible(state: str | None) -> float:
    return 1.0 if str(state or "") in FACE_VERDICT_POSSIBLE else 0.0


def display_name(subject: str | None, *, enrolled_subject: str) -> Optional[str]:
    if not subject or str(subject).lower() in ("unknown", "none"):
        return None
    if str(subject).lower() != str(enrolled_subject).lower():
        return None
    return subject.strip().title() if subject.islower() else subject.strip()


def hedged_person_hint(
    *,
    state: str | None,
    subject: str | None,
    score: float | None,
    enrolled_subject: str,
) -> str:
    """Face-verdict-bounded name hedge for the scene opening.

    Never stronger than state. Raw model scores stay out of prose (situation.py
    contract; Orion PR #4627 r2 q8/q9) — score belongs in NamedSceneEntitiesV1.
    ``score`` is accepted for call-site compatibility and ignored here.
    """
    del score  # kept on the signature; never rendered into scene_summary
    name = display_name(subject, enrolled_subject=enrolled_subject)
    st = str(state or "no_face")
    if st == "probable" and name:
        return f"probably {name}"
    if st == "possible" and name:
        return f"possibly {name}"
    return "a person"


def format_foveal_question(person_hint: str | None = None) -> str:
    """Identity-blind foveal prompt so the caption can contradict a weak match.

    ``person_hint`` is ignored (kept for call-site compatibility). The hedge is
    appended only after the description via ``format_named_scene_opening``.
    """
    del person_hint
    return "Describe what the person in this frame is doing."


def format_named_scene_opening(person_hint: str) -> str:
    if person_hint == "a person":
        return "A person came into the room."
    return f"A person came into the room. It is {person_hint}."


@dataclass(frozen=True)
class LookRateLimitVerdict:
    allowed: bool
    reason: str | None = None


class LookRateLimiter:
    """Hard daily cap + cooldown (patch 3 — no fake market when pricing is heavy)."""

    def __init__(
        self,
        *,
        max_per_day: int,
        cooldown_sec: float,
        now: datetime | None = None,
    ) -> None:
        self._max_per_day = max(0, int(max_per_day))
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._now = now or datetime.now(timezone.utc)
        self._look_times: list[datetime] = []

    def record(self, at: datetime | None = None) -> None:
        self._look_times.append(at or self._now)

    def check(self, *, now: datetime | None = None) -> LookRateLimitVerdict:
        now = now or self._now
        window_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        today = [t for t in self._look_times if t >= window_start]
        if self._max_per_day == 0:
            return LookRateLimitVerdict(False, "declined:cap")
        if len(today) >= self._max_per_day:
            return LookRateLimitVerdict(False, "declined:cap")
        if self._cooldown_sec > 0 and self._look_times:
            last = max(self._look_times)
            elapsed = (now - last).total_seconds()
            if elapsed < self._cooldown_sec:
                return LookRateLimitVerdict(False, "declined:cap")
        return LookRateLimitVerdict(True)

    @classmethod
    def from_timestamps(
        cls,
        timestamps: Sequence[datetime],
        *,
        max_per_day: int,
        cooldown_sec: float,
        now: datetime | None = None,
    ) -> LookRateLimiter:
        lim = cls(max_per_day=max_per_day, cooldown_sec=cooldown_sec, now=now)
        lim._look_times = list(timestamps)
        return lim


def pick_arrival_event_id(
    held_event_ids: Sequence[str],
    *,
    already_looked: set[str],
) -> Optional[str]:
    for eid in held_event_ids:
        if eid and eid not in already_looked:
            return str(eid)
    return None


def parse_face_candidate(payload: Mapping[str, Any]) -> tuple[str | None, str | None, float | None]:
    """Best face hypothesis from a vision-host identity_face artifact."""
    result: Any = payload
    if isinstance(payload.get("result"), dict):
        result = payload["result"]
    elif isinstance(payload.get("artifact"), dict):
        outputs = payload["artifact"].get("outputs")
        if isinstance(outputs, dict):
            result = outputs
    candidates = result.get("candidates") if isinstance(result, dict) else None
    if not isinstance(candidates, list) or not candidates:
        return None, "no_face", None
    best: dict[str, Any] | None = None
    best_rank = -1.0
    for c in candidates:
        if not isinstance(c, dict):
            continue
        sim = c.get("similarity")
        rank = float(sim) if isinstance(sim, (int, float)) else -1.0
        if rank > best_rank:
            best_rank = rank
            best = c
    if not best:
        return None, "no_face", None
    state = str(best.get("state") or "unsure")
    subj = str(best.get("subject") or "unknown")
    score = best.get("similarity")
    score_f = float(score) if isinstance(score, (int, float)) else None
    return subj if subj != "unknown" else None, state, score_f


__all__ = [
    "FACE_VERDICT_POSSIBLE",
    "LOOK_ACTOR",
    "LOOK_BASIS",
    "LOOK_DISPATCH_KIND",
    "LOOK_HORIZON_SEC",
    "LOOK_OBJECT_REF",
    "LOOK_SIGNAL_ID",
    "LOOK_TARGET_ID",
    "LookRateLimiter",
    "LookRateLimitVerdict",
    "display_name",
    "format_foveal_question",
    "format_named_scene_opening",
    "hedged_person_hint",
    "look_face_verdict_possible",
    "parse_face_candidate",
    "pick_arrival_event_id",
]