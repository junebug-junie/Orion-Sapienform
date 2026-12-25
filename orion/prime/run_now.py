"""The rules of a curiosity run Prime asks for now (``curiosity_focus`` with ``"now": true``; design
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

Pure: no database, no HTTP. Hub (services/orion-hub/scripts/prime_gate_run_now.py) starts the run and records it; orion-mind
(services/orion-mind/app/prime_run_now_side.py) asks for it and shows Prime what came of it. The gate's common rules are in
orion/prime/gate.py.

* The run skips curiosity's own pace (its cooldown and its daily cap) and nothing else. Any other hold makes it wait, for as long as
  a queued question would wait.
* A run that was handed over and gave no receipt may be running. It is never called "did not start", and no second one is started
  while it may exist.
* The waiting slot is not touched: a question that waits there, Juniper's above all, stays where it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

from orion.chores.turn import last_line
from orion.curiosity.focus import FOCUS_TTL
from orion.prime import gate
from orion.prime.found import finding
from orion.schemas.prime_gate import GateState, PrimeGateCuriosityV1, PrimeGateRequestV1

# How long an ask waits for its run: as long as a question in the waiting slot does.
WAIT_FOR = FOCUS_TTL
# finish_detail in services/orion-durable-runs/app/graph.py keeps this much of a reply; the journal has the whole of it.
KEPT_REPLY_CHARS = 8000

# Curiosity's own names for its holds (services/orion-hub/scripts/curiosity_investigation.py), in plain words. Prime and Juniper
# read these, so they are in the third person.
_HOLDS = {
    "disabled": "curiosity is switched off",
    "outside_window": "it is outside the hours curiosity runs in",
    "rest_drive_cooldown": "Orion is tired, so curiosity keeps a longer pause between runs",
    "arousal_strained": "Orion is strained",
    "arousal_engaged": "Orion is in a conversation",
    "arousal_engaged_cooldown": "Orion is in a conversation, so curiosity keeps a longer pause between runs",
    "host_resting": "the machine Orion's model runs on is resting",
    "queue_backlog": "earlier curiosity runs are still waiting for the GPU",
    "held_off:energy_stakes": "power use this month is near its limit",
    "already_running": "another curiosity run is starting or running",
    "pg_role_missing": "the database login a curiosity run reads with is missing",
    "graph_unavailable": "Orion's own graph can not be reached",
    "stores_not_ready": "Hub has only just started",
    "stores_unavailable": "Orion's memory can not be read",
    "no_approved_material": "curiosity has no study material",
    "question_not_recorded": "the question could not be written down with its run",
    "run_not_sent": "Hub could not hand the run over",
}


def hold_words(hold: str) -> str:
    return _HOLDS.get(hold, f"curiosity holds it ({hold})")


def end_of_run(run: Optional[Mapping[str, Any]], record: Optional[Mapping[str, Any]], rest: Optional[str], *, now: datetime,
               deadline_at: Optional[datetime]) -> Optional[gate.End]:
    """How the run ended, or None while that is not known. ``run``: GET /runs/<id>, None when orion-durable-runs knows none.
    ``record``: {status, detail} of its last recorded end, None when there is none yet. ``rest``: what the journal has of the reply past
    KEPT_REPLY_CHARS, None when that is not there. Its result needs no delivery: a finished curiosity run is in the next daily letter by itself."""
    detail = (record or {}).get("detail") or {}
    status = str((run or record or {}).get("status") or "")
    if status != "completed":
        return gate.end_of_run(None, {"status": status, "error": detail.get("error")} if status else None, now=now, deadline_at=deadline_at)
    kept = str(detail.get("finding_text") or "")
    text, cut = gate.clean(kept), len(kept) >= KEPT_REPLY_CHARS
    if not text or (cut and rest is None):
        # The run is over and its record is still on its way. Never told as a failure.
        late = deadline_at is not None and now >= deadline_at + gate.LOST_AFTER
        return gate.End("done", "the run finished; Hub has no whole copy of its reply") if late else None
    if cut:
        # The cut can be in the middle of the line, or right after it.
        end = last_line(text) + kept[len(kept.rstrip()):] + rest
        ask = next((a for line in reversed(end.splitlines()) if (a := gate.needs_juniper(line))), None)
        text = gate.clean(kept + rest)
    else:
        ask = gate.needs_juniper(text)
    found = finding(text)
    if ask:
        return gate.End("needs_juniper", "the reply says it needs something from Juniper", ask=ask, found=found)
    return gate.End("done", "the run finished; its result goes in the next daily letter", found=found)


# --- Prime's side: what it asked for, and what it is shown ------------------------------------------------------------

STATE_KEY = "orion:prime:gate:run_now"
FAILED_STATES = frozenset({"refused", "did_not_work", "lost", "stopped"})


class PrimeRunNowAskV1(BaseModel):
    """One question asked for now. Saved before it is sent, and sent again until Hub has it."""

    model_config = ConfigDict(extra="forbid")

    focus_id: str
    gate_id: str
    # None: found in Hub's list, so Hub has it.
    request: Optional[PrimeGateRequestV1] = None
    stored: bool = False
    state: Optional[GateState] = None
    reason: Optional[str] = None
    run_id: Optional[str] = None

    @property
    def waits(self) -> bool:
        """No run has it yet, as far as Prime knows, so it can still be taken back."""
        return self.run_id is None and self.state in (None, "waiting")


class PrimeRunNowStateV1(BaseModel):
    """In a Redis key of its own, so an older image still loads everything else."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["prime.run_now_state.v1"] = "prime.run_now_state.v1"
    asks: list[PrimeRunNowAskV1] = Field(default_factory=list)


def fold(st: PrimeRunNowStateV1, info: PrimeGateCuriosityV1, open_focus: frozenset[str]) -> PrimeRunNowStateV1:
    """What Hub says about the asks whose question is still open. One this side forgot is taken up again from Hub's list."""
    hub = {a.gate_id: a for a in info.asks}
    out = []
    for ask in st.asks:
        got = hub.pop(ask.gate_id, None)
        out.append(ask if got is None else ask.model_copy(update={
            "stored": True, "state": got.state, "reason": got.reason, "run_id": got.run_id}))
    out += [PrimeRunNowAskV1(focus_id=a.focus_id, gate_id=a.gate_id, stored=True, state=a.state, reason=a.reason, run_id=a.run_id)
            for a in hub.values() if a.focus_id in open_focus]
    return PrimeRunNowStateV1(asks=[a for a in out if a.focus_id in open_focus])


@dataclass(frozen=True)
class RunNowView:
    """What one thought knows about it. ``error``: Hub could not say, so nothing is open."""

    info: Optional[PrimeGateCuriosityV1] = None
    error: Optional[str] = None
    # The asks that wait: focus id -> why, in plain words.
    waiting: Mapping[str, str] = field(default_factory=dict)

    @property
    def closed(self) -> Optional[str]:
        """Why a run can not be asked for at all, or None. One that would only wait is open."""
        if self.info is None:
            return f"Hub could not say whether one can start ({self.error or 'not read'})"
        return None if self.info.enabled else (self.info.why_not or "Hub does not offer it")


NORMAL_WAY = 'the normal way (no "now")'


def frame_lines(view: RunNowView, *, questions: Mapping[str, str], other_open: bool, slot_free: bool = True) -> list[str]:
    """What is left today, and why a run is not open when it is not. ``questions``: focus id -> the open question's words.
    The count is left out while a question of Prime's is open: it moves only for one that was not held back.
    ``slot_free``: a question sent the normal way would be taken; else nothing here says that it would."""
    info, left = view.info, 0
    slot_free = slot_free and not other_open
    out: list[str] = []
    if view.closed:
        out = [f"A run of its own now is not open: {view.closed}."]
    else:
        left = max(0, info.per_day - info.started_today)
        if not other_open and not view.waiting:
            out = [f'Runs you can start now ("now": true): {left} of {info.per_day} left today (Denver day).']
    for focus_id, why in view.waiting.items():
        out.append(f"Your question {questions.get(focus_id, '')!r} waits for a run of its own: {why}. It starts by itself when that is over, "
                   f"within {WAIT_FOR.total_seconds() / 3600:.0f} hours of when you asked."
                   + (f" You can still queue a question {NORMAL_WAY}; that can take its place." if slot_free else ""))
    if view.closed:
        return out
    if other_open:
        out.append("None can be asked for while a question of yours is still open.")
    elif not view.waiting:
        wait = f"{info.started_today} of {info.per_day} are used today, so it starts tomorrow" if not left else info.hold
        if wait:
            out.append(f"One you ask for now would wait: {wait}." + (f" The question can still be queued {NORMAL_WAY}." if slot_free else ""))
    return out


PROMPT = f"""

A curiosity_focus question can have a run of its own now, instead of waiting for curiosity's next regular run: "now": true in the move.
What it costs: one of the {gate.CURIOSITY_NOW_PER_DAY} such runs you have in a day, a whole curiosity run on the GPU, which also counts as one of curiosity's own runs for
the day and restarts its pause, and an email to Juniper that it is starting, with your "why". It skips only that pause and that
daily count. Your body still decides: when you are tired, in a conversation, or the machine rests, the run waits and CURIOSITY says
for what. A question that already waits for the next regular run keeps its place. Some are held back at random, like any question,
and words you wrote to Juniper still go: tell her what you want to know, not that a run has started. Leave "now" out when the next regular run is soon enough."""


__all__ = ["FAILED_STATES", "KEPT_REPLY_CHARS", "PROMPT", "PrimeRunNowAskV1", "PrimeRunNowStateV1", "RunNowView", "STATE_KEY", "WAIT_FOR",
           "end_of_run", "fold", "frame_lines", "hold_words"]
