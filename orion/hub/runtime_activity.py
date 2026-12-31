"""What is Orion running right now -- one small in-memory reducer for Hub.

Hub is the only process that both dispatches every curiosity run (via cortex
to orion-durable-runs) and hands every harness turn to the governor, so Hub
already sees the start of everything this page shows. The rest arrives on bus
channels Hub already consumes. Nothing here is a new producer, schema, or
channel; this folds facts that already exist into one snapshot a page can
read, and pushes a version bump to whoever is listening.

Sources folded (all pre-existing):

- ``orion:durable:run:state`` (DurableRunStateV1) -- every node transition of
  a curiosity run. Fed from CuriosityInvestigation's existing subscription.
- ``_dispatch_durable_run`` in curiosity_investigation -- the only place that
  knows which *line* (investigate / self_inquiry) a run is on before it ends.
- ``orion:harness:run:step`` (HarnessRunStepV1) -- fed from HarnessStepRelay's
  existing subscription. The FIRST step for a correlation_id is the evidence
  that the governor actually started the turn; before that it is queued.
- ``execute_unified_turn`` -- Hub's own handoff to the governor: which lane
  (chat / agent, the governor's two serial dispatch loops), which mode, which
  model label, which caller (source tag), and the HarnessRunV1 outcome.
- orion-gpu-pool state (Hub's live pool feed) -- per-role leases held / slots and
  leases waiting, since the 2026-09-24 gateway cutover (was the gateway's own
  ``/admission`` gauges). A different multiplexer from the governor's.
  Its granted leases also say which pool role (GPU seat) each turn is really
  on: a lease's ``turn_correlation_id`` is the turn's correlation_id. A turn
  asks for a lane (``lane``, from its model label), but the pool may grant
  another seat (a round-up that asked for agent was granted the lent chat seat,
  2026-12-08), so the snapshot groups a turn by ``pool_role`` once one is seen.

Runtime truth rule: a turn is "running" only once a step has been observed;
a run is "active" only while its last transition says running/resumed.
Absent is reported as absent (``first_step_at: null``), never guessed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from orion.cockpit.markers import COCKPIT_WORKING_NOTES_MARKER
from orion.harness.step_summary import _extract_tool_name, _summarize_content_blocks, summarize_harness_step
from orion.llm.routes import is_agent_route_model_label

logger = logging.getLogger("orion-hub.runtime_activity")

ACTIVE_RUN_STATUSES = frozenset({"running", "resumed"})
TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "abandoned"})
GOVERNOR_LANES = ("chat", "agent")

# The motor-boot marker step (orion/harness/runner.py publishes step_index=-1
# with this key) carries the whole prompt. Never keep it; only note it fired.
_COCKPIT_MARKER_KEY = "_cockpit"

# Step types that prove the model or a tool is still working. Anything else (hooks, task
# notes, context_pressure, _cockpit markers) can trail the result of a turn that is over.
_WORK_STEP_TYPES = frozenset({"assistant", "user", "tool_progress"})

_MAX_TRANSITIONS_PER_RUN = 40
_RECENT_STEP_SUMMARIES = 5
_RECENT_DETAILS = 8


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_ts(raw: Any, fallback: float) -> float:
    """generated_at from a DurableRunStateV1 payload (ISO string after
    model_dump) -> epoch seconds. Falls back to *fallback* on anything odd so
    a malformed timestamp can never drop the transition itself."""
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(raw, str) and raw:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return fallback
    return fallback


def lane_for_model_label(model_label: str | None) -> str:
    """Same predicate HarnessGovernorClient.run() uses to pick its dispatch
    queue, on the same field -- so the lane shown here cannot disagree with
    the queue the turn actually waits in."""
    return "agent" if is_agent_route_model_label(model_label) else "chat"


def summarize_step(step: dict[str, Any], *, index: int) -> str:
    """Short, prompt-free label for one FCC motor step."""
    if not isinstance(step, dict):
        return "step"
    if _COCKPIT_MARKER_KEY in step:
        return "working notes" if step[_COCKPIT_MARKER_KEY] == COCKPIT_WORKING_NOTES_MARKER else "motor boot"
    tool = _extract_tool_name(step)
    if tool:
        return f"tool {tool}"
    try:
        text = summarize_harness_step(step, index=max(index, 0))
    except Exception:  # noqa: BLE001 -- a label, never worth failing a fold
        text = ""
    text = " ".join(str(text or "").split())
    return text[:80] or "step"


def step_detail(step: dict[str, Any]) -> str:
    """What the motor did in this step, with the tool's arguments; also a tool that failed. "" for anything else. For the
    small model that mutters (orion/hub/quick_ack.py) and never in snapshot(): arguments can hold private words."""
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    message = raw.get("message") if isinstance(raw, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    blocks = [b for b in content if isinstance(b, dict) and (
        b.get("type") == "tool_use" or (b.get("type") == "tool_result" and b.get("is_error")))] if isinstance(content, list) else []
    return _summarize_content_blocks(blocks, tool_result_cap=120)[:400]


@dataclass
class RunRecord:
    run_id: str
    correlation_id: str
    workflow: str = "curiosity.investigate"
    line: str | None = None
    status: str = "dispatched"
    node: str | None = None
    next_node: str | None = None
    resumed_from_node: str | None = None
    started_at: float = 0.0
    updated_at: float = 0.0
    finished_at: float | None = None
    error: str | None = None
    finish: dict[str, Any] = field(default_factory=dict)
    transitions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE_RUN_STATUSES or self.status == "dispatched"


@dataclass
class TurnRecord:
    correlation_id: str
    lane: str
    mode: str
    model_label: str | None
    source: str
    requested_at: float
    first_step_at: float | None = None
    last_step_at: float | None = None
    step_count: int = 0
    recent_steps: list[str] = field(default_factory=list)
    # step_detail of the last steps, and how many there were in all. Not in snapshot().
    details: list[str] = field(default_factory=list)
    details_seen: int = 0
    finished_at: float | None = None
    ok: bool | None = None
    error: str | None = None
    compliance_verdict: str | None = None
    fcc_elapsed_sec: float | None = None
    served_model: str | None = None
    # The pool role (GPU seat) this turn sits on now; None: no live lease for it.
    # Set from a granted request lease that carries the turn's id. Between model
    # calls it follows the run's hold lease (pool_hold_id, learned from the request
    # lease's hold_lease_id). When neither is live the role clears on the next poll,
    # so a recalled, expired or moved hold does not leave a stale seat on the turn.
    pool_role: str | None = None
    pool_hold_id: str | None = None
    # True: this Hub process never handed the turn over (usually it restarted mid-turn), it
    # only saw steps. turn_finished never comes for it, so its own steps must end it.
    orphan: bool = False
    # An orphan's result step was seen at least once, even if later work reopened it.
    had_result: bool = False

    @property
    def group(self) -> str:
        """The snapshot lane this turn is listed under: the seat it is on, else the lane it asked for."""
        return self.pool_role or self.lane

    @property
    def phase(self) -> str:
        if self.finished_at is not None:
            return "finished"
        return "running" if self.first_step_at is not None else "queued"


class RuntimeActivity:
    """Fold + snapshot. Every fold bumps ``version`` and wakes subscribers."""

    def __init__(
        self,
        *,
        now: Callable[[], float] = time.time,
        finished_ttl_sec: float = 900.0,
        max_finished: int = 30,
        max_turns: int = 500,
        max_runs: int = 200,
        dispatched_stale_sec: float = 1800.0,
        orphan_stale_sec: float = 1800.0,
    ) -> None:
        self._now = now
        self._finished_ttl_sec = max(1.0, float(finished_ttl_sec))
        self._max_finished = max(1, int(max_finished))
        self._max_turns = max(1, int(max_turns))
        self._max_runs = max(1, int(max_runs))
        # A run dispatched via cortex-orch but never followed by ANY
        # DurableRunStateV1 event (the runner never started it, or died
        # before its first transition) has no terminal status to age out
        # on -- RunRecord.active treats bare "dispatched" as active
        # indefinitely. Review finding 2026-09-09: without this, such a
        # run reads as a permanent phantom "running" chip until the count
        # cap (default 200 runs, i.e. weeks at real curiosity cadence)
        # happens to evict it. Age it out on wall-clock time instead.
        self._dispatched_stale_sec = max(1.0, float(dispatched_stale_sec))
        # An orphan turn with no step for this long is dropped (its result step was
        # missed). A later step brings it back.
        self._orphan_stale_sec = max(1.0, float(orphan_stale_sec))
        self._runs: "OrderedDict[str, RunRecord]" = OrderedDict()
        self._turns: "OrderedDict[str, TurnRecord]" = OrderedDict()
        self._gateway: dict[str, Any] | None = None
        self._gateway_error: str | None = None
        self._gateway_at: float | None = None
        self.version = 0
        self._subscribers: set[asyncio.Queue] = set()

    # ------------------------------------------------------------------ pub/sub
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=8)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def _bump(self) -> None:
        # Eviction rides every fold, whichever side the fold touched -- a
        # finished run must not outlive its TTL just because only turn
        # events arrived since. snapshot() sweeps too, for a quiet process.
        self._evict_runs()
        self._evict_turns()
        self.version += 1
        for q in list(self._subscribers):
            try:
                q.put_nowait(self.version)
            except asyncio.QueueFull:
                # A slow reader still gets the newest version on its next
                # drain; the queue is a wake-up, not a log.
                continue

    # ----------------------------------------------------------- curiosity runs
    def run_dispatched(self, *, run_id: str, correlation_id: str, line: str) -> None:
        now = self._now()
        rec = self._runs.get(run_id)
        if rec is None:
            rec = RunRecord(run_id=run_id, correlation_id=correlation_id, started_at=now, updated_at=now)
            self._runs[run_id] = rec
        rec.line = line or rec.line
        rec.correlation_id = correlation_id or rec.correlation_id
        rec.updated_at = now
        self._bump()

    def run_state(self, payload: dict[str, Any]) -> None:
        """One DurableRunStateV1 payload (already validated upstream or raw
        dict -- only the fields named here are read)."""
        run_id = str(payload.get("run_id") or "")
        if not run_id:
            return
        now = self._now()
        ts = _parse_ts(payload.get("generated_at"), now)
        rec = self._runs.get(run_id)
        if rec is None:
            rec = RunRecord(
                run_id=run_id,
                correlation_id=str(payload.get("correlation_id") or ""),
                started_at=ts,
                updated_at=ts,
            )
            self._runs[run_id] = rec
        rec.workflow = str(payload.get("workflow") or rec.workflow)
        status = str(payload.get("status") or rec.status)
        rec.status = status
        rec.node = payload.get("node") or rec.node
        rec.next_node = payload.get("next_node")
        if payload.get("resumed_from_node"):
            rec.resumed_from_node = str(payload["resumed_from_node"])
        rec.updated_at = max(rec.updated_at, ts)
        detail = payload.get("detail") if isinstance(payload.get("detail"), dict) else {}
        if detail.get("line"):
            rec.line = str(detail["line"])
        if status in TERMINAL_RUN_STATUSES:
            rec.finished_at = ts
            if status == "failed":
                rec.error = str(detail.get("error") or "")[:300] or rec.error
            if status == "completed":
                rec.finish = {
                    k: detail[k]
                    for k in ("reach_out", "reach_out_why", "continue_line")
                    if k in detail
                }
                finding = str(detail.get("finding_text") or "")
                if finding:
                    rec.finish["finding_text"] = finding[:240]
        rec.transitions.append({"node": rec.node, "status": status, "at": _iso(ts)})
        if len(rec.transitions) > _MAX_TRANSITIONS_PER_RUN:
            del rec.transitions[: len(rec.transitions) - _MAX_TRANSITIONS_PER_RUN]
        self._bump()

    def backfill_runs(self, rows: list[dict[str, Any]]) -> int:
        """Cold-start: latest transition per run_id from
        substrate_durable_run_state. Only runs whose latest row is still
        running/resumed are worth knowing about; terminal rows are ignored.
        Returns how many were adopted. No bump per row -- one at the end."""
        adopted = 0
        for row in rows:
            status = str(row.get("status") or "")
            if status not in ACTIVE_RUN_STATUSES:
                continue
            run_id = str(row.get("run_id") or "")
            if not run_id or run_id in self._runs:
                continue
            ts = _parse_ts(row.get("generated_at"), self._now())
            first = _parse_ts(row.get("first_seen_at"), ts)
            rec = RunRecord(
                run_id=run_id,
                correlation_id=str(row.get("correlation_id") or ""),
                workflow=str(row.get("workflow") or "curiosity.investigate"),
                status=status,
                node=row.get("node"),
                next_node=row.get("next_node"),
                resumed_from_node=row.get("resumed_from_node"),
                started_at=first,
                updated_at=ts,
            )
            detail = row.get("detail")
            if isinstance(detail, str):
                try:
                    detail = json.loads(detail)
                except (TypeError, ValueError):
                    detail = None
            if isinstance(detail, dict) and detail.get("line"):
                rec.line = str(detail["line"])
            rec.transitions.append({"node": rec.node, "status": status, "at": _iso(ts), "backfilled": True})
            self._runs[run_id] = rec
            adopted += 1
        if adopted:
            self._bump()
        return adopted

    # ------------------------------------------------------------ harness turns
    def turn_requested(
        self,
        *,
        correlation_id: str,
        mode: str | None,
        model_label: str | None,
        source: str | None,
    ) -> None:
        cid = str(correlation_id or "")
        if not cid:
            return
        now = self._now()
        rec = TurnRecord(
            correlation_id=cid,
            lane=lane_for_model_label(model_label),
            mode=str(mode or "orion"),
            model_label=model_label or None,
            source=str(source or "chat"),
            requested_at=now,
        )
        self._turns[cid] = rec
        self._turns.move_to_end(cid)
        self._bump()

    def harness_step(self, payload: dict[str, Any]) -> None:
        cid = str(payload.get("correlation_id") or "")
        if not cid:
            return
        rec = self._turns.get(cid)
        if rec is None:
            # A step for a turn this Hub never requested (sibling replica, or
            # a turn requested before restart). Still real evidence that the
            # governor is busy on that lane -- keep it, lane unknown.
            rec = TurnRecord(
                correlation_id=cid,
                lane="unknown",
                mode="unknown",
                model_label=None,
                source="unknown",
                requested_at=self._now(),
                orphan=True,
            )
            self._turns[cid] = rec
            logger.info("runtime_activity_orphan_turn_seen corr=%s", cid)
        now = self._now()
        if rec.first_step_at is None:
            rec.first_step_at = now
        rec.last_step_at = now
        try:
            index = int(payload.get("step_index", 0))
        except (TypeError, ValueError):
            index = 0
        if index >= 0:
            rec.step_count = max(rec.step_count, index + 1)
        step = payload.get("step") if isinstance(payload.get("step"), dict) else {}
        rec.recent_steps.append(summarize_step(step, index=index))
        if len(rec.recent_steps) > _RECENT_STEP_SUMMARIES:
            del rec.recent_steps[: len(rec.recent_steps) - _RECENT_STEP_SUMMARIES]
        detail = step_detail(step)
        if detail:
            rec.details_seen += 1
            rec.details = [*rec.details, detail][-_RECENT_DETAILS:]
        raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
        if rec.orphan and raw.get("type") == "result":
            # The CLI's "result" event ends the turn.
            failed = bool(raw.get("is_error"))
            rec.finished_at, rec.ok, rec.had_result = now, not failed, True
            rec.error = str(raw.get("result") or "no_result")[:300] if failed else None
        elif rec.orphan and raw.get("type") in _WORK_STEP_TYPES:
            # Work after a result (turn-end review, a background task) means the turn went on.
            rec.finished_at = rec.ok = rec.error = None
        self._turns.move_to_end(cid)
        self._bump()

    def work_of(self, correlation_id: str) -> tuple[int, list[str]]:
        """How many steps of work this turn has done, and the last ones."""
        rec = self._turns.get(str(correlation_id or ""))
        return (rec.details_seen, list(rec.details)) if rec is not None else (0, [])

    def doing_now(self) -> str:
        """One line about what Orion is running now, or "" when nothing is known to run."""
        running = [t for t in self._turns.values() if t.phase == "running"]
        if not running:
            return ""
        turn = max(running, key=lambda t: t.last_step_at or 0.0)
        label = self.__dict__.get("_source_labels", {}).get(turn.source, (None, None))[0]
        what = label or {"chat": "answering an earlier message of Juniper's", "unknown": "something longer"}.get(
            turn.source, turn.source.replace("_", " "))
        return f"{what}; last step: {turn.details[-1]}" if turn.details else what

    def turn_finished(
        self,
        *,
        correlation_id: str,
        run: Any | None,
        error: str | None = None,
    ) -> None:
        cid = str(correlation_id or "")
        rec = self._turns.get(cid)
        if rec is None:
            return
        rec.finished_at = self._now()
        if run is not None:
            rec.ok = True
            rec.compliance_verdict = getattr(run, "compliance_verdict", None)
            rec.fcc_elapsed_sec = getattr(run, "fcc_elapsed_sec", None)
            rec.served_model = getattr(run, "fcc_served_model", None)
            step_count = getattr(run, "step_count", None)
            if isinstance(step_count, int):
                rec.step_count = max(rec.step_count, step_count)
        else:
            rec.ok = False
            rec.error = (error or "no_result")[:300]
        self._bump()

    # -------------------------------------------------------------- pool roles
    def pool_leases(self, leases: list[dict[str, Any]] | None) -> int:
        """Tag each unfinished turn with the pool role (GPU seat) it sits on now.

        1. A granted lease whose turn_correlation_id is the turn's id names the seat directly.
           A request lease's hold_lease_id names the run's hold (a hold lease names itself).
           A request beats a hold for the same turn: it is the seat the call runs on now.
           Live 2026-12-08: a hold carries the durable run's correlation_id and the request the
           harness turn's, so for a durable run the two do not meet; the rule is for a run that
           does share one id (Orion, PR #4721 r2 Q2).
        2. Between model calls no request lease is live: the turn takes the role of its
           remembered hold, while that hold is still granted or recalling.
        3. Neither is live (hold recalled, expired, cancelled; or a turn with no hold
           between calls): the role and the remembered hold clear, and the turn goes back
           under the lane it asked for.

        ``None`` means the pool could not be read: nothing changes. No bump of its own:
        the pool poll calls gateway_admission right after, which bumps. Returns how many
        turns changed role."""
        if leases is None:
            return 0
        live = [x for x in leases if isinstance(x, dict) and x.get("status") in ("granted", "recalling") and x.get("role")]
        holds = {str(x["lease_id"]): str(x["role"]) for x in live if x.get("kind") == "hold" and x.get("lease_id")}
        # Two granted leases for one turn (rare): a request beats a hold, then the newest grant
        # wins; equal or missing granted_at falls back to lease_id, so the pick does not depend
        # on list order. A lease with no kind is a request (the pool's default).
        direct: dict[str, tuple[tuple[int, str, str], str, str | None]] = {}
        for lease in live:
            cid = str(lease.get("turn_correlation_id") or "")
            if not cid:
                continue
            is_hold = lease.get("kind") == "hold"
            key = (0 if is_hold else 1, str(lease.get("granted_at") or ""), str(lease.get("lease_id") or ""))
            if cid not in direct or key > direct[cid][0]:
                hold = lease.get("lease_id") if is_hold else lease.get("hold_lease_id")
                direct[cid] = (key, str(lease["role"]), str(hold) if hold else None)
        changed = 0
        for cid, rec in self._turns.items():
            if rec.finished_at is not None:
                continue
            if cid in direct:
                _, role, hold = direct[cid]
                rec.pool_hold_id = hold or rec.pool_hold_id
            elif rec.pool_hold_id in holds:
                role = holds[rec.pool_hold_id]
            else:
                role = None
                rec.pool_hold_id = None   # the hold is gone: a later poll never revives it
            if rec.pool_role != role:
                rec.pool_role = role
                changed += 1
        return changed

    # -------------------------------------------------------------- gateway
    def gateway_admission(self, snapshot: dict[str, Any] | None, *, error: str | None = None) -> None:
        self._gateway_at = self._now()
        if snapshot is None:
            self._gateway_error = error or "unavailable"
        else:
            self._gateway = snapshot
            self._gateway_error = None
        self._bump()

    # -------------------------------------------------------------- eviction
    def _evict_runs(self) -> None:
        now = self._now()
        # Orphaned dispatch: never got a first state event, so `active` would
        # otherwise be true forever. Drop it outright rather than routing it
        # through the finished/TTL machinery below, which is keyed on
        # finished_at (None here) -- there is nothing to keep once it is
        # presumed abandoned.
        for run_id, r in list(self._runs.items()):
            if r.status == "dispatched" and (now - r.updated_at) > self._dispatched_stale_sec:
                self._runs.pop(run_id, None)
        finished = [r for r in self._runs.values() if not r.active]
        finished.sort(key=lambda r: r.finished_at or r.updated_at)
        stale = [
            r for r in finished if (now - (r.finished_at or r.updated_at)) > self._finished_ttl_sec
        ]
        overflow = finished[: max(0, len(finished) - self._max_finished)]
        for r in {id(x): x for x in stale + overflow}.values():
            self._runs.pop(r.run_id, None)
        while len(self._runs) > self._max_runs:
            self._runs.popitem(last=False)

    def _evict_turns(self) -> None:
        now = self._now()
        for cid, t in list(self._turns.items()):
            if t.orphan and t.finished_at is None and (now - (t.last_step_at or t.requested_at)) > self._orphan_stale_sec:
                self._turns.pop(cid, None)
                logger.info("runtime_activity_orphan_turn_dropped corr=%s steps=%s silent_sec=%.0f seat=%s had_result=%s",
                            cid, t.step_count, now - (t.last_step_at or t.requested_at), t.pool_role, t.had_result)
        finished = [t for t in self._turns.values() if t.finished_at is not None]
        finished.sort(key=lambda t: t.finished_at or 0.0)
        stale = [t for t in finished if (now - (t.finished_at or 0.0)) > self._finished_ttl_sec]
        overflow = finished[: max(0, len(finished) - self._max_finished)]
        for t in {id(x): x for x in stale + overflow}.values():
            self._turns.pop(t.correlation_id, None)
        while len(self._turns) > self._max_turns:
            self._turns.popitem(last=False)

    # -------------------------------------------------------------- snapshot
    def _run_dict(self, r: RunRecord, now: float) -> dict[str, Any]:
        end = r.finished_at if r.finished_at is not None else now
        turn = self._turns.get(r.correlation_id)
        return {
            "run_id": r.run_id,
            "correlation_id": r.correlation_id,
            "workflow": r.workflow,
            "line": r.line,
            "status": r.status,
            "active": r.active,
            "node": r.node,
            "next_node": r.next_node,
            "resumed_from_node": r.resumed_from_node,
            "started_at": _iso(r.started_at),
            "updated_at": _iso(r.updated_at),
            "finished_at": _iso(r.finished_at),
            "duration_sec": round(max(0.0, end - r.started_at), 1),
            "error": r.error,
            "finish": r.finish,
            "transitions": list(r.transitions),
            # The harness turn this run is on, joined by correlation_id
            # (CuriosityTurnRequestV1 carries the run's own correlation_id).
            "turn": self._turn_dict(turn, now) if turn is not None else None,
        }

    def set_source_label(self, source: str, label: str, url: str | None = None) -> None:
        """A readable name for a turn's source tag on the marquee (e.g. the PRs a session round-up reviews), and the Hub page
        about it (``url``), when it has one. Kept for the newest 64 sources."""
        labels = self.__dict__.setdefault("_source_labels", {})
        if labels.get(str(source)) == (str(label), url):
            return
        labels[str(source)] = (str(label), url)
        while len(labels) > 64:
            labels.pop(next(iter(labels)))
        self._bump()

    def _turn_dict(self, t: TurnRecord, now: float) -> dict[str, Any]:
        end = t.finished_at if t.finished_at is not None else now
        return {
            "correlation_id": t.correlation_id,
            # lane: what the turn asked for (governor queue). pool_role: the GPU seat it
            # was granted (null until a lease is seen). group: where the snapshot lists it.
            "lane": t.lane,
            "pool_role": t.pool_role,
            "group": t.group,
            "mode": t.mode,
            "model_label": t.model_label,
            "source": t.source,
            "label": self.__dict__.get("_source_labels", {}).get(t.source, (None, None))[0],
            "label_url": self.__dict__.get("_source_labels", {}).get(t.source, (None, None))[1],
            "phase": t.phase,
            "requested_at": _iso(t.requested_at),
            "first_step_at": _iso(t.first_step_at),
            "last_step_at": _iso(t.last_step_at),
            "finished_at": _iso(t.finished_at),
            "queued_sec": round(max(0.0, (t.first_step_at or end) - t.requested_at), 1),
            "elapsed_sec": round(max(0.0, end - t.requested_at), 1),
            # True: Hub did not see this turn start, so requested_at and elapsed_sec count
            # from the first step Hub saw, not from the real start.
            "seen_only": t.orphan,
            "step_count": t.step_count,
            "recent_steps": list(t.recent_steps),
            "ok": t.ok,
            "error": t.error,
            "compliance_verdict": t.compliance_verdict,
            "fcc_elapsed_sec": t.fcc_elapsed_sec,
            "served_model": t.served_model,
        }

    def snapshot(self) -> dict[str, Any]:
        self._evict_runs()
        self._evict_turns()
        now = self._now()
        runs = sorted(self._runs.values(), key=lambda r: (not r.active, -r.updated_at))
        turns = list(self._turns.values())
        lanes: dict[str, Any] = {}
        # Governor lanes always present; any other pool role only when a turn is on it.
        extra = sorted({t.group for t in turns} - set(GOVERNOR_LANES) - {"unknown"})
        for lane in GOVERNOR_LANES + tuple(extra) + ("unknown",):
            mine = [t for t in turns if t.group == lane]
            running = [t for t in mine if t.phase == "running"]
            queued = sorted((t for t in mine if t.phase == "queued"), key=lambda t: t.requested_at)
            recent = sorted((t for t in mine if t.phase == "finished"), key=lambda t: -(t.finished_at or 0.0))
            if lane not in GOVERNOR_LANES and not mine:
                continue
            lanes[lane] = {
                "running": [self._turn_dict(t, now) for t in running],
                "queued": [self._turn_dict(t, now) for t in queued],
                "recent": [self._turn_dict(t, now) for t in recent[:5]],
            }
        active_runs = [r for r in runs if r.active]
        busy = bool(active_runs) or any(
            lanes[l]["running"] or lanes[l]["queued"] for l in lanes
        )
        return {
            "version": self.version,
            "generated_at": _iso(now),
            "busy": busy,
            "curiosity_runs": [self._run_dict(r, now) for r in runs],
            "active_run_count": len(active_runs),
            "lanes": lanes,
            "gateway": {
                "snapshot": self._gateway,
                "error": self._gateway_error,
                "polled_at": _iso(self._gateway_at),
            },
        }


_singleton: RuntimeActivity | None = None


def get_runtime_activity() -> RuntimeActivity:
    """Process-wide instance. Hub's main.py wires bus/HTTP feeds around it;
    turn_orchestrator / curiosity_investigation / harness_step_relay call
    into it directly. One process, one answer to "what's running"."""
    global _singleton
    if _singleton is None:
        _singleton = RuntimeActivity()
    return _singleton


def reset_runtime_activity(instance: Optional[RuntimeActivity] = None) -> RuntimeActivity:
    """Tests: swap in a fresh (or fake-clock) instance."""
    global _singleton
    _singleton = instance or RuntimeActivity()
    return _singleton
