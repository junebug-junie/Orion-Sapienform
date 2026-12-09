"""orion-body-runtime daemon: the single owner of the Uno serial port.

Loop (one thread; the outbox pump runs on a second thread):
1. Keep the serial link up. Port missing or unplugged -> report unreachable
   and retry; never crash-loop, never resend an old command.
2. On a v2 boot (or v2 telemetry without a boot line) send "hello" to open
   the Uno session. Motion is refused until the hello reply arrives.
3. Track telemetry -> BodyTracker -> PhysicalBodyStateV1. Publish on every
   meaningful change, else heartbeat (1 s while not idle, 5 s idle). All
   events go through the local outbox first.
4. Motion requests arrive on the local control socket (attended operator
   today). Each passes motion_gate.admit, gets a fresh seq, and is followed to
   a terminal outcome (completed / timeout / interrupted / stopped / failed /
   rejected) that is published as PhysicalBodyOutcomeV1.

Nothing here retries motion. A lost link fails the in-flight command; the
firmware session check refuses anything formed before a reboot anyway.
"""

from __future__ import annotations
from orion.schemas.physical_body import COMPLETED_NO_ENCODERS_REASON

import json
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

from app import senses
from app.body_state import ActiveCommand, BodyTracker, _ts, change_events, signature, with_change
from app.bus import OUTCOME_CHANNEL, STATE_CHANNEL, AckListener, BusPublisher, envelope_json
from app.motion_gate import Admission, GateView, MotionRequest, admit
from app.retina_link import RetinaLink, interpret_witness
from app.serial_protocol import (
    BootBanner, HelloReply, MotorAck, MotorNak, Telemetry, format_hello, format_motor_v2,
    format_stop, parse_line,
)
from app.store import HEARTBEAT_MAX_AGE_S, BodyStore
from app.transport import Transport
from orion.schemas.physical_body import PhysicalBodyOutcomeV1

ACTIVE_HEARTBEAT_S = 1.0
IDLE_HEARTBEAT_S = 5.0  # orion/embodiment/physical_body_freshness.py LIVE_MAX_AGE_S depends on this
SNAPSHOT_EVERY_S = 0.2
BOOT_WAIT_S = 2.5        # Uno resets when the port opens; boot line follows
HELLO_RETRY_S = 1.0
ACK_TIMEOUT_S = 0.3
SETTLE_AFTER_TTL_S = 0.4
REOPEN_BACKOFF_S = 2.0
NETWORK_UP_WINDOW_S = 15.0
CLIENT_IDLE_S = 5.0
AUDIO_PROBE_EVERY_S = 5.0
CAMERA_FLIP_LOG_EVERY_S = 60.0  # at most one camera-flip log line per minute; the next line counts the rest
WITNESS_JOIN_S = 4.0     # shutdown waits this long for witness threads to enqueue their witness follow-up
# Outbox id suffix of the witness follow-up outcome (same action_id and status, its own row and ack).
WITNESS_EVENT_SUFFIX = "-witness"

# (witness_reason, motion_observed, witness dict) attached to a terminal outcome.
Witness = tuple[str, Optional[bool], dict]


def log(msg: str) -> None:
    print(f"body-runtime {msg}", flush=True)


@dataclass
class Pending:
    req: MotionRequest
    seq: int
    cmd_id: str
    session: str
    sent_mono: float
    ttl_s: float
    on_done: Optional[Callable[[dict], None]]
    acked: bool = False
    ack_mono: Optional[float] = None
    applied: Optional[tuple[int, int]] = None
    applied_wall: Optional[float] = None  # Pi wall clock when telemetry first showed it applied
    sent_wall: Optional[float] = None     # Pi wall clock when the motor line was written


class Runtime:
    def __init__(
        self, *, transport: Transport, store: BodyStore, publisher: BusPublisher, port: str,
        wall: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic,
        node: Optional[str] = None, require_durable_ack: bool = True,
        ack_listener: Optional[AckListener] = None,
        retina: Optional[RetinaLink] = None, proc_asound_root: Optional[str] = None,
    ) -> None:
        self.t = transport
        self.store = store
        self.pub = publisher
        self.wall = wall
        self.mono = mono
        self.tracker = BodyTracker(port=port, **({"node": node} if node else {}))
        self.pending: Optional[Pending] = None
        self.next_seq = 1
        self._open_at: Optional[float] = None
        self._next_open_try = 0.0
        self._next_hello = 0.0
        self._last_snap = -1e9
        self._last_pub = -1e9
        self._last_sig: Optional[tuple] = None
        self._last_bus_ok = -1e9
        self._last_ping = -1e9
        self._ctl: Optional[socket.socket] = None
        self._clients: dict[socket.socket, bytes] = {}
        self._client_since: dict[socket.socket, float] = {}
        self._next_prune = 0.0
        # Phase 4 durable ack. Off (ORION_BODY_REQUIRE_DURABLE_ACK=0): a row is done at PUBLISH.
        self.require_ack = require_durable_ack
        self.ack_listener = ack_listener
        self._prev_snap = None
        self._bus_up: Optional[bool] = None   # None until the first ping/publish result
        self._reconcile_due = False
        self.acks_received = 0
        self.rejects_received = 0
        # Phase 3 senses. retina None = camera not wired (no camera leaf, no witness
        # fields); proc_asound_root None = no audio leaf.
        self.retina = retina
        self.proc_asound_root = proc_asound_root
        self._audio_next = -1e9
        self._camera_log_next = -1e9
        self._camera_flips_unlogged = 0
        self._witness_threads: set[threading.Thread] = set()
        self._witness_lock = threading.Lock()

    # ------------------------------------------------------------------ link
    def _ensure_link(self) -> None:
        if self.tracker.link_open or self.mono() < self._next_open_try:
            return
        try:
            self.t.open()
        except OSError as exc:
            self._next_open_try = self.mono() + REOPEN_BACKOFF_S
            if self.tracker.link_error != str(exc):
                log(f"serial open failed: {exc}")
            self.tracker.on_link(False, self.wall(), error=str(exc))
            return
        self.tracker.on_link(True, self.wall())
        self.tracker.hello = None
        self._open_at = self.mono()
        self._next_hello = self.mono() + BOOT_WAIT_S
        log(f"serial opened port={self.tracker.port}")

    def _link_lost(self, why: str) -> None:
        log(f"serial lost: {why}")
        try:
            self.t.close()
        except OSError:
            pass
        self.tracker.on_link(False, self.wall(), error=why)
        self._next_open_try = self.mono() + REOPEN_BACKOFF_S
        if self.pending:
            self._finish("failed", f"serial_disconnect: {why}")

    def _send(self, data: bytes) -> bool:
        try:
            self.t.write(data)
            return True
        except OSError as exc:
            self._link_lost(f"write: {exc}")
            return False

    def _maybe_hello(self) -> None:
        tr = self.tracker
        if not tr.link_open or tr.link_ready or self.mono() < self._next_hello:
            return
        if tr.proto == 1:
            return  # legacy firmware: report it, never open a motion session
        self._next_hello = self.mono() + HELLO_RETRY_S
        self._send(format_hello())

    # ----------------------------------------------------------------- lines
    def _on_line(self, line: str) -> None:
        p = parse_line(line)
        now_w, now_m = self.wall(), self.mono()
        if isinstance(p, Telemetry):
            prev_session = self.tracker.hello.session if self.tracker.hello else None
            self.tracker.on_telemetry(p, now_w, now_m)
            if prev_session and p.proto == 2 and p.session != prev_session:
                log(f"uno session changed {prev_session} -> {p.session}")
                if self.pending:
                    # E_STOP also rotates the session; report the real cause.
                    if p.mode == "estop":
                        self._finish("stopped_by_safety", "uno reports estop (session rotated)")
                    else:
                        self._finish("failed", "uno_session_changed")
                self._next_hello = now_m  # re-open the new session promptly
            self._track_pending(p)
        elif isinstance(p, BootBanner):
            log(f"uno boot {p.version} proto={p.proto} session={p.session} reset={p.reset}")
            self.tracker.on_boot(p, now_w)
            if self.pending:
                self._finish("failed", "uno_rebooted")
            self._next_hello = now_m
        elif isinstance(p, HelloReply):
            self.tracker.on_hello(p)
            self.next_seq = p.last_seq + 1
            log(f"uno session open {p.session} fw={p.fw} fault={p.fault} estop={p.estop}")
        elif isinstance(p, MotorAck):
            pd = self.pending
            if pd and p.cmd_id == pd.cmd_id and p.seq == pd.seq:
                pd.acked = True
                pd.ack_mono = now_m
                self.tracker.last_ack_rtt_ms = round((now_m - pd.sent_mono) * 1000, 1)
                self._outcome(pd, "accepted", "uno ack")
        elif isinstance(p, MotorNak):
            pd = self.pending
            if pd and p.cmd_id == pd.cmd_id:
                self._finish("rejected", f"uno_nak:{p.reason}")
        elif isinstance(p, str) and p.startswith("err"):
            log(f"uno {p}")

    def _track_pending(self, t: Telemetry) -> None:
        pd = self.pending
        if pd is None or not pd.acked:
            return
        if t.mode == "estop":
            self._finish("stopped_by_safety", "uno reports estop")
        elif t.mode == "rc":
            self._finish("interrupted_manual_takeover", "rc sticks took over")
        elif t.mode == "pi" and t.seq == pd.seq and pd.applied is None:
            pd.applied = (t.left, t.right)
            pd.applied_wall = self.wall()
            self._outcome(pd, "applied", "uno telemetry shows command applied")

    # --------------------------------------------------------------- motion
    def gate_view(self, req: MotionRequest) -> GateView:
        tr = self.tracker
        t = tr.telemetry
        return GateView(
            link_ready=tr.link_open and tr.link_ready, proto=tr.proto,
            telemetry_age_s=tr.telemetry_age(self.mono()), uno_mode=t.mode if t else None,
            uno_fault=t.fault if t else 0, busy=self.pending is not None,
            network_up=self.network_up(), dedupe_known=self.store.dedupe_known(),
            prior_status=self.store.action_status(req.action_id),
        )

    def request_motion(self, req: MotionRequest, on_done: Optional[Callable[[dict], None]] = None) -> Admission:
        view = self.gate_view(req)
        adm = admit(req, view)
        if not adm.ok:
            log(f"motion refused action_id={req.action_id} source={req.source} reason={adm.reason}")
            if not adm.reason.startswith("duplicate_action_id"):
                # A duplicate must not publish under the original action_id:
                # it would shadow that action's own outcome for readers.
                self.store.record_action(req.action_id, req.source, "rejected")
                self._emit_outcome(req, None, "rejected", f"gate:{adm.reason}",
                                   witness=self._no_call_witness("gate_refused"))
            if on_done:
                on_done({"status": "rejected", "reason": f"gate:{adm.reason}", "action_id": req.action_id})
            return adm
        session = self.tracker.hello.session  # link_ready implies hello
        seq = self.next_seq
        self.next_seq += 1
        cmd_id = uuid.uuid4().hex[:12]
        self.store.record_action(req.action_id, req.source, "in_flight")
        self.pending = Pending(req=req, seq=seq, cmd_id=cmd_id, session=session, sent_mono=self.mono(),
                               ttl_s=req.ttl_ms / 1000.0, on_done=on_done, sent_wall=self.wall())
        self.tracker.active = ActiveCommand(req.source, req.action_id, req.who, req.correlation_id)
        log(f"motion send action_id={req.action_id} seq={seq} cmd={cmd_id} l={req.left} r={req.right} ttl={req.ttl_ms}")
        self._send(format_motor_v2(session, seq, cmd_id, req.left, req.right, req.ttl_ms))
        return adm

    def _pending_housekeeping(self) -> None:
        pd = self.pending
        if pd is None:
            return
        now = self.mono()
        if not pd.acked and now - pd.sent_mono > ACK_TIMEOUT_S:
            self._finish("failed", "no_ack_from_uno")
        elif now - pd.sent_mono > pd.ttl_s + SETTLE_AFTER_TTL_S:
            if pd.applied is not None:
                # No encoders on this car: "completed" means the Uno applied the
                # output and its TTL ran out. Motion itself is not observed.
                self._finish("completed", COMPLETED_NO_ENCODERS_REASON)
            else:
                self._finish("timeout", "uno acked but telemetry never showed the command applied")

    def _finish(self, status: str, reason: str) -> None:
        pd = self.pending
        if pd is None:
            return
        self.pending = None
        self.tracker.active = None
        if self.tracker.link_open:
            self._send(format_stop())
        self.store.record_action(pd.req.action_id, pd.req.source, status)
        self._terminal_outcome(pd, status, reason)
        log(f"motion {status} action_id={pd.req.action_id} reason={reason}")
        if pd.on_done:
            pd.on_done({"status": status, "reason": reason, "action_id": pd.req.action_id,
                        "seq": pd.seq, "cmd_id": pd.cmd_id,
                        "applied": list(pd.applied) if pd.applied else None})

    def _outcome(self, pd: Pending, status: str, reason: str) -> None:
        self._emit_outcome(pd.req, pd, status, reason)

    # --------------------------------------------------------------- witness
    def _no_call_witness(self, reason: str) -> Optional[Witness]:
        return None if self.retina is None else (reason, None, {})

    def _terminal_outcome(self, pd: Pending, status: str, reason: str) -> None:
        """Emit the terminal outcome, with the camera witness when the camera is wired.

        The terminal outcome is enqueued at once, before any witness call, so a power cut
        while Retina answers cannot lose the drive (Orion review 2 on PR #4763). It carries
        no witness fields (motion_observed and witness_reason NULL). The witness call (local
        HTTP to Retina, up to 2 s) then runs on a worker thread, never on the control loop,
        and its answer goes out as a second outcome for the same action_id and status with
        its own outbox id (pbo-<action_id>-<status>-witness). sql-writer folds it into the
        same row: same status and observed_at, so no second timeline entry."""
        if self.retina is None:
            self._outcome(pd, status, reason)
            return
        if status == "rejected":
            # The Uno refused it (or it never reached the Uno): nothing to witness.
            self._emit_outcome(pd.req, pd, status, reason, witness=("gate_refused", None, {}))
            return
        if not self.retina.policy_enabled():
            self._emit_outcome(pd.req, pd, status, reason, witness=("policy_off", None, {}))
            return
        ended = self.wall()
        self._emit_outcome(pd.req, pd, status, reason, observed_wall=ended)
        # applied_at is when telemetry showed the command applied; without it, the send
        # time (motion cannot start before the line is written).
        anchor = pd.applied_wall if pd.applied_wall is not None else (pd.sent_wall or ended)
        th = threading.Thread(target=self._witness_then_emit, name=f"witness-{pd.req.action_id}",
                              args=(pd, status, reason, anchor, ended,
                                    "applied_at" if pd.applied_wall is not None else "sent_at"),
                              daemon=True)
        with self._witness_lock:
            self._witness_threads.add(th)
        th.start()

    def _witness_then_emit(self, pd: Pending, status: str, reason: str, anchor: float, ended: float,
                           anchor_kind: str) -> None:
        witness: Witness = ("device_down", None, {"error": "witness thread did not finish"})
        try:
            answer = self.retina.witness(pd.req.action_id, anchor, ended)
            wr, mo, detail = interpret_witness(answer)
            detail = dict(detail, anchor=anchor_kind, anchor_at=anchor, ended_at=ended)
            witness = (wr, mo, detail)
        except Exception as exc:  # noqa: BLE001 - a witness failure must not lose the outcome
            witness = ("device_down", None, {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            try:
                # observed_at stays the drive's end (the same instant as the terminal outcome
                # already queued), not the time the witness answered.
                self._emit_outcome(pd.req, pd, status, reason, witness=witness, observed_wall=ended,
                                   event_suffix=WITNESS_EVENT_SUFFIX)
            except Exception as exc:  # noqa: BLE001
                log(f"witness outcome rejected ({exc!r}); emitting device_down")
                self._emit_outcome(pd.req, pd, status, reason, observed_wall=ended,
                                   witness=("device_down", None, {"error": f"witness invalid: {exc}"}),
                                   event_suffix=WITNESS_EVENT_SUFFIX)
            log(f"motion witness action_id={pd.req.action_id} reason={witness[0]} motion_observed={witness[1]}")
            with self._witness_lock:
                self._witness_threads.discard(threading.current_thread())

    def wait_witnesses(self, timeout: float = WITNESS_JOIN_S) -> bool:
        """Join witness threads (tests, shutdown). True when none is left."""
        deadline = time.monotonic() + timeout
        while True:
            with self._witness_lock:
                threads = list(self._witness_threads)
            if not threads:
                return True
            for th in threads:
                th.join(timeout=max(0.0, deadline - time.monotonic()))
            if time.monotonic() >= deadline:
                with self._witness_lock:
                    return not self._witness_threads

    def _refresh_senses(self) -> None:
        """Camera leaf from the cached Retina health (never blocks); audio leaf from
        /proc/asound at most every AUDIO_PROBE_EVERY_S."""
        tr = self.tracker
        now = _ts(self.wall())
        if self.retina is not None:
            leaf = senses.camera_leaf(self.retina.health(), self.retina.policy_enabled(), now=now)
            was = tr.camera.availability if tr.camera is not None else None
            if leaf.availability != was:
                # A log line per flip (PR #4797 review round 2, question 9): until issue #4799 writes a durable row,
                # this log is the only record of when the camera went dark and why. A camera flapping across the 2 s
                # observed/stale line would log every poll, so at most one line per CAMERA_FLIP_LOG_EVERY_S; the next
                # line says how many flips it did not log.
                self._camera_flips_unlogged += 1
                if self.mono() >= self._camera_log_next:
                    more = self._camera_flips_unlogged - 1
                    log(f"camera leaf {was or 'unset'} -> {leaf.availability}: {leaf.reason or '-'}"
                        + (f" ({more} earlier flips not logged)" if more else ""))
                    self._camera_flips_unlogged = 0
                    self._camera_log_next = self.mono() + CAMERA_FLIP_LOG_EVERY_S
            tr.camera = leaf
        if self.proc_asound_root is not None and self.mono() >= self._audio_next:
            self._audio_next = self.mono() + AUDIO_PROBE_EVERY_S
            tr.audio = senses.audio_leaf(self.proc_asound_root, now=now)

    def _emit_outcome(self, req: MotionRequest, pd: Optional[Pending], status: str, reason: str,
                      witness: Optional[Witness] = None, observed_wall: Optional[float] = None,
                      event_suffix: str = "") -> None:
        applied = pd.applied if pd else None
        if status in ("applied", "completed") and applied is None:
            status = "unknown"
        ev = [f"who:{req.who}", f"source:{req.source}"]
        if pd:
            ev += [f"uno_session:{pd.session}", f"seq:{pd.seq}"]
        out = PhysicalBodyOutcomeV1(
            action_id=req.action_id, command_id=pd.cmd_id if pd else None,
            correlation_id=req.correlation_id, status=status, reason=reason,
            applied_left=applied[0] if applied else None, applied_right=applied[1] if applied else None,
            observed_at=_ts(self.wall() if observed_wall is None else observed_wall),
            evidence_refs=ev,
            # Phase 4 typed copies of the evidence_refs strings. who is self-declared (issue #4511).
            # motion_observed comes only from the camera witness: the Uno ack is not motion.
            source=req.source, who=req.who,
            requested_left=req.left, requested_right=req.right, requested_ttl_ms=req.ttl_ms,
            uno_session=pd.session if pd else None, seq=pd.seq if pd else None,
            applied_at=_ts(pd.applied_wall) if pd and pd.applied_wall is not None and applied else None,
            **({} if witness is None else
               {"witness_reason": witness[0], "motion_observed": witness[1], "witness": witness[2]}),
        )
        event_id = f"pbo-{req.action_id}-{status}{event_suffix}"
        self.store.enqueue(event_id, OUTCOME_CHANNEL,
                           envelope_json(out, event_id=event_id, node=self.tracker.node,
                                         correlation_id=req.correlation_id),
                           needs_ack=self.require_ack, now=self.wall())

    # -------------------------------------------------------------- publish
    def network_up(self) -> bool:
        return self.mono() - self._last_bus_ok <= NETWORK_UP_WINDOW_S

    def _publish_cadence(self) -> None:
        now = self.mono()
        if now - self._last_snap < SNAPSHOT_EVERY_S:
            return
        self._last_snap = now
        tr = self.tracker
        tr.network_up = self.network_up()
        tr.outbox_unsent = self.store.unsent_count()
        tr.outbox_dropped = self.store.dropped_total()
        tr.durable_lag_s = self.durable_lag_s()
        # Durability health on the state channel (Orion review 3 on PR #4763): the same numbers
        # `cli status` prints. None when durable acks are off (not measured).
        tr.outbox_unacked = self.store.unacked_count() if self.require_ack else None
        tr.acks_received = self.acks_received if self.require_ack else None
        tr.rejects_received = self.rejects_received if self.require_ack else None
        self._refresh_senses()
        snap = tr.snapshot(self.wall(), now)
        prev, self._prev_snap = self._prev_snap, snap
        events = change_events(prev, snap) if prev is not None else []
        sig = signature(snap)
        changed = sig != self._last_sig or bool(events)
        every = IDLE_HEARTBEAT_S if snap.control_mode == "SAFE_IDLE" else ACTIVE_HEARTBEAT_S
        if not changed and now - self._last_pub < every:
            return
        if changed:
            log(f"state {snap.control_mode}/{snap.command_owner} uno={snap.uno.availability} "
                f"serial={snap.serial.availability} ready={(snap.serial.value or {}).get('ready')}")
        self._last_sig = sig
        self._last_pub = now
        if changed and events:
            snap = with_change(snap, events)
            log(f"change {snap.change_kind} {snap.change_from} -> {snap.change_to} event_id={snap.event_id}")
        # Only change rows sql-writer stores (change_kind set) wait for a durable ack. Other
        # changes (e.g. a new active_action_id) are publish-only, like heartbeats.
        self.store.enqueue(snap.event_id, STATE_CHANNEL,
                           envelope_json(snap, event_id=snap.event_id, node=tr.node,
                                         correlation_id=snap.correlation_id),
                           droppable=not changed,
                           needs_ack=self.require_ack and snap.change_kind is not None,
                           now=self.wall())

    def durable_lag_s(self) -> Optional[float]:
        """Age of the oldest row still waiting for a durable ack (0.0 when none). None when off."""
        if not self.require_ack:
            return None
        oldest = self.store.oldest_unacked_created_at()
        return 0.0 if oldest is None else round(max(0.0, self.wall() - oldest), 1)

    def on_stored_ack(self, ack: dict) -> int:
        """sql-writer's PhysicalBodyStoredV1 payload: mark the named rows done (rejects too).

        Called on the ack-listener thread. Only touches the store (its own lock)."""
        ids = list(ack.get("event_ids") or [])
        rejected = ack.get("rejected") or {}
        for eid, why in rejected.items():
            log(f"durable ack REJECTED event_id={eid} reason={why}")
            self.rejects_received += 1
        n = self.store.mark_acked(ids + [e for e in rejected if e not in ids], now=self.wall())
        self.acks_received += 1
        return n

    def _note_bus(self, up: bool) -> None:
        if up and self._bus_up is not True and self.require_ack:
            # Reconnect (or first contact after start): every unacked row goes out once, now,
            # so a missed ack heals in one round trip instead of one backoff per row.
            self._reconcile_due = True
        self._bus_up = up

    def _send_row(self, row) -> bool:
        if not self.pub.publish(row.channel, row.body):
            self._note_bus(False)
            return False
        self._last_bus_ok = self.mono()
        self._note_bus(True)
        self.store.mark_sent(row.rowid, now=self.wall())
        return True

    def pump_once(self) -> int:
        """Publish waiting outbox rows oldest first, then republish unacked rows that are due.
        Returns rows handled."""
        if not self.pub.enabled:
            return 0
        started = self.wall()
        if self.mono() - self._last_ping > 5.0:
            self._last_ping = self.mono()
            up = self.pub.ping()
            if up:
                self._last_bus_ok = self.mono()
            self._note_bus(up)
        handled = 0
        for row in self.store.pending(50):
            if row.droppable and self.wall() - row.created_at > HEARTBEAT_MAX_AGE_S:
                self.store.drop_stale_heartbeat(row.rowid)
                handled += 1
                continue
            if not self._send_row(row):
                return handled
            handled += 1
        if not self.require_ack:
            return handled
        if self._reconcile_due:
            self._reconcile_due = False
            after, sent = 0, 0
            while True:
                batch = self.store.unacked_sent(after_id=after, limit=200, sent_before=started)
                if not batch:
                    break
                for row in batch:
                    after = row.rowid
                    if not self._send_row(row):
                        self._reconcile_due = True  # bus dropped mid-way: finish on the next reconnect
                        return handled
                    handled += 1
                    sent += 1
            if sent:
                log(f"outbox reconcile: republished {sent} unacked rows after bus reconnect")
            return handled
        for row in self.store.due_republish(now=self.wall(), limit=50):
            if not self._send_row(row):
                return handled
            handled += 1
        return handled

    # -------------------------------------------------------------- control
    def open_control_socket(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(path)
        os.chmod(path, 0o600)
        s.listen(4)
        s.setblocking(False)
        self._ctl = s
        log(f"control socket {path}")

    def _serve_control(self) -> None:
        if self._ctl is None:
            return
        try:
            while True:
                c, _ = self._ctl.accept()
                c.setblocking(False)
                self._clients[c] = b""
                self._client_since[c] = self.mono()
        except BlockingIOError:
            pass
        for c in list(self._clients):
            if self.mono() - self._client_since.get(c, self.mono()) > CLIENT_IDLE_S:
                self._drop_client(c)
                continue
            try:
                chunk = c.recv(4096)
            except BlockingIOError:
                continue
            except OSError:
                self._drop_client(c)
                continue
            if not chunk:
                self._drop_client(c)
                continue
            buf = self._clients.get(c, b"") + chunk
            if b"\n" not in buf:
                self._clients[c] = buf[:8192]
                continue
            line = buf.split(b"\n", 1)[0]
            self._clients[c] = b""
            self._handle_request(c, line)

    def _drop_client(self, c: socket.socket) -> None:
        self._clients.pop(c, None)
        self._client_since.pop(c, None)
        try:
            c.close()
        except OSError:
            pass

    def _reply(self, c: socket.socket, obj: dict) -> None:
        try:
            c.settimeout(1.0)
            c.sendall((json.dumps(obj, sort_keys=True) + "\n").encode())
        except OSError:
            pass
        self._drop_client(c)

    def _handle_request(self, c: socket.socket, line: bytes) -> None:
        try:
            msg = json.loads(line)
        except ValueError:
            self._reply(c, {"status": "rejected", "reason": "bad_json"})
            return
        if not isinstance(msg, dict):
            self._reply(c, {"status": "rejected", "reason": "bad_json"})
            return
        op = msg.get("op")
        if op == "status":
            snap = self.tracker.snapshot(self.wall(), self.mono())
            self._reply(c, {"status": "ok", "state": snap.model_dump(mode="json"),
                            "outbox_unsent": self.store.unsent_count(), "bus_up": self.network_up(),
                            # Phase 4: rows still waiting for sql-writer's durable ack, and the
                            # age of the oldest. With no bus URL the lag grows (issue #4695).
                            "require_durable_ack": self.require_ack,
                            "outbox_unacked": self.store.unacked_count(),
                            "durable_lag_s": self.durable_lag_s(),
                            "acks_received": self.acks_received,
                            "rejects_received": self.rejects_received})
            return
        if op != "nudge":
            self._reply(c, {"status": "rejected", "reason": "unknown_op"})
            return
        try:
            req = MotionRequest(
                source="attended_operator",
                action_id=str(msg.get("action_id") or f"attended-{uuid.uuid4().hex}"),
                left=int(msg["left"]), right=int(msg["right"]), ttl_ms=int(msg["ttl_ms"]),
                correlation_id=str(msg.get("correlation_id") or uuid.uuid4()),
                who=str(msg.get("who") or "unknown"), i_am_present=msg.get("i_am_present") is True,
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            self._reply(c, {"status": "rejected", "reason": "bad_request"})
            return
        # Client gets its reply when the command reaches a terminal outcome.
        self._clients.pop(c, None)
        self._client_since.pop(c, None)
        # A client that disconnects mid-drive does not stop it early; the
        # command TTL (<= 1 s) bounds it either way.
        self.request_motion(req, on_done=lambda res: self._reply(c, res))

    # ----------------------------------------------------------------- loop
    def step(self, read_timeout: float = 0.05) -> None:
        self._ensure_link()
        if self.tracker.link_open:
            try:
                lines = self.t.read_lines(read_timeout)
            except OSError as exc:
                self._link_lost(str(exc))
                lines = []
            for line in lines:
                self._on_line(line)
            self._maybe_hello()
        elif read_timeout > 0:
            time.sleep(min(read_timeout, 0.05))
        self._pending_housekeeping()
        self._serve_control()
        self._publish_cadence()

    def run_forever(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()

        def pump() -> None:
            while not stop.is_set():
                n = self.pump_once()
                stop.wait(0.1 if n else 0.5)

        th = threading.Thread(target=pump, name="outbox-pump", daemon=True)
        th.start()
        ack_th = self.ack_listener.start(stop) if (self.ack_listener and self.require_ack) else None
        if self.retina is not None:
            self.retina.start(stop)
        log(f"run bus={'on' if self.pub.enabled else 'OFF (ORION_BUS_URL empty)'} node={self.tracker.node} "
            f"durable_ack={'on' if self.require_ack else 'off'}")
        try:
            while not stop.is_set():
                try:
                    self.step()
                except Exception as exc:  # noqa: BLE001 - one bad step must not end the body loop
                    log(f"step error (loop continues): {exc!r}")
                    if self.pending:
                        self._finish("failed", f"runtime_error: {type(exc).__name__}")
                    stop.wait(0.2)
                if self.mono() >= self._next_prune:
                    self._next_prune = self.mono() + 3600
                    self.store.prune()
        finally:
            self.shutdown()
            th.join(timeout=2.0)
            if ack_th is not None:
                ack_th.join(timeout=2.0)

    def shutdown(self) -> None:
        """Clean exit (docker stop / SIGTERM): fail any in-flight command,
        tell the Uno to stop, release the port. Never leaves motion running."""
        if self.pending:
            self._finish("failed", "runtime_shutdown")
        elif self.tracker.link_open:
            self._send(format_stop())
        if not self.wait_witnesses(WITNESS_JOIN_S):
            log("shutdown: a witness thread is still running; its outcome may be lost")
        try:
            self.t.close()
        except OSError:
            pass
        self.tracker.on_link(False, self.wall(), error="runtime shutdown")
        log("shutdown: stop sent, port closed")
