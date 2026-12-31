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

5. Phase 6: Orion may ask for one bounded move, only inside a session Juniper
   arms at the car (control-socket op "arm"). Requests arrive on the bus
   (orion:physical_body:action_request); the listener thread only queues them
   and this loop decides: admission (request age, lease, RC freshness, gap,
   effort), then the same gate. RC drives inside an armed session are stored
   as demonstrations. Lease and demonstration facts live in app/session.py.

7. Free roam (spec 2026-12-25): inside a roam window Juniper opens from the Hub
   panel, the roam driver (app/roam.py) sends a motor line about four times a
   second from the camera reflex. This file only wires it in: the listeners,
   one tick per step, and the serial facts it needs. The single-command path
   above is unchanged for a session armed at the car.

Nothing here retries motion. A lost link fails the in-flight command; the
firmware session check refuses anything formed before a reboot anyway.
"""

from __future__ import annotations
from orion.schemas.physical_body import COMPLETED_NO_ENCODERS_REASON

import json
import os
import queue
import socket
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import timezone
from typing import Callable, Optional

from pydantic import ValidationError

from app import senses
from app.body_state import ActiveCommand, BodyTracker, _ts, change_events, signature, with_change
from app.bus import (
    OUTCOME_CHANNEL, STATE_CHANNEL, AckListener, BusPublisher, RequestListener, decode_action_request,
    envelope_json,
)
from app.motion_gate import TELEMETRY_FRESH_S, Admission, GateView, MotionRequest, admit
from app.motion_table import command_for
from app.retina_link import PIN_TIMEOUT_S, RetinaLink, interpret_witness
from app.roam import OPERATOR_REQUEST_CHANNEL, ROAM_REQUEST_CHANNEL, RoamConfig, RoamDriver
from app.session import (
    DEFAULT_MINUTES, DEFAULT_MOVES, DEMO_QUIET_S, ENDED_BY_OPERATOR, LABEL_TTL_S, MIN_GAP_S, RC_DEMO_REASON,
    RC_PROOF_WINDOW_S, REQUEST_MAX_AGE_S, TAKEOVER_WINDOW_S, WINDOW_MIN_GAP_S, Demo, Lease, SessionConfig,
    clean_who, ended_refusal_word, new_lease,
)
from app.serial_protocol import (
    MAX_TTL_MS, MIN_TTL_MS, BootBanner, HelloReply, MotorAck, MotorNak, Senses, Telemetry, format_hello,
    format_motor_v2, format_stop, parse_line, speed_cap_for,
)
from app.store import HEARTBEAT_MAX_AGE_S, BodyStore
from app.transport import Transport
from orion.grammar.body_act_build import build_traverse_acts
from orion.schemas.physical_body import (
    ADMISSION_REASON_PREFIX, PhysicalBodyActionRequestV1, PhysicalBodyOutcomeV1, PhysicalBodyStateV1,
    valid_human_label,
)

BODY_ID = "orion-body"
# Orion move requests waiting for the control loop. The verb sends one at a time; more than this is a flood.
REQUEST_QUEUE_MAX = 16
ACTIVE_HEARTBEAT_S = 1.0
IDLE_HEARTBEAT_S = 5.0  # orion/embodiment/physical_body_freshness.py LIVE_MAX_AGE_S depends on this
SNAPSHOT_EVERY_S = 0.2
BOOT_WAIT_S = 2.5        # Uno resets when the port opens; boot line follows
HELLO_RETRY_S = 1.0
ACK_TIMEOUT_S = 0.3
SETTLE_AFTER_TTL_S = 0.4
# A jog longer than one motor line: the next line is written this long before the one running ends.
JOG_RESEND_LEAD_S = 0.35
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
    # Phase 6. acts_due: both traverse acts ride the next outcome row (the first one) of an admitted Orion
    # move. session_id: the lease that was armed when this command was sent. human_label: the label
    # Juniper set for this nudge (never set on an Orion move).
    acts_due: bool = False
    session_id: Optional[str] = None
    human_label: Optional[str] = None
    label_by: Optional[str] = None
    # A jog from the Hub panel (free roam spec): the motor line is written again, with a new seq and no
    # stop between, until hold_until. resends counts those extra lines.
    hold_until: Optional[float] = None
    resends: int = 0


class Runtime:
    def __init__(
        self, *, transport: Transport, store: BodyStore, publisher: BusPublisher, port: str,
        wall: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic,
        node: Optional[str] = None, require_durable_ack: bool = True,
        ack_listener: Optional[AckListener] = None,
        retina: Optional[RetinaLink] = None, proc_asound_root: Optional[str] = None,
        session_config: Optional[SessionConfig] = None,
        request_listener: Optional[RequestListener] = None,
        roam_config: Optional[RoamConfig] = None,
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
        self._pin_threads: dict[str, threading.Thread] = {}
        # Phase 6 session lease, RC demonstrations and Orion requests (app/session.py).
        self.cfg = session_config or SessionConfig()
        self.request_listener = request_listener
        self.lease: Optional[Lease] = None
        self.demo: Optional[Demo] = None
        self._label: Optional[tuple[str, str]] = None      # (human_label, label_by) for the next drive or nudge
        self._label_set_mono: float = 0.0                  # when it was set; read it through _pending_label()
        self._orion_last_end_mono: Optional[float] = None  # when the last Orion move reached its terminal outcome
        self._requests: queue.Queue = queue.Queue(maxsize=REQUEST_QUEUE_MAX)
        self.requests_dropped = 0
        self.requests_bad = 0
        # Free roam (app/roam.py): the window lease ops, the roam loop, its requests and its status lines.
        self.roam = RoamDriver(self, roam_config)
        self.roam_listeners: list[RequestListener] = []
        # The newest reading of the car's own sensors (firmware v2.2), and when it arrived.
        self.senses: Optional[Senses] = None
        self._senses_mono = 0.0
        self._restore_session()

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
        # Phase 6: the lease ends with the real cause before the in-flight command fails below, so an Orion
        # move lost to a pulled cable reads link_lost, not trouble:failed.
        self.end_session("link_lost")
        if self.demo is not None:
            log(f"rc demonstration lost the link: {why}")
            self._close_demo("failed", "serial_disconnect")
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
            # Phase 6: lease and demonstration facts first, so a takeover ends the session with rc_takeover
            # before the interrupted command is finished below.
            self._session_on_telemetry(p, now_w, now_m)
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
            self.roam.on_telemetry(p)  # mode=rc, estop or a fault ends a roam
        elif isinstance(p, Senses):
            self.senses, self._senses_mono = p, now_m
            self.roam.on_senses(p)
        elif p is None and line.startswith("s dist="):
            self.roam.on_damaged_senses()
        elif isinstance(p, BootBanner):
            log(f"uno boot {p.version} proto={p.proto} session={p.session} reset={p.reset}")
            self.tracker.on_boot(p, now_w)
            self.end_session("uno_session_changed")
            if self.demo is not None:
                self._close_demo("failed", "uno_rebooted")
            if self.pending:
                self._finish("failed", "uno_rebooted")
            self._next_hello = now_m
        elif isinstance(p, HelloReply):
            self.tracker.on_hello(p)
            self.next_seq = p.last_seq + 1
            log(f"uno session open {p.session} fw={p.fw} fault={p.fault} estop={p.estop}")
        elif isinstance(p, MotorAck):
            pd = self.pending
            if self.roam.on_ack(p):
                pass
            elif pd and p.cmd_id == pd.cmd_id and p.seq == pd.seq:
                pd.acked = True
                pd.ack_mono = now_m
                self.tracker.last_ack_rtt_ms = round((now_m - pd.sent_mono) * 1000, 1)
                if pd.resends == 0:
                    self._outcome(pd, "accepted", "uno ack")
        elif isinstance(p, MotorNak):
            pd = self.pending
            if self.roam.on_nak(p):
                pass
            elif pd and p.cmd_id == pd.cmd_id:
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
            if pd.req.source == "orion":
                # Keep this move's before frame in Retina past the 3 s ring (spec 6.4). Best effort.
                self._pin(pd.req.action_id, pd.applied_wall, "orion", pd.req.ttl_ms)

    # --------------------------------------------------------------- motion
    def speed_cap(self) -> int:
        """The speed cap of the firmware on the car, from the hello reply: 255 on v2.1, 120 on v2.0 or
        before a hello. Nothing above it is ever written to the port."""
        return speed_cap_for(self.tracker.hello.fw if self.tracker.hello else None)

    def senses_view(self) -> Optional[dict]:
        """The newest reading of the car's own sensors with its age in seconds, or None before the first."""
        s = self.senses
        return None if s is None else dict(asdict(s), age_s=round(self.mono() - self._senses_mono, 2))

    def gate_view(self, req: MotionRequest) -> GateView:
        tr = self.tracker
        t = tr.telemetry
        return GateView(
            link_ready=tr.link_open and tr.link_ready, proto=tr.proto,
            telemetry_age_s=tr.telemetry_age(self.mono()), uno_mode=t.mode if t else None,
            # A running roam owns the motors: a single move or a jog waits for it to end.
            uno_fault=t.fault if t else 0, busy=self.pending is not None or self.roam.active,
            prior_status=self.store.action_status(req.action_id),
            orion_lease_live=self._lease_live_for(req.orion_lease_id),
            window_live=self.roam.window() is not None, speed_cap=self.speed_cap(),
        )

    def _lease_live_for(self, lease_id: Optional[str]) -> bool:
        ls = self.lease
        return bool(lease_id and ls is not None and ls.status == "live" and ls.lease_id == lease_id)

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
        pd, ls = self.pending, self.lease
        if ls is not None and ls.armed:
            pd.session_id = ls.lease_id
        if req.source == "orion":
            # admit() passed, so ls is the live lease this request names. The move is spent now: it is on
            # its way to the Uno. Both traverse acts ride its first outcome row (spec 6.3 "Acts").
            ls.moves_used += 1
            pd.acts_due = True
            self._sync_session()
            log(f"motion admitted action_id={req.action_id} lease={ls.lease_id} "
                f"move={ls.moves_used}/{ls.moves_max} correlation_id={req.correlation_id}")
        elif ls is not None and ls.armed and self._pending_label() is not None:
            # Juniper's label is for the next RC drive or nudge only (spec 6.4). A refused nudge keeps it.
            pd.human_label, pd.label_by = self._label
            self._label = None
        if req.total_ms is not None and req.total_ms > req.ttl_ms:
            pd.hold_until = pd.sent_mono + req.total_ms / 1000.0
        log(f"motion send action_id={req.action_id} seq={seq} cmd={cmd_id} l={req.left} r={req.right} ttl={req.ttl_ms}"
            + (f" total_ms={req.total_ms}" if req.total_ms else ""))
        self._send(format_motor_v2(session, seq, cmd_id, req.left, req.right, req.ttl_ms, max_speed=self.speed_cap()))
        return adm

    def _pending_housekeeping(self) -> None:
        pd = self.pending
        if pd is None:
            return
        now = self.mono()
        if (pd.hold_until is not None and pd.acked and pd.applied is not None
                and pd.hold_until - now >= MIN_TTL_MS / 1000.0
                and pd.hold_until > pd.sent_mono + pd.ttl_s + 0.05     # the line running does not reach the end
                and now - pd.sent_mono >= pd.ttl_s - JOG_RESEND_LEAD_S):
            # A jog still has time to run: write the line again before the running one ends. A new seq,
            # the same cmd_id, no stop between, so the wheels keep turning. Its ack is awaited like the first.
            ttl_ms = int(min(MAX_TTL_MS, round((pd.hold_until - now) * 1000)))
            pd.seq, self.next_seq = self.next_seq, self.next_seq + 1
            pd.sent_mono, pd.ttl_s, pd.acked, pd.resends = now, ttl_ms / 1000.0, False, pd.resends + 1
            self._send(format_motor_v2(pd.session, pd.seq, pd.cmd_id, pd.req.left, pd.req.right, ttl_ms,
                                       max_speed=self.speed_cap()))
            return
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
        if pd.req.source == "orion":
            self._orion_last_end_mono = self.mono()
            self._after_orion_move(status)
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
        ended = self.wall()
        # applied_at is when telemetry showed the command applied; without it, the send
        # time (motion cannot start before the line is written).
        anchor = pd.applied_wall if pd.applied_wall is not None else (pd.sent_wall or ended)
        self._emit_terminal(pd.req.action_id, status,
                            lambda **kw: self._emit_outcome(pd.req, pd, status, reason, **kw),
                            anchor=anchor, ended=ended,
                            anchor_kind="applied_at" if pd.applied_wall is not None else "sent_at")

    def _emit_terminal(self, action_id: str, status: str, emit: Callable[..., None], *, anchor: float,
                       ended: float, anchor_kind: str) -> None:
        """One terminal outcome through emit(witness=, observed_wall=, event_suffix=), then its camera
        witness as a follow-up. Shared by a drive (emit = _emit_outcome) and an RC demonstration
        (emit = _emit_demo)."""
        if self.retina is None:
            emit(observed_wall=ended)
            return
        if status == "rejected":
            # The Uno refused it (or it never reached the Uno): nothing to witness.
            self._forget_pin(action_id)
            emit(witness=("gate_refused", None, {}), observed_wall=ended)
            return
        if not self.retina.policy_enabled():
            self._forget_pin(action_id)
            emit(witness=("policy_off", None, {}), observed_wall=ended)
            return
        emit(observed_wall=ended)
        th = threading.Thread(target=self._witness_then_emit, name=f"witness-{action_id}",
                              args=(action_id, emit, anchor, ended, anchor_kind), daemon=True)
        with self._witness_lock:
            self._witness_threads.add(th)
        th.start()

    def _witness_then_emit(self, action_id: str, emit: Callable[..., None], anchor: float, ended: float,
                           anchor_kind: str) -> None:
        witness: Witness = ("device_down", None, {"error": "witness thread did not finish"})
        try:
            # This action's pin call (if one is still running) lands first, so Retina holds the pinned
            # before frame when the witness asks for it.
            pin_th = self._forget_pin(action_id)
            if pin_th is not None:
                pin_th.join(timeout=PIN_TIMEOUT_S + 0.5)
            answer = self.retina.witness(action_id, anchor, ended)
            wr, mo, detail = interpret_witness(answer)
            detail = dict(detail, anchor=anchor_kind, anchor_at=anchor, ended_at=ended)
            witness = (wr, mo, detail)
        except Exception as exc:  # noqa: BLE001 - a witness failure must not lose the outcome
            witness = ("device_down", None, {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            try:
                # observed_at stays the drive's end (the same instant as the terminal outcome
                # already queued), not the time the witness answered.
                emit(witness=witness, observed_wall=ended, event_suffix=WITNESS_EVENT_SUFFIX)
            except Exception as exc:  # noqa: BLE001
                log(f"witness outcome rejected ({exc!r}); emitting device_down")
                emit(observed_wall=ended, witness=("device_down", None, {"error": f"witness invalid: {exc}"}),
                     event_suffix=WITNESS_EVENT_SUFFIX)
            log(f"motion witness action_id={action_id} reason={witness[0]} motion_observed={witness[1]}")
            with self._witness_lock:
                self._witness_threads.discard(threading.current_thread())

    def _forget_pin(self, action_id: str) -> Optional[threading.Thread]:
        with self._witness_lock:
            return self._pin_threads.pop(action_id, None)

    def _pin(self, action_id: str, at: float, kind: str, duration_ms: Optional[int]) -> None:
        """Ask Retina to keep this action's before frame past the ring (POST /witness/pin, spec 6.4).
        Local HTTP on a worker thread: best effort, never on the control loop. A pin that fails only
        means the witness falls back to the ring."""
        if self.retina is None or not self.retina.policy_enabled():
            return

        def work() -> None:
            try:
                if not self.retina.pin(action_id, at, kind, duration_ms):
                    log(f"witness pin not kept action_id={action_id} kind={kind}: {self.retina.last_pin_error}")
            finally:
                with self._witness_lock:
                    self._witness_threads.discard(threading.current_thread())

        th = threading.Thread(target=work, name=f"pin-{action_id}", daemon=True)
        with self._witness_lock:
            self._witness_threads.add(th)
            self._pin_threads[action_id] = th
        th.start()

    def wait_witnesses(self, timeout: float = WITNESS_JOIN_S) -> bool:
        """Join witness and pin threads (tests, shutdown). True when none is left."""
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
                      event_suffix: str = "", retry_after_s: Optional[float] = None) -> None:
        applied = pd.applied if pd else None
        if status in ("applied", "completed") and applied is None:
            status = "unknown"
        ev = [f"who:{req.who}", f"source:{req.source}"]
        if pd:
            ev += [f"uno_session:{pd.session}", f"seq:{pd.seq}"]
        if req.via_window:
            # A jog from the Hub panel: nobody at the car, the open roam window allowed it.
            ev.append("via:roam_window")
        extra: dict = {}
        if req.source == "orion":
            # Phase 6: Orion's reason and the lease id ride every outcome row of the action.
            extra.update(why=req.why, orion_session_id=req.orion_lease_id)
        acts = None
        if pd is not None:
            if pd.session_id and not extra.get("orion_session_id"):
                extra["orion_session_id"] = pd.session_id  # a nudge inside an armed session
            if pd.human_label:
                extra.update(human_label=pd.human_label, label_by=pd.label_by)
            if pd.acts_due:
                # Both traverse acts, on the first outcome row only. sql-writer opens them in the
                # transaction that stores this row, so there is no grammar row without its action row.
                acts = build_traverse_acts(req.action_id)
                extra["traverse_acts"] = acts
        if retry_after_s is not None:
            extra["retry_after_s"] = retry_after_s
        out = PhysicalBodyOutcomeV1(
            action_id=req.action_id, command_id=pd.cmd_id if pd else None,
            correlation_id=req.correlation_id, status=status, reason=reason,
            applied_left=applied[0] if applied else None, applied_right=applied[1] if applied else None,
            observed_at=_ts(self.wall() if observed_wall is None else observed_wall),
            evidence_refs=ev,
            # Phase 4 typed copies of the evidence_refs strings. who is self-declared (issue #4511).
            # motion_observed comes only from the camera witness: the Uno ack is not motion.
            source=req.source, who=req.who,
            # A jog's requested length is its whole length, not the length of one motor line.
            requested_left=req.left, requested_right=req.right, requested_ttl_ms=req.total_ms or req.ttl_ms,
            uno_session=pd.session if pd else None, seq=pd.seq if pd else None,
            applied_at=_ts(pd.applied_wall) if pd and pd.applied_wall is not None and applied else None,
            **({} if witness is None else
               {"witness_reason": witness[0], "motion_observed": witness[1], "witness": witness[2]}),
            **extra,
        )
        self._enqueue_outcome(out, event_suffix)
        if acts is not None:
            pd.acts_due = False

    def _enqueue_outcome(self, out: PhysicalBodyOutcomeV1, event_suffix: str = "") -> None:
        event_id = f"pbo-{out.action_id}-{out.status}{event_suffix}"
        self.store.enqueue(event_id, OUTCOME_CHANNEL,
                           envelope_json(out, event_id=event_id, node=self.tracker.node,
                                         correlation_id=out.correlation_id),
                           needs_ack=self.require_ack, now=self.wall())

    # -------------------------------------------------------------- session
    def _sync_session(self) -> None:
        """Put the lease on the state tracker and in the SQLite store. Called after every lease change."""
        ls = self.lease
        self.tracker.orion_session = ls.model() if ls is not None else None
        if ls is not None:
            self.store.save_lease(**ls.row())

    def _restore_session(self) -> None:
        """A restart ends any lease the store still holds open (spec 6.1). The facts the lease needs (RC
        freshness, the gaps, the Uno session check) died with the old process. A blank store holds none."""
        for row in self.store.open_leases():
            ls = Lease.from_row(row)
            prev = ls.status
            ls.status, ls.ended_reason, ls.ended_wall = "ended", "runtime_restart", self.wall()
            self.lease = ls
            self._sync_session()
            log(f"session ended lease={ls.lease_id} reason=runtime_restart (was {prev} before the restart)")
            self._publish_session_ended(ls, prev)
        self.roam.close_cut_roam()

    def arm_session(self, *, who: object, minutes: int, moves: int, i_am_present: bool) -> dict:
        """Control-socket op "arm": mint a lease in pending_rc_proof. It goes live only on the RC proof."""
        def no(reason: str) -> dict:
            log(f"session arm refused who={clean_who(who)} reason={reason}")
            return {"status": "rejected", "reason": reason}

        if not self.cfg.enabled:
            return no("orion_command_disabled")
        if i_am_present is not True:
            return no("operator_not_present")
        if self.lease is not None and self.lease.armed:
            return no("session_already_armed")
        if self.pending is not None:
            # A command still in flight would be judged against the new lease when it ends.
            return no("command_in_flight")
        if self.demo is not None:
            # An RC drive opened under an older lease is still running (sticks held). Its row belongs to
            # that lease; the new lease's proof wiggle must open its own arm_proof row.
            return no("rc_sticks_in_use")
        if not 1 <= minutes <= self.cfg.max_minutes:
            return no("minutes_out_of_range")
        if not 1 <= moves <= self.cfg.max_moves:
            return no("moves_out_of_range")
        tr = self.tracker
        if not (tr.link_open and tr.link_ready and tr.hello is not None):
            return no("link_not_ready")
        t, age = tr.telemetry, tr.telemetry_age(self.mono())
        if t is None or age is None or age > TELEMETRY_FRESH_S:
            return no("telemetry_stale")
        if t.mode == "estop" or t.estop == "latched":
            return no("estop_latched")
        ls = new_lease(str(who), minutes=minutes, moves=moves, uno_session=tr.hello.session,
                       wall=self.wall(), mono=self.mono())
        self.lease = ls
        self._label = None
        self._sync_session()
        log(f"session armed lease={ls.lease_id} who={ls.who} minutes={minutes} moves={moves} "
            f"uno_session={ls.uno_session}: waiting {RC_PROOF_WINDOW_S:.0f}s for the RC proof")
        return {"status": "ok", "lease_id": ls.lease_id, "rc_proof_window_s": RC_PROOF_WINDOW_S,
                "session": ls.model().model_dump(mode="json"),
                "next": "move the RC sticks once, then let go"}

    def end_session(self, reason: str) -> bool:
        """End the lease (pending or live) with one reason. False when there is nothing to end. An ended
        lease is never touched again, so the first reason stands and the lease never revives."""
        ls = self.lease
        if ls is None or not ls.armed:
            return False
        prev = ls.status
        ls.status, ls.ended_reason, ls.ended_wall = "ended", reason, self.wall()
        self._label = None
        self._sync_session()
        log(f"session ended lease={ls.lease_id} reason={reason} moves={ls.moves_used}/{ls.moves_max}")
        self._publish_session_ended(ls, prev)
        self.roam.on_lease_ended(reason)  # a roam does not outlive its window
        return True

    def _publish_session_ended(self, ls: Lease, prev_status: str) -> None:
        """ONE state row with change_kind=session_ended, its own row (never merged into another change
        kind), so sql-writer always stores an embodied_body_event for the end. It waits for a durable ack."""
        try:
            data = self.tracker.snapshot(self.wall(), self.mono()).model_dump()
            data.update(change_kind="session_ended", change_from=prev_status, change_to=ls.ended_reason,
                        change_detail={"lease_id": ls.lease_id, "who": ls.who, "moves_used": ls.moves_used,
                                       "moves_max": ls.moves_max})
            row = PhysicalBodyStateV1.model_validate(data)
            self.store.enqueue(row.event_id, STATE_CHANNEL,
                               envelope_json(row, event_id=row.event_id, node=self.tracker.node,
                                             correlation_id=row.correlation_id),
                               needs_ack=self.require_ack, now=self.wall())
        except Exception as exc:  # noqa: BLE001 - the lease is ended either way; say the row is missing
            log(f"session_ended row NOT queued lease={ls.lease_id} reason={ls.ended_reason}: {exc!r}")

    def set_label(self, label: object, who: object) -> dict:
        """Control-socket op "label": Juniper's label for the next RC drive or nudge in this session."""
        ls = self.lease
        if ls is None or not ls.armed:
            return {"status": "rejected", "reason": "no_session"}
        if not isinstance(label, str) or not valid_human_label(label):
            return {"status": "rejected", "reason": "bad_label"}
        by = clean_who(who) if who else ls.who
        self._label, self._label_set_mono = (label, by), self.mono()
        log(f"session label set label={label} by={by} (for the next RC drive or nudge only, "
            f"dropped if unused after {LABEL_TTL_S:.0f}s)")
        return {"status": "ok", "label": label, "label_by": by, "applies_to": "next RC drive or nudge",
                "expires_in_s": LABEL_TTL_S}

    def _pending_label(self) -> Optional[tuple[str, str]]:
        """The label still waiting, or None. One not used within LABEL_TTL_S is dropped here and logged."""
        if self._label is None:
            return None
        if self.mono() - self._label_set_mono > LABEL_TTL_S:
            log(f"session label expired unused label={self._label[0]} by={self._label[1]} "
                f"after {LABEL_TTL_S:.0f}s: the next drive is unlabeled")
            self._label = None
        return self._label

    def _session_on_telemetry(self, t: Telemetry, now_w: float, now_m: float) -> None:
        """Every telemetry line: lease end causes, the RC proof, RC freshness and the demonstration trace."""
        ls = self.lease
        if ls is not None and ls.armed:
            if t.mode == "estop" or t.estop == "latched":
                self.end_session("estop")
            elif t.proto == 2 and t.session != ls.uno_session:
                self.end_session("uno_session_changed")
        d = self.demo
        if d is not None and t.proto == 2 and d.uno_session and t.session != d.uno_session:
            self._close_demo("failed", "uno_session_changed")
        if t.mode == "rc":
            if ls is not None and ls.armed:
                ls.last_rc_mono = now_m
                ls.last_activity_mono = now_m
                if ls.status == "pending_rc_proof" and not ls.proof_saw_rc:
                    ls.proof_saw_rc = True
                    log(f"session rc proof 1/2 lease={ls.lease_id}: mode=rc seen under uno_session={t.session}")
                if self.demo is None:
                    self._open_demo(ls, t, now_w, now_m)
            if self.demo is not None:
                # A demonstration opened inside a session runs to its own end, even when the session ended.
                self.demo.add_rc_sample(t.left, t.right, now_w, now_m)
            return
        if self.demo is not None:
            self.demo.add_rest_sample(t.left, t.right, now_m)
            self._close_demo("completed", RC_DEMO_REASON)
        if (ls is not None and ls.status == "pending_rc_proof" and ls.proof_saw_rc and t.mode == "stop"
                and (t.steer, t.throttle, t.left, t.right) == (0, 0, 0, 0)):
            ls.status, ls.live_wall, ls.last_activity_mono = "live", now_w, now_m
            self._sync_session()
            log(f"session live lease={ls.lease_id} who={ls.who} uno_session={ls.uno_session} "
                f"moves_max={ls.moves_max} (rc proof 2/2: mode=rc then mode=stop at rest)")

    def _session_housekeeping(self) -> None:
        """Clock-driven ends: RC proof window, expiry, move budget, idle. And a demonstration gone quiet."""
        now = self.mono()
        if self.demo is not None and now - self.demo.last_mono > DEMO_QUIET_S:
            self._close_demo("failed", "telemetry_lost")
        ls = self.lease
        if ls is None or not ls.armed:
            return
        if ls.status == "pending_rc_proof":
            if now - ls.armed_mono > RC_PROOF_WINDOW_S:
                self.end_session("rc_proof_missing")
            return
        if self.pending is not None and self.pending.req.source == "orion":
            return  # a move in flight (at most 1 s) reaches its outcome first; _after_orion_move decides then
        if ls.is_window:
            # A roam window's budget is its time: no move count, no idle end (free roam spec).
            if now >= ls.expires_mono:
                self.end_session("expired")
            return
        if ls.moves_used >= ls.moves_max:
            self.end_session("moves_used")
        elif now >= ls.expires_mono:
            self.end_session("expired")
        elif self.demo is None and now - ls.last_activity_mono >= self.cfg.idle_s:
            self.end_session("idle")

    def _after_orion_move(self, status: str) -> None:
        """The trouble guard, on the Pi (spec 6.2 step 3). It reads status words only: a completed move
        whose motion nobody observed (motion_observed NULL) never ends the lease."""
        ls = self.lease
        if ls is None or ls.status != "live":
            return
        if ls.is_window:
            # A roam window stays open through a failed move or a takeover: closing it is Juniper's call,
            # from the panel. E_STOP, a lost link and a new Uno session still end it (telemetry rules).
            if status == "interrupted_manual_takeover":
                ls.orion_hold = "rc_takeover"   # the remote took a move of Orion's: the next one waits for her
            return
        if status in ("failed", "timeout"):
            self.end_session(f"trouble:{status}")
        elif status == "interrupted_manual_takeover":
            self.end_session("rc_takeover")
        elif status == "stopped_by_safety":
            self.end_session("estop")
        elif ls.moves_used >= ls.moves_max:
            self.end_session("moves_used")

    # -------------------------------------------------------- demonstrations
    def _open_demo(self, ls: Lease, t: Telemetry, now_w: float, now_m: float) -> None:
        """RC started inside an armed session: record it (spec 6.4). The arm-proof wiggle is one too."""
        pd = self.pending
        after = self._orion_last_end_mono
        takeover = ls.status == "live" and (
            (pd is not None and pd.req.source == "orion")
            or (after is not None and now_m - after <= TAKEOVER_WINDOW_S))
        ls.demo_n += 1
        d = Demo(action_id=f"rc-{ls.lease_id}-{ls.demo_n}", lease_id=ls.lease_id, who=ls.who,
                 kind="arm_proof" if ls.status == "pending_rc_proof" else "drive", uno_session=t.session,
                 correlation_id=str(uuid.uuid4()), start_wall=now_w, start_mono=now_m,
                 last_wall=now_w, last_mono=now_m)
        if d.kind == "drive" and self._pending_label() is not None:
            # The label is for the next drive only. An arm-proof row never enters the calibration fit,
            # so it does not use up the label.
            d.human_label, d.label_by = self._label
            self._label = None
        self.demo = d
        self.tracker.rc_teach = True
        log(f"rc demonstration started action_id={d.action_id} kind={d.kind} label={d.human_label or '-'}")
        self._pin(d.action_id, now_w, "rc", None)
        if takeover and not ls.is_window:
            # RC during an Orion move, or within TAKEOVER_WINDOW_S after one: Juniper took over.
            self.end_session("rc_takeover")

    def _close_demo(self, status: str, reason: str) -> None:
        d = self.demo
        if d is None:
            return
        self.demo = None
        self.tracker.rc_teach = False
        log(f"rc demonstration {status} action_id={d.action_id} kind={d.kind} samples={len(d.trace)} "
            f"truncated={d.truncated} label={d.human_label or '-'} reason={reason}")
        self._emit_terminal(d.action_id, status, lambda **kw: self._emit_demo(d, status, reason, **kw),
                            anchor=d.start_wall, ended=d.last_wall, anchor_kind="rc_first_sample")

    def _emit_demo(self, d: Demo, status: str, reason: str, witness: Optional[Witness] = None,
                   observed_wall: Optional[float] = None, event_suffix: str = "") -> None:
        """A demonstration is Juniper's act: source rc, no grammar act, no move spent. applied_left/right
        are the last RC output the Uno reported; the whole drive is in applied_trace."""
        out = PhysicalBodyOutcomeV1(
            action_id=d.action_id, correlation_id=d.correlation_id, status=status, reason=reason,
            applied_left=d.last_applied[0], applied_right=d.last_applied[1],
            observed_at=_ts(d.last_wall if observed_wall is None else observed_wall),
            evidence_refs=[f"who:{d.who}", "source:rc"] + ([f"uno_session:{d.uno_session}"] if d.uno_session else []),
            source="rc", who=d.who, uno_session=d.uno_session, applied_at=_ts(d.start_wall),
            orion_session_id=d.lease_id, demo_kind=d.kind,
            applied_trace=[list(row) for row in d.trace], trace_truncated=d.truncated,
            human_label=d.human_label, label_by=d.label_by if d.human_label else None,
            **({} if witness is None else
               {"witness_reason": witness[0], "motion_observed": witness[1], "witness": witness[2]}),
        )
        self._enqueue_outcome(out, event_suffix)

    # ---------------------------------------------------------- orion moves
    def enqueue_action_request(self, raw: object) -> None:
        """Called on the request-listener thread. It only queues: the control loop decides."""
        try:
            self._requests.put_nowait(raw)
        except queue.Full:
            self.requests_dropped += 1
            log(f"action request dropped: {REQUEST_QUEUE_MAX} already waiting (dropped {self.requests_dropped})")

    def _drain_requests(self) -> None:
        for _ in range(REQUEST_QUEUE_MAX):
            try:
                raw = self._requests.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle_action_request(raw)
            except Exception as exc:  # noqa: BLE001 - one bad bus message must not leave step()
                # An exception here would reach run_forever, which fails the command in flight and so
                # ends a live session. Anything on the bus could then end Juniper's session. Drop it.
                self.requests_bad += 1
                log(f"action request dropped: handling raised {type(exc).__name__} (bad so far {self.requests_bad})")

    def _witness_calibrated(self) -> bool:
        cam = self.tracker.camera
        return bool(cam is not None and isinstance(cam.value, dict) and cam.value.get("witness_calibrated") is True)

    def _refuse_admission(self, req: MotionRequest, word: str, retry_after_s: Optional[float] = None) -> str:
        """A refusal before the gate. Stored with the admission: prefix, so it never reaches the now. It
        spends no move and opens no act."""
        reason = f"{ADMISSION_REASON_PREFIX}{word}"
        log(f"motion refused action_id={req.action_id} source=orion reason={reason}"
            + (f" retry_after_s={retry_after_s}" if retry_after_s is not None else ""))
        self.store.record_action(req.action_id, "orion", "rejected")
        self._emit_outcome(req, None, "rejected", reason, witness=self._no_call_witness("gate_refused"),
                           retry_after_s=retry_after_s)
        return reason

    def _handle_action_request(self, raw: object) -> Optional[str]:
        """One message from orion:physical_body:action_request, on the control loop. Returns the verdict
        ("admitted", "admission:<word>", "gate:<reason>") or None when nothing could be answered."""
        payload, env_corr = decode_action_request(raw)
        if payload is None:
            log("action request ignored: not a JSON envelope with an object payload")
            return None
        try:
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (UnicodeEncodeError, ValueError, RecursionError):
            # A lone surrogate (a half of a UTF-16 pair, sent as a JSON escape) passes validation as a
            # str, then SQLite and the outcome encoder raise on it. It cannot be stored or answered.
            log("action request ignored: its text cannot be stored (not valid UTF-8)")
            return None
        try:
            areq = PhysicalBodyActionRequestV1.model_validate(payload)
        except ValidationError as exc:
            action_id = payload.get("action_id")
            first = exc.errors()[0] if exc.errors() else {}
            what = f"{'.'.join(str(p) for p in first.get('loc', ()))}: {first.get('type', 'invalid')}"
            if not (isinstance(action_id, str) and action_id.strip() and len(action_id) <= 200):
                log(f"action request invalid and carries no readable action_id; dropped ({what})")
                return None
            if self.store.action_status(action_id) is not None:
                log(f"action request invalid and its action_id is already known; dropped action_id={action_id}")
                return None
            log(f"action request invalid action_id={action_id} ({what})")
            corr = payload.get("correlation_id")
            lease_id = payload.get("orion_session_id")
            why = payload.get("why")
            # No speeds: an invalid request names no table cell. why and the lease id are copied only
            # when they are themselves well formed.
            req = MotionRequest(
                source="orion", action_id=action_id, left=None, right=None, ttl_ms=None,  # type: ignore[arg-type]
                correlation_id=corr if isinstance(corr, str) and corr.strip() else (env_corr or str(uuid.uuid4())),
                who="orion", orion_lease_id=lease_id if isinstance(lease_id, str) and lease_id else None,
                why=why if isinstance(why, str) and why.strip() and len(why) <= 280 else None)
            return self._refuse_admission(req, "request_invalid")
        return self.admit_orion(areq)

    def admit_orion(self, areq: PhysicalBodyActionRequestV1) -> str:
        """Admission for one Orion move, in the order of spec 6.3: (1) request, (2) lease, RC freshness,
        gap, (3) effort, then (4) the same motion gate every command passes."""
        now_w, now_m = self.wall(), self.mono()
        if self.store.action_status(areq.action_id) is not None:
            # Same rule as the gate: a repeat must not publish under the first action's id.
            log(f"motion refused action_id={areq.action_id} source=orion reason=duplicate_action_id")
            return "duplicate_action_id"
        left, right, ttl_ms = command_for(areq.motion, areq.effort, areq.duration_ms)
        req = MotionRequest(source="orion", action_id=areq.action_id, left=left, right=right, ttl_ms=ttl_ms,
                            correlation_id=areq.correlation_id, who="orion",
                            orion_lease_id=areq.orion_session_id, why=areq.why)
        # 1. The request itself.
        if areq.body_id != BODY_ID:
            return self._refuse_admission(req, "request_invalid")
        asked = areq.requested_at if areq.requested_at.tzinfo else areq.requested_at.replace(tzinfo=timezone.utc)
        skew = now_w - asked.timestamp()
        if abs(skew) > REQUEST_MAX_AGE_S:
            log(f"request_stale action_id={areq.action_id}: requested_at is {skew:+.1f}s from the Pi clock")
            return self._refuse_admission(req, "request_stale")
        # 2. The lease. Clock-driven ends (expiry, idle) apply first, so they are named, not guessed.
        self._session_housekeeping()
        ls = self.lease
        if ls is None or ls.lease_id != areq.orion_session_id:
            old = self.store.lease(areq.orion_session_id)
            if old is not None and old["status"] == "ended":
                return self._refuse_admission(req, ended_refusal_word(old["ended_reason"]))
            return self._refuse_admission(req, "lease_unknown")
        if ls.status == "ended":
            return self._refuse_admission(req, ended_refusal_word(ls.ended_reason))
        if ls.status != "live":
            # Armed, RC proof not seen yet: not a lease Orion may use.
            return self._refuse_admission(req, "lease_unknown")
        ls.last_activity_mono = now_m  # an Orion request reached the runtime: the session is not idle
        if now_m >= ls.expires_mono:
            return self._refuse_admission(req, "lease_expired")
        if ls.moves_used >= ls.moves_max:
            return self._refuse_admission(req, "lease_moves_used")
        if ls.is_window:
            # A roam window (free roam spec): no RC freshness rule, and 1 s between Orion's moves. The
            # 3 s after a mode=rc line stays, so no move starts inside an RC drive's after-frame wait.
            wait = 0.0
            if self._orion_last_end_mono is not None:
                wait = WINDOW_MIN_GAP_S - (now_m - self._orion_last_end_mono)
            if ls.last_rc_mono is not None:
                wait = max(wait, MIN_GAP_S - (now_m - ls.last_rc_mono))
            if wait > 0:
                return self._refuse_admission(req, "too_soon", retry_after_s=round(max(0.1, wait), 1))
            if ls.orion_hold:
                # Juniper stopped the car by hand (STOP or the remote). Orion's single moves wait, like
                # a roam start, until she starts a roam, jogs, or opens a new window.
                return self._refuse_admission(req, f"held_after_{ls.orion_hold}")
            # Effort: the window's speed ceiling is the limit, not the witness calibration.
            if max(abs(left), abs(right)) > int(ls.speed_ceiling or 0):
                return self._refuse_admission(req, "above_speed_ceiling")
            adm = self.request_motion(req)
            return "admitted" if adm.ok else f"gate:{adm.reason}"
        if ls.last_rc_mono is None or now_m - ls.last_rc_mono > self.cfg.rc_fresh_s:
            # Juniper moves the sticks once; the gap then runs from the end of that stick move.
            return self._refuse_admission(req, "rc_proof_stale", retry_after_s=MIN_GAP_S)
        gap = now_m - ls.last_rc_mono
        if self._orion_last_end_mono is not None:
            gap = min(gap, now_m - self._orion_last_end_mono)
        if gap < MIN_GAP_S:
            return self._refuse_admission(req, "too_soon", retry_after_s=round(max(0.1, MIN_GAP_S - gap), 1))
        # 3. Effort.
        if areq.effort == "medium" and not self._witness_calibrated():
            return self._refuse_admission(req, "effort_not_allowed")
        # 4. The motion gate, unchanged: link, telemetry, E_STOP, RC, fault, busy, range.
        adm = self.request_motion(req)
        return "admitted" if adm.ok else f"gate:{adm.reason}"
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
                            "rejects_received": self.rejects_received,
                            # Phase 6: the label waiting for the next RC drive or nudge (None: none set).
                            "session_label": (self._pending_label() or (None,))[0],
                            "orion_command_enabled": self.cfg.enabled,
                            # Free roam: the switch, the firmware speed cap and the roam's own status.
                            "roam_enabled": self.roam.cfg.enabled, "speed_cap": self.speed_cap(),
                            # The car's own sensors, newest reading with its age. None: firmware before v2.2.
                            "senses": self.senses_view(),
                            "roam": self.roam.status().model_dump(mode="json")})
            return
        if op == "roam":
            self._reply(c, self.roam.control(msg))
            return
        if op in ("arm", "end", "label"):
            self._reply(c, self._session_op(op, msg))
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

    def _session_op(self, op: str, msg: dict) -> dict:
        """Phase 6 control-socket ops. Each answers at once; none waits for the RC proof."""
        who = msg.get("who")
        if op == "arm":
            minutes, moves = msg.get("minutes", DEFAULT_MINUTES), msg.get("moves", DEFAULT_MOVES)
            if isinstance(minutes, bool) or isinstance(moves, bool) or not isinstance(minutes, int) \
                    or not isinstance(moves, int):
                return {"status": "rejected", "reason": "bad_request"}
            return self.arm_session(who=who or "unknown", minutes=minutes, moves=moves,
                                    i_am_present=msg.get("i_am_present") is True)
        if op == "end":
            ls = self.lease
            if not self.end_session(ENDED_BY_OPERATOR):
                return {"status": "rejected", "reason": "no_session"}
            pd = self.pending
            if pd is not None and pd.req.source == "orion":
                # "End the session now" also stops Orion's move now: _finish writes the stop line. The
                # lease is already ended, so its reason stays ended_by_operator (not trouble:failed).
                self._finish("failed", "session_ended_by_operator")
            return {"status": "ok", "lease_id": ls.lease_id, "ended_reason": ENDED_BY_OPERATOR,
                    "session": ls.model().model_dump(mode="json")}
        return self.set_label(msg.get("label"), who)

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
        self._session_housekeeping()
        self._drain_requests()
        self.roam.tick()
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
        req_th = self.request_listener.start(stop) if self.request_listener is not None else None
        # Free roam: Juniper's panel requests and the roam requests. Like Orion's move requests, a
        # listener thread only puts the message in the roam inbox; the control loop decides.
        for extra in self.roam_listeners:
            extra.start(stop)
        self.roam.out.start(stop)
        if self.retina is not None:
            self.retina.start(stop)
        log(f"run bus={'on' if self.pub.enabled else 'OFF (ORION_BUS_URL empty)'} node={self.tracker.node} "
            f"durable_ack={'on' if self.require_ack else 'off'} "
            f"orion_command={'on' if self.cfg.enabled else 'OFF (ORION_BODY_ORION_COMMAND_ENABLED=0: arm refused)'} "
            f"roam={'on' if self.roam.cfg.enabled else 'OFF (ORION_BODY_ROAM_ENABLED=0: window and roam refused)'}")
        try:
            while not stop.is_set():
                try:
                    self.step()
                except Exception as exc:  # noqa: BLE001 - one bad step must not end the body loop
                    log(f"step error (loop continues): {exc!r}")
                    self.roam.end("fault", detail=f"runtime_error: {type(exc).__name__}")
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
            if req_th is not None:
                req_th.join(timeout=2.0)

    def shutdown(self) -> None:
        """Clean exit (docker stop / SIGTERM): fail any in-flight command,
        tell the Uno to stop, release the port. Never leaves motion running."""
        # Phase 6: a lease does not outlive the process. It ends first, so an Orion move failing below
        # (runtime_shutdown) does not rename the cause to trouble:failed.
        self.end_session("runtime_restart")
        if self.demo is not None:
            self._close_demo("failed", "runtime_shutdown")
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
