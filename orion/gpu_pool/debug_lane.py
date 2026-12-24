"""Gated debug lanes: a GPU role taken out of Orion's work for a test, opened only with a key.

Juniper, 2026-12-24: a debug lane "gated so orion can never use it", with the key from the start ("i dont
want a backdoor we forget about"). Four rules:

* closed by default. Only roles in GPU_POOL_DEBUG_LANES can open, and only while GPU_POOL_DEBUG_KEY is set;
* a key opens it. Every open, every seat in it and every call under that seat carries an HMAC of the key.
  The key itself never travels: not on the bus, not in a header, not in a row or a log line;
* a hard time limit per role, and an earlier close when nothing used it for GPU_POOL_DEBUG_IDLE_SEC;
* always visible: a pool event, a Hub card and a line on the GPU panel, from open until the normal model is back.

This module is pure (no bus, no clock of its own). The placement rules are G1 to G4 in orion/gpu_pool/scheduler.py;
services/orion-gpu-pool/app/runtime.py persists the record and applies it.

What it does not stop: whoever owns the pool's .env, or root on its host, can read the key, and a model server's own port still
answers a caller that goes around the pool on purpose (services/orion-lane-door says the same of itself).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from orion.gpu_pool.config import PoolConfig
    from orion.schemas.gpu_pool import GpuPoolDebugOpenV1

KEY_ENV = "GPU_POOL_DEBUG_KEY"
ROLE_ENV = "GPU_POOL_DEBUG_ROLE"   # set with the key by scripts/gpu_debug_lane.py run: the one role the test is for
MIN_KEY_CHARS = 32          # a shorter key counts as no key: nothing opens
OPEN_MAX_AGE_SEC = 120.0    # a signed open is good for this long, once
ACTIVE = ("granted", "recalling")
_TIMES = ("opened_at", "expires_at", "last_used_at", "closed_at")


# --- proofs -----------------------------------------------------------------------------------
def key_ready(key: str | None) -> bool:
    return len(key or "") >= MIN_KEY_CHARS


def _mac(key: str, kind: str, *parts: Any) -> str:
    # JSON, not a join: no two different part lists can spell the same message.
    return hmac.new(key.encode(), json.dumps([kind, *parts]).encode(), hashlib.sha256).hexdigest()


def _iso(at: datetime) -> str:
    return at.astimezone(timezone.utc).isoformat()


def open_proof(key: str, *, role: str, actor: str, purpose: str, minutes: int, backend: str | None,
               signed_at: datetime, nonce: str) -> str:
    return _mac(key, "open", role, actor, purpose, int(minutes), backend, _iso(signed_at), nonce)


def acquire_proof(key: str, *, session_id: str, request_id: str, holder: str, work_class: str) -> str:
    return _mac(key, "acquire", session_id, request_id, holder, work_class)


def attach_proof(key: str, *, hold_lease_id: str, generation: int) -> str:
    return _mac(key, "attach", hold_lease_id, int(generation))


def proof_ok(key: str | None, given: str | None, expected_of: Any) -> bool:
    """``expected_of(key)`` builds the right proof. False without a usable key, whatever was given."""
    return key_ready(key) and bool(given) and hmac.compare_digest(str(given), expected_of(key))


# --- which roles may open ---------------------------------------------------------------------
def parse_debug_lanes(text: str | None, cfg: "PoolConfig") -> dict[str, int]:
    """``agent:14400,agent-deep:43200`` -> {role: longest session in seconds}. ValueError on a role that cannot be a
    debug lane: only a resident LLM role. A seat the pool loads and unloads by itself (or one such a seat evicts) could
    lose its test engine to a swap in the middle of a session."""
    out: dict[str, int] = {}
    evicted = {r for seat in cfg.actuated_seats() for r in cfg.evicted_by(seat)}
    for item in (p.strip() for p in (text or "").split(",")):
        if not item:
            continue
        role, _, sec = item.partition(":")
        spec = cfg.roles.get(role)
        if spec is None:
            raise ValueError(f"debug lane {role!r} is not a role in config/gpu_pool.yaml")
        if spec.kind != "llm" or spec.swap is not None or spec.launch is not None or role in evicted:
            raise ValueError(f"debug lane {role!r}: only a resident llm role can be one")
        if not sec.isdigit() or int(sec) <= 0:
            raise ValueError(f"debug lane {role!r}: give its longest session in seconds, as role:seconds")
        out[role] = int(sec)
    return out


# --- one session ------------------------------------------------------------------------------
@dataclass(frozen=True)
class DebugSession:
    """One opening of one role. The record outlives the session: it is dropped only when the role serves its normal
    model again, and until then the role takes nobody's work."""

    session_id: str
    role: str
    actor: str
    purpose: str
    opened_at: datetime
    expires_at: datetime
    last_used_at: datetime
    backend: str | None = None          # the test engine's backend, when it is not the role's own
    normal_profile: str | None = None   # what the role served when it opened; without one it never comes back by itself
    accepted: bool = False              # after it closed: someone said the model loaded now is the normal one
    closed_at: datetime | None = None
    closed_by: str | None = None
    close_reason: str | None = None

    @property
    def is_open(self) -> bool:
        return self.closed_at is None

    @property
    def key(self) -> str:
        """What the scheduler compares a lease's session with. No lease ever carries the closed form."""
        return self.session_id if self.is_open else f"closed:{self.session_id}"

    def to_row(self) -> dict[str, Any]:
        return {k: _iso(v) if isinstance(v, datetime) else v for k, v in asdict(self).items()}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "DebugSession":
        known = {k: v for k, v in row.items() if k in cls.__dataclass_fields__}
        for k in _TIMES:
            if known.get(k):
                known[k] = datetime.fromisoformat(str(known[k]))
        return cls(**known)

    def view(self) -> dict[str, Any]:
        """For the pool state, events and cards. Holds nothing secret: the id alone opens nothing."""
        return {**self.to_row(), "state": "open" if self.is_open else "waiting_for_normal_model"}


class DebugLanes:
    """The pool's debug sessions, one per role at most, and every yes/no about them. The runtime calls it under its lock."""

    def __init__(self, *, key: str | None = None, caps: Mapping[str, int] | None = None, idle_sec: float = 1800.0,
                 started_at: datetime):
        self._key = key or None
        self.caps, self.idle_sec, self.started_at = dict(caps or {}), float(idle_sec), started_at
        self.sessions: dict[str, DebugSession] = {}
        self._nonces: dict[str, datetime] = {}
        # From the last look at the live leases. A role starts out foreign, a session active, until a look says no.
        self.foreign: set[str] = set()
        self.active: set[str] = set()

    def load(self, row: Mapping[str, Any], now: datetime) -> None:
        """Boot. The idle clock starts again: nothing says what ran while the pool was down. The time limit does not."""
        s = replace(DebugSession.from_row(row), last_used_at=now)
        self.put(s)
        self.active.add(s.session_id)

    def put(self, s: DebugSession) -> None:
        old = self.sessions.get(s.role)
        self.sessions[s.role] = s
        if old is None or old.session_id != s.session_id:
            self.foreign.add(s.role)

    def drop(self, role: str) -> None:
        self.sessions.pop(role, None)
        self.foreign.discard(role)

    # -- what the pool reads every tick
    def schedule_map(self) -> dict[str, str]:
        return {role: s.key for role, s in self.sessions.items()}

    def backend(self, role: str) -> str | None:
        """The test engine's backend, once everything else has left the role. Until then the normal engine still runs
        and still has to answer: a recalled run finishes its step on it."""
        s = self.sessions.get(role)
        return s.backend if s is not None and s.is_open and role not in self.foreign else None

    def note_leases(self, rows: Iterable[Mapping[str, Any]], now: datetime) -> None:
        held = [r for r in rows if r["status"] in ACTIVE and r.get("role") in self.sessions]
        self.foreign = {r["role"] for r in held if r.get("debug_session") != self.sessions[r["role"]].session_id}
        self.active = {r["debug_session"] for r in held if r.get("debug_session")}
        for role, s in list(self.sessions.items()):
            if s.is_open and s.session_id in self.active:
                self.sessions[role] = replace(s, last_used_at=now)

    def due(self, now: datetime) -> list[tuple[str, str]]:
        """Open sessions whose time is up: (role, why)."""
        out = []
        for role, s in self.sessions.items():
            if s.is_open and now >= s.expires_at:
                out.append((role, "time_limit"))
            elif s.is_open and (now - s.last_used_at).total_seconds() >= self.idle_sec:
                out.append((role, "idle"))
        return out

    def is_back(self, role: str, *, probes_asked_at: datetime | None, status: str | None, profile: str | None) -> bool:
        """The role serves its normal model again. The profile matters: a test engine with a valid profile of its own
        is confirmed too, and would otherwise be handed Orion's work."""
        s = self.sessions[role]
        return (not s.is_open and s.session_id not in self.active and role not in self.foreign
                and probes_asked_at is not None and probes_asked_at > s.closed_at and status == "confirmed"
                and (s.accepted or (s.normal_profile is not None and profile == s.normal_profile)))

    # -- verbs
    def open(self, req: "GpuPoolDebugOpenV1", actor: str, *, profile: str | None,
             now: datetime) -> tuple[DebugSession | None, str]:
        """(the session to store, "opened" | "extended") or (None, why not). Stores nothing but the used nonce."""
        if not key_ready(self._key):
            return None, "debug_key_not_set"
        if req.role not in self.caps:
            return None, f"not_a_debug_lane:{req.role}"
        if not proof_ok(self._key, req.proof, lambda k: open_proof(
                k, role=req.role, actor=actor, purpose=req.purpose, minutes=req.minutes, backend=req.backend,
                signed_at=req.signed_at, nonce=req.nonce)):
            return None, "debug_proof_wrong"
        # Used once: fresh, never seen, and not from before this process (which has forgotten what it saw).
        self._nonces = {n: at for n, at in self._nonces.items() if (now - at).total_seconds() <= 2 * OPEN_MAX_AGE_SEC}
        if abs((now - req.signed_at).total_seconds()) > OPEN_MAX_AGE_SEC or req.signed_at < self.started_at \
                or req.nonce in self._nonces:
            return None, "debug_proof_stale"
        self._nonces[req.nonce] = now
        old = self.sessions.get(req.role)
        wanted = now + timedelta(minutes=req.minutes)
        if old is not None and old.is_open:
            if old.actor != actor:
                return None, f"debug_lane_busy:{old.actor}"
            limit = old.opened_at + timedelta(seconds=self.caps[req.role])
            return replace(old, purpose=req.purpose, backend=req.backend or old.backend, last_used_at=now,
                           expires_at=min(wanted, limit)), "extended"
        # Reopened before the normal model came back: what is loaded now is the last test's engine.
        normal = old.normal_profile if old is not None and not old.accepted else profile
        if normal is None:
            # Nothing to compare with later, so any confirmed engine would pass for Orion's model after the close.
            return None, "normal_model_not_confirmed"
        return DebugSession(
            session_id=uuid.uuid4().hex, role=req.role, actor=actor, purpose=req.purpose, opened_at=now,
            expires_at=min(wanted, now + timedelta(seconds=self.caps[req.role])), last_used_at=now, backend=req.backend,
            normal_profile=normal), "opened"

    def close(self, role: str, *, by: str, reason: str, now: datetime,
              accept_loaded: bool = False) -> tuple[DebugSession | None, str]:
        """No key needed: closing only ever takes the lane away. ``accept_loaded`` gives an ended lane back with whatever
        model is loaded, or a real model change made during a test would keep it shut for ever. It has to be asked for
        by name: a plain close that arrives just after the time limit must not hand Orion's work to the test engine."""
        s = self.sessions.get(role)
        if s is None:
            return None, "not_open"
        if accept_loaded and s.is_open:
            return None, "still_open"
        if not accept_loaded and not s.is_open:
            return None, "already_closed"
        if s.is_open:
            return replace(s, closed_at=now, closed_by=by, close_reason=reason), "closed"
        return replace(s, accepted=True), "current_model_accepted"

    def acquire_refusal(self, *, session_id: str, proof: str | None, request_id: str, holder: str, work_class: str,
                        roles: Iterable[str]) -> str | None:
        s = next((s for s in self.sessions.values() if s.session_id == session_id), None)
        if s is None or not s.is_open:
            return "debug_closed"
        if s.role not in roles:
            return "debug_class_not_on_lane"
        ok = proof_ok(self._key, proof, lambda k: acquire_proof(
            k, session_id=session_id, request_id=request_id, holder=holder, work_class=work_class))
        return None if ok else "debug_proof_wrong"

    def attach_refusal(self, hold: Mapping[str, Any], proof: str | None) -> str | None:
        s = self.sessions.get(hold.get("role") or "")
        if s is None or not s.is_open or s.session_id != hold["debug_session"]:
            return "debug_closed"
        ok = proof_ok(self._key, proof, lambda k: attach_proof(
            k, hold_lease_id=hold["lease_id"], generation=int(hold.get("generation") or 0)))
        return None if ok else "debug_proof_wrong"

    def view(self) -> dict[str, dict[str, Any]]:
        return {role: s.view() for role, s in self.sessions.items()}
