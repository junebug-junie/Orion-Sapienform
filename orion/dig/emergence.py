"""`python -P -m orion.dig emergence ...`: Orion's locked door to scoped emergence sightings.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.

Raw emergence sightings stay closed to ``orion_readonly``. This command talks only to Hub's
live-turn locked-door endpoints (``/api/orion/emergence/...``):
  * ``emergence`` — list your open, approved unlocks, pending knocks, and Juniper invitations.
  * ``emergence ask --seed <kind:id> --because "<why>" [--hops 1..3] [--pursuit <id>] [--invitation <id>]``
      knock on the locked door -> opens one card in Juniper's "Orion is asking" deck.
  * ``emergence read <unlock_id>`` — read the approved, blind-stripped snapshot of one open unlock.
  * ``emergence decline <invitation_id>`` — decline a Juniper invitation (your no is an answer).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from pydantic import ValidationError

from orion.dig.body_move import hub_url
from orion.dig.look import turn_id
from orion.schemas.emergence import (
    INVITATION_ID_RE,
    UNLOCK_ID_RE,
    EmergenceUnlockAskRequestV1,
)

ORION_EMERGENCE_PATH = "/api/orion/emergence"
HTTP_TIMEOUT_SEC = 20.0

USAGE = """emergence
      list your open approved unlocks, pending knocks, and Juniper tap-the-glass invitations.
emergence ask --seed <kind:id> --because "<why>" [--hops 1|2|3] [--pursuit <pursuit_id>] [--invitation <invitation_id>]
      knock on the locked door. Opens one card in Juniper's "Orion is asking" deck and returns a pre-assigned
      unlock id so you can link or wait on it with `pursue next --wait record:emergence_unlock:<unlock_id>`.
emergence read <unlock_id>
      read the approved, blind-stripped snapshot for one open, unexpired unlock.
emergence decline <invitation_id>
      decline a Juniper invitation. Your no is an answer, not an error."""

Call = Callable[[str, str, Optional[dict[str, Any]], float], Any]


class EmergenceDoorError(Exception):
    """Malformed arguments, refused by Hub, expired/revoked, or Hub unreachable. ``status`` and ``detail`` are set only when Hub answered."""

    def __init__(self, message: str, *, status: Optional[int] = None, detail: str = "") -> None:
        super().__init__(message)
        self.status, self.detail = status, detail


def _default_call(method: str, url: str, body: Optional[dict[str, Any]], timeout: float) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            detail = json.loads(raw).get("detail", raw)
        except Exception:
            detail = raw or str(exc)
        raise EmergenceDoorError(f"Hub refused ({exc.code}): {detail}", status=exc.code, detail=str(detail)) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise EmergenceDoorError(f"Hub could not be reached: {exc}") from exc


def _split_flags(args: list[str], allowed: set[str]) -> dict[str, str]:
    flags: dict[str, str] = {}
    key: Optional[str] = None
    for tok in args:
        if tok.startswith("--"):
            if tok not in allowed:
                raise EmergenceDoorError(f"unknown flag {tok!r}\n{USAGE}")
            if tok in flags:
                raise EmergenceDoorError(f"{tok} given twice\n{USAGE}")
            key = tok
            flags[key] = ""
        elif key is None:
            raise EmergenceDoorError(f"unexpected argument {tok!r}\n{USAGE}")
        else:
            flags[key] = f"{flags[key]} {tok}".strip()
    return flags


def _require_turn(environ: Optional[dict[str, str]] = None) -> str:
    tid = turn_id(environ)
    if not tid:
        raise EmergenceDoorError("no live turn id in this shell (ORION_TURN_CORRELATION_ID is unset)")
    return tid


def look_for_unlock(unlock_id: str, *, call: Optional[Call] = None, environ: Optional[dict[str, str]] = None) -> tuple[str, str]:
    """(readable | closed | not_there | could_not_check, why; for a readable one, the ref it was opened around, and the pursuit Orion named when they asked for it). Only Hub's own answer about this unlock is an answer:
    a dead Hub, a switched-off door or a turn Hub does not know says nothing about the unlock."""
    try:
        url = f"{hub_url(environ).rstrip('/')}{ORION_EMERGENCE_PATH}/unlocks/{unlock_id}?turn_id={urllib.parse.quote(_require_turn(environ))}"
        data = (call or _default_call)("GET", url, None, HTTP_TIMEOUT_SEC)
    except EmergenceDoorError as exc:
        if exc.status == 404 and exc.detail == "unlock_not_found":
            return "not_there", exc.detail
        if exc.status == 410:
            return "closed", exc.detail
        return "could_not_check", str(exc)
    unlock = data.get("unlock") if isinstance(data, dict) else None
    if isinstance(unlock, dict) and unlock.get("unlock_id") == unlock_id and unlock.get("status") == "open":
        pursuit = unlock.get("pursuit_id")
        return "readable", str(unlock.get("seed_ref") or "") + (f", for {pursuit}" if pursuit else "")
    return "could_not_check", "Hub's answer is not about this unlock"


def run(
    args: list[str],
    *,
    call: Call = _default_call,
    environ: Optional[dict[str, str]] = None,
) -> tuple[str, list[str], dict[str, Any]]:
    if args and args[0] == "help":
        return "emergence-help", USAGE.splitlines(), {"usage": USAGE}

    base = hub_url(environ).rstrip("/") + ORION_EMERGENCE_PATH

    if not args:
        tid = _require_turn(environ)
        url = f"{base}/unlocks?turn_id={urllib.parse.quote(tid)}"
        data = call("GET", url, None, HTTP_TIMEOUT_SEC)
        lines: list[str] = []
        unlocks = data.get("unlocks") or []
        pending = data.get("pending_knocks") or []
        invs = data.get("invitations") or []
        lines.append(f"Open unlocks ({len(unlocks)}):")
        for u in unlocks:
            lines.append(
                f"  {u['unlock_id']}  seed={u['seed_ref']}  sightings={u['sighting_count']}  "
                f"expires={u.get('expires_at') or '?'}"
                + (f"  pursuit={u['pursuit_id']}" if u.get("pursuit_id") else "")
            )
        if not unlocks:
            lines.append("  (none)")
        if pending:
            lines.append(f"Pending knocks awaiting Juniper ({len(pending)}):")
            for p in pending:
                lines.append(f"  ask={p['ask_id']}  unlock={p.get('unlock_id') or '?'}  seed={p['seed_ref']}")
        if invs:
            lines.append(f"Juniper invitations ({len(invs)}):")
            for inv in invs:
                lines.append(f"  {inv['invitation_id']}  seed={inv['seed_ref']}  note={inv['note']}")
        closed_unlocks = data.get("closed_unlocks") or []
        closed_knocks = data.get("closed_knocks") or []
        closed_invs = data.get("closed_invitations") or []
        if closed_unlocks or closed_knocks or closed_invs:
            lines.append("Recent closed items (reason only, no counts/text):")
            for cu in closed_unlocks:
                lines.append(
                    f"  unlock {cu['unlock_id']}  seed={cu['seed_ref']}  status={cu['status']}  "
                    f"reason={cu.get('closed_reason') or cu['status']}  closed={cu.get('closed_at') or '?'}"
                )
            for ck in closed_knocks:
                lines.append(
                    f"  knock  {ck['ask_id']}  seed={ck['seed_ref']}  status={ck['status']}  "
                    f"reason={ck.get('closed_reason') or ck['status']}  closed={ck.get('closed_at') or '?'}"
                )
            for ci in closed_invs:
                lines.append(
                    f"  invite {ci['invitation_id']}  seed={ci['seed_ref']}  status={ci['status']}  "
                    f"closed={ci.get('closed_at') or '?'}"
                )
        return "emergence-list", lines, data

    sub = args[0]
    rest = args[1:]

    if sub == "ask":
        tid = _require_turn(environ)
        flags = _split_flags(rest, {"--seed", "--because", "--hops", "--pursuit", "--invitation"})
        hops = 2
        if "--hops" in flags:
            try:
                hops = int(flags["--hops"])
            except ValueError as exc:
                raise EmergenceDoorError(f"--hops must be 1, 2, or 3, got {flags['--hops']!r}") from exc
        try:
            payload = EmergenceUnlockAskRequestV1(
                turn_id=tid,
                seed_ref=flags.get("--seed", ""),
                because=flags.get("--because", ""),
                max_hops=hops,
                pursuit_id=flags.get("--pursuit") or None,
                invitation_id=flags.get("--invitation") or None,
            )
        except ValidationError as exc:
            msg = "; ".join(e["msg"] for e in exc.errors())
            raise EmergenceDoorError(f"invalid ask: {msg}\n{USAGE}") from exc
        data = call("POST", f"{base}/ask", payload.model_dump(mode="json", exclude_none=True), HTTP_TIMEOUT_SEC)
        lines = [
            f"Door knock {data.get('status')}: ask_id={data.get('ask_id')} unlock_id={data.get('unlock_id')} seed={data.get('seed_ref')}",
            "Waiting for Juniper's approval in Hub ('Orion is asking').",
        ]
        if data.get("pursuit_hint"):
            lines.append(f"To open a pursuit for it: {data['pursuit_hint']}")
        if data.get("wait_hint"):
            lines.append(f"To wake automatically on approval: {data['wait_hint']}")
        return f"emergence-ask-{data.get('unlock_id') or 'open'}", lines, data

    if sub == "read":
        if len(rest) != 1 or not UNLOCK_ID_RE.fullmatch(rest[0]):
            raise EmergenceDoorError("usage: emergence read <eun_12hex>")
        tid = _require_turn(environ)
        uid = rest[0]
        url = f"{base}/unlocks/{uid}?turn_id={urllib.parse.quote(tid)}"
        data = call("GET", url, None, HTTP_TIMEOUT_SEC)
        u = data.get("unlock") or {}
        snap = u.get("sanitized_snapshot") or {}
        sightings = snap.get("matched_sightings") or []
        lines = [
            f"Unlock {u.get('unlock_id')} · seed={u.get('seed_ref')} · hops={u.get('max_hops')} · expires={u.get('expires_at')}",
            str(snap.get("note") or ""),
        ]
        runs_used = snap.get("runs_used") or []
        if runs_used:
            run_desc = ", ".join(
                f"{r.get('run_id')}({r.get('status')}, {r.get('window_days')}d/{r.get('turn_window_days')}d)"
                for r in runs_used
            )
            lines.append(
                f"Provenance: runs_used=[{run_desc}] "
                f"redacted_sightings={snap.get('redacted_sighting_count', 0)} "
                f"scan_truncated={bool(snap.get('sighting_scan_truncated'))}"
            )
        elif snap.get("projector_run_id") or snap.get("window_days") is not None:
            lines.append(
                f"Provenance: run={snap.get('projector_run_id') or '?'} ({snap.get('projector_status') or '?'}) "
                f"window={snap.get('window_days')}d turns={snap.get('turn_window_days')}d "
                f"redacted_sightings={snap.get('redacted_sighting_count', 0)} "
                f"scan_truncated={bool(snap.get('sighting_scan_truncated'))} "
                f"read_back_to={json.dumps(snap.get('read_back_to') or {}, sort_keys=True)}"
            )
        for s in sightings:
            ver = s.get("epistemic_verified")
            ver_s = "verified" if ver is True else ("unverified" if ver is False else "unknown")
            hop = s.get("hop")
            hop_s = "direct" if hop == 1 else (f"hop {hop}, maybe another episode" if hop else "hop unknown")
            lines.append(f"- [{s['invariant']} | {s['domain_kind']} | {ver_s} | {hop_s}] {s['seed_ref']}")
            lines.append(f"    scaffolding: {s['scaffolding_account']}")
            lines.append(f"    surplus:     {s['surplus_summary']}")
        lines.append(f'To keep what you find: wiki finding <slug> "<what happened>" "<what I found>" --from unlock:{uid}')
        return f"emergence-read-{uid}", lines, data

    if sub == "decline":
        if len(rest) != 1 or not INVITATION_ID_RE.fullmatch(rest[0]):
            raise EmergenceDoorError("usage: emergence decline <eiv_12hex>")
        tid = _require_turn(environ)
        inv_id = rest[0]
        data = call("POST", f"{base}/invitations/{inv_id}/decline", {"turn_id": tid}, HTTP_TIMEOUT_SEC)
        return (
            f"emergence-decline-{inv_id}",
            [f"Declined invitation {inv_id} ({data.get('seed_ref')})."],
            data,
        )

    raise EmergenceDoorError(f"unknown subcommand {sub!r}\n{USAGE}")
