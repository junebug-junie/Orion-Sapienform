"""body.inspect: Orion's read of its own car body (body car Phase 3 spec §3.4).

One honest projection, no second freshness rule: the Hub's
GET /api/physical-body/state (orion.embodiment.physical_body_freshness.project
plus the recent outcome ring) is passed through unchanged. With look=true the
latest orion-body frame pointer (GET /api/vision/frames/latest?stream_id=
orion-body) is added: the latest uploaded body frame, usually from the last
drive. It is not a fresh look. Nothing here calls Retina's /look: Athena
cannot reach Hermes's local network, so a fresh look needs a bus path
(issue #4768). The one-line summary is built from those fields by a
fixed rule; no model writes any of it.

When the Hub cannot be read the status is "hub_unreachable", never a cached
"live". Read-only: nothing here writes, publishes, or moves the car.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional
from urllib.parse import quote
from urllib.request import Request, urlopen

BODY_STREAM_ID = "orion-body"
STATE_PATH = "/api/physical-body/state"
FRAME_META_PATH = "/api/vision/frames/latest"
FRAME_IMAGE_PATH = "/api/vision/frames/latest/image"
MAX_OUTCOMES = 3
# Fixed leaf order (PhysicalBodyStateV1 fields) for output and summary.
LEAVES = ("pi", "uno", "serial", "motor_driver", "battery", "e_stop", "camera", "audio")

JsonGet = Callable[[str, float], dict[str, Any]]


def http_json_get(url: str, timeout_sec: float) -> dict[str, Any]:
    req = Request(url, headers={"Accept": "application/json"})
    with urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310 - fixed Hub base URL from settings
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("hub returned a non-object JSON body")
    return data


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _secs(v: Any) -> str:
    n = _num(v)
    return "?" if n is None else f"{round(n)} s"


def _words(v: Any) -> str:
    return str(v).replace("_", " ")


def session_words(session: Any, body_status: Any) -> str:
    """The Orion session lease in plain words (Phase 6 spec 6.1), same rule as the Hub body chip:
    an ended session says why; a session on a body state that is not live is not shown as live."""
    if not isinstance(session, dict) or not session.get("status"):
        return ""
    if session["status"] == "ended":
        return f"session ended ({session.get('ended_reason') or 'unknown'})"
    if body_status != "live":
        return "session unknown (body state not live)"
    if session["status"] == "pending_rc_proof":
        return "session waiting for RC proof"
    if session["status"] == "live":
        used, most = _num(session.get("moves_used")), _num(session.get("moves_max"))
        left = max(0, int(most - used)) if used is not None and most is not None else None
        return "session live" if left is None else f"session live, {left} move{'' if left == 1 else 's'} left"
    return f"session {_words(session['status'])}"


def summary_line(result: dict[str, Any]) -> str:
    """Deterministic plain summary, e.g.
    "body unreachable, last seen 85 s ago; e_stop not fitted; battery not fitted"."""

    status = result.get("status")
    if status == "hub_unreachable":
        return "hub unreachable, body state unknown"
    if status == "never_published":
        parts = ["body never published since the Hub started"]
    elif status == "live":
        parts = [f"body live, last state {_secs(result.get('age_s'))} ago"]
    else:
        parts = [f"body {_words(status)}, last seen {_secs(result.get('age_s'))} ago"]
    mode, owner = result.get("control_mode"), result.get("command_owner")
    if mode or owner:
        parts.append(f"mode {mode or '?'} owner {owner or '?'}")
    session = session_words(result.get("session"), status)
    if session:
        parts.append(session)
    leaves = result.get("leaves") or {}
    for name in LEAVES:
        leaf = leaves.get(name)
        if not isinstance(leaf, dict):
            continue
        avail = leaf.get("availability")
        if avail and avail != "observed":
            parts.append(f"{name} {_words(avail)}")
    outcomes = result.get("outcomes") or []
    if outcomes:
        last = outcomes[0]
        parts.append(f"last outcome {last.get('status', '?')} ({last.get('reason', '?')})")
    frame = result.get("frame")
    if isinstance(frame, dict):
        if frame.get("available"):
            age = _secs(frame.get("age_sec"))
            parts.append(f"camera frame {age} old{' (stale)' if frame.get('stale') else ''}")
        else:
            parts.append(f"no camera frame ({frame.get('reason') or 'unknown'})")
    return "; ".join(parts)


def _frame(hub: str, meta: Optional[dict[str, Any]], error: Optional[str]) -> dict[str, Any]:
    if error is not None or not isinstance(meta, dict):
        return {"available": False, "stream_id": BODY_STREAM_ID, "reason": f"hub_frame_read_failed: {error}"}
    if not meta.get("available"):
        return {
            "available": False,
            "stream_id": BODY_STREAM_ID,
            "reason": meta.get("reason") or "no_frame",
        }
    return {
        "available": True,
        "stream_id": BODY_STREAM_ID,
        "sha256": meta.get("sha256"),
        "frame_id": meta.get("frame_id"),
        "age_sec": meta.get("age_sec"),
        "stale": meta.get("stale"),
        "url": f"{hub}{FRAME_IMAGE_PATH}?stream_id={quote(BODY_STREAM_ID)}",
    }


def build_result(
    projection: Optional[dict[str, Any]],
    *,
    hub_base_url: str,
    look: bool = False,
    frame_meta: Optional[dict[str, Any]] = None,
    frame_error: Optional[str] = None,
    hub_error: Optional[str] = None,
) -> dict[str, Any]:
    """Shape the verb output from the Hub projection (fields passed through)."""

    hub = hub_base_url.rstrip("/")
    if projection is None or hub_error is not None:
        out: dict[str, Any] = {
            "status": "hub_unreachable",
            "reason": hub_error or "no projection",
            "age_s": None,
            "observed_age_s": None,
            "received_age_s": None,
            "control_mode": None,
            "command_owner": None,
            "active_action_id": None,
            "session": None,
            "leaves": {},
            "outcomes": [],
            "frame": None,
            "hub_url": hub,
        }
        out["summary"] = summary_line(out)
        return out
    state = projection.get("state") if isinstance(projection.get("state"), dict) else None
    leaves = {n: state[n] for n in LEAVES if state and isinstance(state.get(n), dict)}
    out = {
        "status": projection.get("status"),
        "age_s": projection.get("age_s"),
        "observed_age_s": projection.get("observed_age_s"),
        "received_age_s": projection.get("received_age_s"),
        "control_mode": state.get("control_mode") if state else None,
        "command_owner": state.get("command_owner") if state else None,
        "active_action_id": state.get("active_action_id") if state else None,
        # Phase 6: the session lease Juniper arms at the car. skills.body.traverse.v1 needs it live.
        "session": state.get("orion_session") if state and isinstance(state.get("orion_session"), dict) else None,
        "leaves": leaves,
        "outcomes": list(projection.get("outcomes") or [])[:MAX_OUTCOMES],
        "frame": _frame(hub, frame_meta, frame_error) if look else None,
        "hub_url": hub,
    }
    out["summary"] = summary_line(out)
    return out


def inspect(
    *,
    hub_base_url: str,
    look: bool = False,
    timeout_sec: float = 5.0,
    get: JsonGet = http_json_get,
) -> dict[str, Any]:
    """Read the Hub now. Any failure on the state read is hub_unreachable."""

    hub = hub_base_url.rstrip("/")
    try:
        projection = get(f"{hub}{STATE_PATH}", timeout_sec)
    except Exception as exc:  # noqa: BLE001 - any failure is "hub unreachable"
        return build_result(None, hub_base_url=hub, hub_error=f"{type(exc).__name__}: {exc}")
    frame_meta, frame_error = None, None
    if look:
        try:
            frame_meta = get(f"{hub}{FRAME_META_PATH}?stream_id={quote(BODY_STREAM_ID)}", timeout_sec)
        except Exception as exc:  # noqa: BLE001
            frame_error = f"{type(exc).__name__}: {exc}"
    return build_result(projection, hub_base_url=hub, look=look, frame_meta=frame_meta, frame_error=frame_error)


def parse_look(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v or "").strip().lower() in {"1", "true", "yes", "on"}
