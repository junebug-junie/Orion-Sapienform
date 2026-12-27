"""dig wonder: read pages, take one back (`withdraw`), close a thread (`close`).

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 9).
Positions, meetings, and turn words stay closed to Orion until test 2 is read.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Optional

DEFAULT_HUB_URL = "http://host.docker.internal:8080"
HUB_URL_ENV = "ORION_DIG_HUB_URL"
TURN_ID_ENV = "ORION_TURN_CORRELATION_ID"

PostFn = Callable[[str, Mapping[str, Any]], tuple[int, dict[str, Any]]]


def render(pages: list[dict[str, Any]], line: dict[str, Any] | None) -> str:
    state = (line or {}).get("state") or "off"
    at = (line or {}).get("at") or ""
    lines = [f"wonder line: {state} {at}".strip()]
    if not pages:
        lines.append("no pages yet")
        return "\n".join(lines)
    for p in pages[:20]:
        withdrawn = " (taken back)" if p.get("withdrawn_at") else ""
        pid = p.get("page_id") or ""
        lines.append(f"{p.get('created_at')} {p.get('thread_id')} [{pid}]{withdrawn}")
        lines.append(str(p.get("words") or "")[:400])
    return "\n".join(lines)


def _default_post(url: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(dict(body)).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            detail = {"detail": str(exc)}
        return exc.code, detail
    except Exception as exc:  # noqa: BLE001
        return 0, {"detail": f"unknown: {type(exc).__name__}"}


def post_wonder_action(
    action: str,
    target_id: str,
    *,
    post: Optional[PostFn] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Call Hub to withdraw a page or close a thread. Refused outside a live Orion turn."""
    env = environ if environ is not None else os.environ
    turn_id = str(env.get(TURN_ID_ENV) or "").strip()
    if not turn_id:
        return False, f"wonder {action}: refused outside a turn (no {TURN_ID_ENV})", {}
    hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
    if action == "withdraw":
        url = f"{hub}/api/wonder/pages/{target_id}/withdraw"
    elif action == "close":
        url = f"{hub}/api/wonder/threads/{target_id}/close"
    else:
        return False, f"wonder: unknown action {action}", {}
    status, payload = (post or _default_post)(url, {"turn_id": turn_id})
    if status == 200 and payload.get("ok"):
        if action == "withdraw":
            return True, f"wonder page {target_id} taken back", payload
        return True, f"wonder thread {target_id} closed", payload
    if status == 0:
        return False, f"wonder {action}: unknown (could not reach Hub)", payload
    return False, f"wonder {action}: refused ({payload.get('detail') or status})", payload
