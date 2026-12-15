"""The projects organ reads Orion's now back (CLAUDE.md integration gate; Swing B slice 2).

Organ ``projects`` (config/integration/organs.yaml). Before a project step, the step reads
``GET /temporal-self/now?organ=projects`` on orion-durable-runs and closes that read with
``POST /temporal-self/now/use``. It cites shown items that are about this project (the server keeps
at most 3). The citing ref is ``correlation:<correlation_id>``: the step id is minted only at
close, and the experience event already names that correlation. Hub puts the cited labels on the
carry prompt. The step's produced bit comes from git HEAD, never from what the now shows. Never raises.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger("orion.dig.project_now")

NOW_ORGAN = "projects"
NOW_ROUTE = "/temporal-self/now"
USE_ROUTE = "/temporal-self/now/use"
CITING_PREFIX = "correlation"
NOW_TIMEOUT_SEC = 5.0


def project_ref(project_id: str) -> str:
    return f"project:{project_id}"


def project_cites(items: Iterable[Mapping[str, Any]], project_id: str) -> list[str]:
    """Event ids of shown items about this project, in shown order. The server keeps at most 3."""
    ref = project_ref(project_id)
    out: list[str] = []
    for item in items:
        if not isinstance(item, Mapping) or not item.get("event_id"):
            continue
        refs = [str(r) for r in (item.get("related_refs") or [])] + [str(r) for r in (item.get("held_refs") or [])]
        if ref in refs or str(item.get("event_id")) == ref:
            out.append(str(item["event_id"]))
    return out


def lived_lines(items: Iterable[Mapping[str, Any]], project_id: str) -> list[str]:
    """Short labels of shown items about this project, in shown order. At most 3."""
    ref = project_ref(project_id)
    out: list[str] = []
    for item in items:
        if not isinstance(item, Mapping) or not item.get("event_id"):
            continue
        refs = [str(r) for r in (item.get("related_refs") or [])] + [str(r) for r in (item.get("held_refs") or [])]
        if ref not in refs and str(item.get("event_id")) != ref:
            continue
        label = " ".join(str(item.get("label") or item.get("event_id") or "").split())
        if label:
            out.append(label[:180])
        if len(out) >= 3:
            break
    return out


def read_project_now(base_url: str, *, project_id: str, step_ref: str, http: Any = None) -> Optional[dict]:
    """Read the now for one project step and close it with cites about that project.

    ``step_ref`` is the carry correlation id. The citing ref is ``correlation:<step_ref>``.
    Returns a summary (including ``lived`` labels), or None when the now could not be read
    (no URL, durable-runs down, a non-200).
    """
    root = str(base_url or "").strip().rstrip("/")
    if not root or not str(project_id or "").strip():
        return None
    if http is None:
        import requests as http  # noqa: N812 -- the module stands in for a client object
    run_ref = f"{CITING_PREFIX}:{step_ref}"
    held = project_ref(project_id)
    try:
        resp = http.get(f"{root}{NOW_ROUTE}", params={"organ": NOW_ORGAN, "run_ref": run_ref, "held": held},
                        timeout=NOW_TIMEOUT_SEC)
        if resp.status_code != 200:
            logger.info("project_now_unavailable project_id=%s status=%s", project_id, resp.status_code)
            return None
        now = resp.json() or {}
    except Exception as exc:  # noqa: BLE001
        logger.info("project_now_unavailable project_id=%s err=%s", project_id, type(exc).__name__)
        return None
    shown_id = now.get("shown_id")
    items = now.get("items") or []
    cites = project_cites(items, project_id)
    status = None
    if shown_id:
        try:
            r = http.post(f"{root}{USE_ROUTE}",
                          json={"shown_id": shown_id, "citing_ref": run_ref, "cites": cites},
                          timeout=NOW_TIMEOUT_SEC)
            status = r.status_code
        except Exception as exc:  # noqa: BLE001
            logger.info("project_now_use_failed project_id=%s err=%s", project_id, type(exc).__name__)
    lived = lived_lines(items, project_id)
    logger.info("project_now_read project_id=%s shown_id=%s items=%d cites=%d use_status=%s",
                project_id, shown_id, len(items), len(cites), status)
    return {"shown_id": shown_id, "items": len(items), "cites": cites, "lived": lived, "use_status": status}
