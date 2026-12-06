"""The goal producer reads Orion's now back (CLAUDE.md integration gate; act consequence bets Patch 2, #3953).

Organ ``field_goals`` (config/integration/organs.yaml). Once per NEW goal episode (the producer starts wanting a
target, ``app/worker.py _goal_episode_started``), the producer reads ``GET /temporal-self/now?organ=field_goals`` on
orion-durable-runs and closes that read with ``POST /temporal-self/now/use``. It cites the shown items whose kind is
one of the target's ``now_evidence_kinds`` (config/goals/act_targets.yaml; world:chat -> chat_turn: the turns the
want is about). A target with no evidence kinds is not read for at all (the worker checks ``has_now_evidence`` first):
such a read could only ever close with no cites.

Nothing the producer does depends on what the now shows: its failure discount comes from field_goal_episode
(``AttentionRuntimeStore.load_goal_failure_discounts``), because the now shows at most 2 items per organ and never the
reader's own organ, so it cannot carry the producer's own verdict history. Never raises.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger("orion.attention.runtime.goal_now")

NOW_ORGAN = "field_goals"
NOW_ROUTE = "/temporal-self/now"
USE_ROUTE = "/temporal-self/now/use"
CITING_PREFIX = "field_goal"
NOW_TIMEOUT_SEC = 5.0

_TARGETS: Optional[dict] = None


def _act_targets() -> dict:
    """config/goals/act_targets.yaml, loaded once. A missing or bad file reads as no evidence kinds (cites none)."""
    global _TARGETS
    if _TARGETS is None:
        try:
            from orion.attention.field_attention.goal_verdict import load_act_targets

            _TARGETS = load_act_targets()
        except Exception as exc:  # noqa: BLE001 -- a config problem must not cost the goal
            logger.warning("goal_now_act_targets_unreadable error=%s", type(exc).__name__)
            _TARGETS = {}
    return _TARGETS


def has_now_evidence(target_id: str, targets: Optional[dict] = None) -> bool:
    """True when the target names now_evidence_kinds, so a read of the now can cite something about it."""
    target = (targets if targets is not None else _act_targets()).get(target_id)
    return bool(target is not None and target.now_evidence_kinds)


def evidence_cites(items: Iterable[Mapping[str, Any]], kinds: Iterable[str]) -> list[str]:
    """Event ids of the shown items of the evidence kinds, in shown order. The server keeps at most 3."""
    wanted = set(kinds)
    return [str(i["event_id"]) for i in items
            if isinstance(i, Mapping) and i.get("event_id") and i.get("source_kind") in wanted]


def read_goal_now(base_url: str, *, artifact_id: str, target_id: str, targets: Optional[dict] = None,
                  http: Any = None) -> Optional[dict]:
    """Read the now for one new goal episode and close it with its cites. Returns a summary, or None when the now
    could not be read (no URL, durable-runs down, a non-200)."""
    root = str(base_url or "").strip().rstrip("/")
    if not root:
        return None
    if http is None:
        import requests as http  # noqa: N812 -- the module stands in for a client object
    run_ref = f"{CITING_PREFIX}:{artifact_id}"
    try:
        resp = http.get(f"{root}{NOW_ROUTE}", params={"organ": NOW_ORGAN, "run_ref": run_ref},
                        timeout=NOW_TIMEOUT_SEC)
        if resp.status_code != 200:
            logger.info("goal_now_unavailable artifact_id=%s status=%s", artifact_id, resp.status_code)
            return None
        now = resp.json() or {}
    except Exception as exc:  # noqa: BLE001
        logger.info("goal_now_unavailable artifact_id=%s err=%s", artifact_id, type(exc).__name__)
        return None
    shown_id = now.get("shown_id")
    items = now.get("items") or []
    target = (targets if targets is not None else _act_targets()).get(target_id)
    cites = evidence_cites(items, target.now_evidence_kinds if target is not None else ())
    status = None
    if shown_id:
        try:
            r = http.post(f"{root}{USE_ROUTE}", json={"shown_id": shown_id, "citing_ref": run_ref, "cites": cites},
                          timeout=NOW_TIMEOUT_SEC)
            status = r.status_code
        except Exception as exc:  # noqa: BLE001
            logger.info("goal_now_use_failed artifact_id=%s err=%s", artifact_id, type(exc).__name__)
    logger.info("goal_now_read artifact_id=%s field_target_id=%s shown_id=%s items=%d cites=%d use_status=%s",
                artifact_id, target_id, shown_id, len(items), len(cites), status)
    return {"shown_id": shown_id, "items": len(items), "cites": cites, "use_status": status}
