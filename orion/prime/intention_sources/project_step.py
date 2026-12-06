"""Stub intention adapter for project steps (safe-sandbox Swing B thin slice).

Registers the seam so ``scripts/check_integration_seam.py`` sees organ ``projects`` with
``intention_sources: [project_step]``. Full adapt/fetch for governor project turns is the next
patch; ``adapt`` refuses take-on until then.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional, Union

from orion.schemas.intention import IntentionSourceV1

PREFIX = "project:"
SOURCE = "project_step"
HORIZON_SEC = 7 * 24 * 3600  # one week; real cadence lands with step turns


def project_id(event_ref: str) -> str:
    return event_ref[len(PREFIX):]


def horizon_from(opened_at: datetime) -> datetime:
    return opened_at + timedelta(seconds=HORIZON_SEC)


async def fetch(_conn: Any, _event_ref: str) -> Optional[dict[str, Any]]:
    """No project-step rows yet in this thin slice."""
    return None


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str) -> Union[IntentionSourceV1, str]:
    del row, why
    return (
        f"project step for {project_id(event_ref)!r} is not wired yet: Swing B thin slice only opens "
        "folders and orion_project rows; governor project turns land in the next patch"
    )


def take_on_refusal(_concern: Any) -> Optional[str]:
    return (
        "project steps are not take-on-able yet (Swing B thin slice: dig project open/list/close only)"
    )


__all__ = [
    "HORIZON_SEC", "PREFIX", "SOURCE", "adapt", "fetch", "horizon_from", "project_id", "take_on_refusal",
]
