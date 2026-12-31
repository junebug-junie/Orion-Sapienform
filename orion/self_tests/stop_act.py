"""Orion's stop of a test on their own mind, as an act on their ledger. ``dig self-test stop`` files it, Hub reads it.

No reason is asked. A test that ended cannot be stopped, and a stopped test does not start again."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

ACTOR = "orion.self_test_stop"
OBJECT_PREFIX = "self_test:"
BASIS = "artifact_produced = Orion's stop of a test on their own mind reached the act ledger; Hub reads it before the next draw"

# The open tests Orion stopped. The time keeps an act of an older test with the same name out.
STOPPED_BY_ORION_SQL = f"""
SELECT t.test_id FROM orion_self_test t
WHERE t.ended_at IS NULL AND EXISTS (
    SELECT 1 FROM grammar_acts a WHERE a.verb = 'regulate' AND a.actor = '{ACTOR}'
      AND a.object_ref = '{OBJECT_PREFIX}' || t.test_id AND a.opened_at >= t.created_at)"""


def stop_act_events(test_id: str, *, now: datetime, session_id: Optional[str], key: Optional[str] = None) -> tuple[str, list[Any]]:
    """The two events of one stop (opened and closed at once)."""
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    act = build_act(actor=ACTOR, verb="regulate", key=key or uuid.uuid4().hex, object_ref=OBJECT_PREFIX + test_id, test_before=OBJECT_PREFIX + "stop",
                    **act_signal_for("regulate", ACTOR, horizon_sec=60.0, basis=BASIS))
    common = dict(source_service=ACT_SOURCE_SERVICE, source_component="dig.self_test", session_id=session_id)
    return act.act_id, [act_opened_event(act, at=now, **common),
                        act_closed_event(act, produced=True, note=f"stopped the test {test_id} on my own mind", at=now, **common)]
