"""What the replicant writes when it answers Prime, read by the lane that brings an objection back to attention
(orion/attention/reactions.py). A new wording here must not silence that lane."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.replica_loop import ReplicaRuntime, reply_close_note
from orion.attention.reactions import build_reactions, replica_objections, replies_unread

FOCUS = "11111111-2222-4333-8444-555555555555"


@pytest.mark.parametrize("stance, delivered, reactions", [
    ("challenge", True, 1), ("refuse", True, 1), ("refuse", False, 0), ("support", True, 0), (None, False, 0)])
def test_the_real_close_note_is_read(stance, delivered, reactions):
    now = datetime.now(timezone.utc)
    note = ReplicaRuntime._thought_close_note(None, f"woke: Prime's new focus {FOCUS} (act act_1)",
                                           reply_close_note("focus", FOCUS, stance=stance, delivered=delivered))
    rows = [{"event_id": "replica_thought:reply", "at": now, "label": note, "verdict": None, "related_refs": ["act:act_2"]}]
    if stance:
        rows.append({"event_id": "replica_thought:answer", "at": now, "label": f"{stance}: it repeats a question. | focus {FOCUS} | recorded",
                     "verdict": stance, "related_refs": ["act:act_3", f"curiosity_focus:{FOCUS}"]})
    assert replies_unread(rows) == 0 and len(build_reactions(replica_objections(rows)).found) == reactions
