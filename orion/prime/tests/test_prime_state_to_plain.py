"""The rollback step of issue #5156 (scripts/prime_state_to_plain.py): the older image's state had only plain sentences."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from orion.prime.state import PrimeConcernV1, PrimeNominationV1, PrimeStateV1, note_change
from scripts.prime_state_to_plain import plain

T0 = datetime(2026, 12, 16, tzinfo=timezone.utc)


def test_records_become_sentences_and_nothing_else_changes():
    state = PrimeStateV1(
        concerns=[PrimeConcernV1(concern_id="c1", text="held", opened_at=T0, last_evidence_at=T0)],
        open_nominations=[PrimeNominationV1(act_id="a", thought_id="t", focus_id="f", question="q", why="w", arm="treated",
                                            opened_at=T0, run_id="curiosity:1")], pending_dropped=2)
    state = note_change(state, "a concern faded", code="concern_faded", ref="prime_concern:c1", at=T0)
    new = json.loads(state.model_dump_json())
    old = plain(new)
    assert old["pending_changes"] == ["a concern faded"] and "pending_dropped" not in old
    assert "run_id" not in old["open_nominations"][0] and old["concerns"] == new["concerns"]
    PrimeStateV1.model_validate(old)
