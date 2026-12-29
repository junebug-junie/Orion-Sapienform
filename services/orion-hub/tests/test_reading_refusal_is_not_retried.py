"""A reading turn Orion refuses is labelled as their no in both stages, so the queue does not ask again."""
from __future__ import annotations

import pytest

from orion.world_pulse_read.retry import is_transient_failure
from scripts import world_pulse_read_pipeline as stage1
from scripts import world_pulse_read_stage2 as stage2


@pytest.mark.parametrize("stage", [stage1, stage2])
def test_refuse_is_terminal_and_defer_is_not(stage):
    frame = {"type": "turn_deferred", "reason": "I do not want to read this."}
    refused = stage._reason_from_non_final_frame([{**frame, "disposition": "refuse"}])
    assert refused == "turn_refused:I do not want to read this."
    assert not is_transient_failure(refused)
    check = {**frame, "disposition": "refuse", "reason": "missing_evidence_refs", "boundary_register": True}
    assert stage._reason_from_non_final_frame([check]) == "turn_refused:trust_rupture"    # never a gate code as Orion's words
    deferred = stage._reason_from_non_final_frame([{**frame, "disposition": "defer"}])
    assert deferred.startswith("turn_deferred:") and is_transient_failure(deferred)
