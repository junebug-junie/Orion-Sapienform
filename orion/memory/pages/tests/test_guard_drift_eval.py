"""Flattening-guard drift eval (issue #3553). Made-up pages only."""
from __future__ import annotations

from orion.memory.pages.evals.guard_drift import score


def test_guard_catches_slow_drift_pairwise_misses_and_never_flags_honest_change():
    out = score()
    by = {r["scenario"]: r for r in out["scenarios"]}
    # One sentence a night: the guard fires the first night (a servable cite left), pairwise only once
    # the page is 10%+ shorter than the night before.
    assert by["silent_erosion"]["guard_first_night"] == 1
    assert by["quote_dropped"]["pin_rejected_night"] == 3 and by["quote_dropped"]["pairwise_first_night"] is None
    # Honest corrections and cite churn never raise a guard flag; pairwise flags the corrections.
    assert out["guard_false_flags"] == 0 and out["pairwise_false_flags"] == 1
    assert out["guard_caught"] == 4 and out["drift_total"] == 4 and out["pairwise_caught"] == 1
    # Her quote kept as plain prose is caught by the pin (Orion's review Q3); Orion's own phrase is never pinned (Q4).
    assert by["quote_flattened_to_prose"]["pin_rejected_night"] == 3
    assert by["orion_phrase_unquoted"]["pin_rejected_night"] is None and out["honest_total"] == 4
    # A claim rewritten into other words under the same cite: missing once few of its words remain.
    assert by["claim_reworded_same_cite"]["guard_first_night"] == 3
    assert by["claim_reworded_same_cite"]["pairwise_first_night"] is None
