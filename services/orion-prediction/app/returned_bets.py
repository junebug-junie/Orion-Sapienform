"""Did bringing a lost bet back to its belief do anything? Counted by code, once.

Design: docs/superpowers/specs/2026-12-23-lost-bets-return-to-beliefs-design.md. Rules and thresholds, fixed before
the first bet returned: orion/curiosity/returned_bets.py (``judge_returns``).

Runs in the finding-bet pass (app/finding_bets.py). When the first ten fair tries are more than 7 days old, it
stores ONE prediction_effect_estimate row, which Orion's read role reads and the chronicle turns into one
``experiment_result`` event. If ten are not in 60 days after the first, one interim row (``too_few``) is stored under its
own id, and the final row still follows when they are. claim_kind is 'observational_effect': nothing was randomised. Later passes see the final
row and stop. It removes nothing: taking the note away would be its own pull request.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta

from orion.curiosity.returned_bets import RETURNED_BETS_ESTIMATOR, judge_returns, verdict_summary

logger = logging.getLogger("orion-prediction.returned_bets")

VERDICT_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{RETURNED_BETS_ESTIMATOR}:v1"))
INTERIM_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{RETURNED_BETS_ESTIMATOR}:v1:interim"))
NAMING_WINDOW = timedelta(days=14)   # how often bets name a belief is read over the last two weeks


def check_returned_bets(store, now: datetime) -> dict:
    """The count so far (for /health), writing the answer on the pass that completes it."""
    if store.effect_exists(VERDICT_ID):
        return {"answered": True}
    bets = store.named_finding_bets()
    outcomes = store.run_outcomes_since(min(b["settled_at"] for b in bets)) if bets else []
    found = judge_returns(bets, outcomes, now)
    naming = store.finding_bet_naming(now - NAMING_WINDOW)
    progress = {"answered": False, **{k: found[k] for k in ("returned", "never_shown")}, **naming}
    interim = found["verdict"] == "too_few"
    if found["verdict"] is None or (interim and store.effect_exists(INTERIM_ID)):
        return progress
    summary = verdict_summary(found, naming)
    store.insert_effect({
        "estimate_id": INTERIM_ID if interim else VERDICT_ID, "action": "curiosity.lost_bet_return", "series_id": "belief_tested_again_7d",
        "claim_kind": "observational_effect", "effect": None, "ci_lo": None, "ci_hi": None, "p_value": None,
        "n": found["returned"], "created_at": now,
        "details": {"estimator": RETURNED_BETS_ESTIMATOR, "summary": summary, **found, **naming}})
    logger.info("returned_bets_answered %s", summary)
    return {**progress, "answered": not interim}
