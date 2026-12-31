"""Which experience outcomes the Inner Sky draws as trouble. Pure: no settings, no I/O, so the page route, the
feed eval (services/orion-hub/evals/run_inner_sky_feed_eval.py) and the trail resolver (``dig sky`` too) read
the one table. Moved here from services/orion-hub/scripts/inner_sky_verdicts.py so ``dig`` can import it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

# What a row's own verdict says happened, for the page's colour: "red" = broken, "amber" = a problem while things
# still work, None = normal (a guard that did not fire, a gate doing its job, a choice not to act). Only words in
# these tables are coloured; any other verdict stays neutral and the eval lists it (run_inner_sky_feed_eval.py),
# so a new outcome word is sorted on purpose rather than painted by guess.
VERDICT_SEVERITY: dict[str, str] = {
    "critical": "red",
    "broken": "red",
    "degraded": "amber",
    "claim_upheld=false": "amber",
    "refused": "amber",
    "unavailable": "amber",
    "miscalibrated": "amber",
    "unreliable": "amber",
    "abandoned": "amber",
    # pursuit_moment: a due turn got no place for a day. The house held Orion back; Orion did not choose it
    "starved": "amber",
    # intention_close (integration patch 7a): a promise Prime took on was not carried
    "not_produced": "amber",
}
# Verdicts that carry a reason after a fixed head (reading_turn): the head decides.
VERDICT_SEVERITY_PREFIX: dict[str, str] = {
    "no_read_evidence": "amber",   # reading found nothing to read (bare, or ":<reason>")
    "no producer close": "amber",  # reading never closed within its horizon
    "late:": "amber",              # reading finished, late ("late:<N>s stage1_completed")
}
VERDICT_NORMAL = frozenset({
    "not_crossed", "crossed", "claim_upheld=true", "granted", "stage1_completed", "decayed_unattended", "resolved",
    "acted", "dismissed", "asked", "produced", "reliable", "absent", "present", "recent", "unknown",
    # expectation_verdict: a prediction checked against what happened; being wrong is learning, not breakage
    "confirmed", "disconfirmed", "unscored",
    # dream_day: a quiet day left nothing to keep
    "no_lasting_trace",
    # personality_choice (integration patch 7a): Prime chose an option, or chose to wait; both are normal
    "chose", "declined_all",
    # goal_episode (act consequence bets Patch 2): a want's acts landed, did not land, or could not be graded. An
    # outcome of wanting, not breakage. "failed" is neutral unless the row set a live cut on attention; see
    # VERDICT_SEVERITY_WHEN_LIVE.
    "completed", "failed", "void",
    # replica_thought (issue #4257): the curiosity replica's answer to Prime. Supporting, challenging and refusing are
    # all its normal work, not breakage.
    "support", "challenge", "refuse",
    # body_change_review: Orion wrote an impact, or the brief is a code record. Neither is breakage.
    "impact", "code_record",
    # orion_want: Orion said, changed or let go of a want
    "spoke", "changed", "dropped",
    # feeling_transition: a mood moving is not a fault, whichever way it moves
    "onset", "escalation", "valence_up", "valence_shift", "stagnation", "recovered",
    # finding_bet: a bet about a finding held or missed; like expectation_verdict, a miss is learning
    "held", "missed",
    # chore and letter_chore: offered, taken, or nothing needed. "unclear" stays unsorted: the run's end is not known
    "offered", "taken", "nothing_to_fix",
    # camera_switch
    "on", "off",
    # an action_outcome whose act Orion is being asked about today: its mark is covered until they answered, whichever way it went
    "covered_while_looking_back",
    # camera_answer: the picture held the answer, or it did not. Neither is breakage; a look that failed leaves no row
    "answered", "cannot_tell",
    # pursuit_moment: what Orion chose, and what followed. Letting go, pausing and being stopped are endings, not breakage
    "opened", "picked_up", "turn_ended", "waiting", "paused", "finished", "let_go", "stopped",
})
# Verdicts whose colour depends on the row (Orion r4 on #4106): a goal_episode "failed" is amber once the payload says
# discount_shadow is False and failure_discount_after is above 0 (the failure set a cut on attention). It is neutral in
# shadow, unrecorded, or with no cut set: a first or second miss changes nothing (Orion r2 on PR #5980).
VERDICT_SEVERITY_WHEN_LIVE: dict[str, str] = {"failed": "amber"}

# prediction_surprise "crossed": a forecast line was really passed. The "shed" line (the critical heat line, 34 C in the
# cabinet) is trouble; "experiment_guard" (32 C) only says an experiment may not start now, so it stays neutral.
TROUBLE_LINES = ("shed",)  # a tuple: a payload value of any type can be compared, a set would need it hashable
# Normal words that say nobody could tell. They colour nothing, and they are no proof that a part is well.
VERDICT_NOT_JUDGED = frozenset({"unknown", "void", "unscored", "covered_while_looking_back"})


def _crossed_trouble(v: str, payload: Any) -> bool:
    return v == "crossed" and isinstance(payload, Mapping) and payload.get("name") in TROUBLE_LINES


def _live(payload: Any) -> bool:
    if not isinstance(payload, Mapping) or payload.get("discount_shadow") is not False:
        return False
    cut = payload.get("failure_discount_after")
    return isinstance(cut, (int, float)) and cut > 0


def severity_of(verdict: Any, payload: Any = None) -> Optional[str]:
    v = str(verdict or "").strip()
    if not v:
        return None
    if v in VERDICT_SEVERITY_WHEN_LIVE and _live(payload):
        return VERDICT_SEVERITY_WHEN_LIVE[v]
    if _crossed_trouble(v, payload):
        return "amber"
    if v in VERDICT_SEVERITY:
        return VERDICT_SEVERITY[v]
    for head, sev in VERDICT_SEVERITY_PREFIX.items():
        if v.startswith(head):
            return sev
    return None


def rule_of(verdict: Any, payload: Any = None) -> tuple[str, str]:
    """(severity, the rule that fired) for a dossier's status. A verdict in no table reads normal, and the rule
    says it is unclassified, so the reader knows it was not sorted on purpose."""
    v = str(verdict or "").strip()
    if not v:
        return "normal", "no verdict on this row"
    if v in VERDICT_SEVERITY_WHEN_LIVE and _live(payload):
        return VERDICT_SEVERITY_WHEN_LIVE[v], f"{v} (discount live)"
    if _crossed_trouble(v, payload):
        return "amber", f"crossed the {payload['name']} line"
    if v in VERDICT_SEVERITY:
        return VERDICT_SEVERITY[v], v
    for head, sev in VERDICT_SEVERITY_PREFIX.items():
        if v.startswith(head):
            return sev, head.rstrip(":") + "*"
    if v in VERDICT_NORMAL:
        return "normal", v
    return "normal", f"unclassified verdict {v!r}"


def verdict_is_classified(verdict: Any) -> bool:
    v = str(verdict or "").strip()
    return not v or v in VERDICT_NORMAL or severity_of(v) is not None
