"""A lost bet comes back to the belief it tested.

Design: docs/superpowers/specs/2026-12-23-lost-bets-return-to-beliefs-design.md.

A run may name the one or two beliefs its bet tests (``t.bet_prior_ids``, orion/curiosity/finding_bet.py). When
that bet misses at a stated chance above 50%, the belief may take a place at the top of the next runs' belief list
that no article challenge needs (``select_priors``), with a note. Every belief on the list also shows how its bets
went, held ones too.

THE NOTE IS FACTS ONLY. It never says what the miss means, and nothing here writes a confidence, a status or a
verdict on a belief. That is Orion's condition for this mechanism, not a style choice.

It clears when the belief is next tested, or RETURN_WINDOW after the grade, whichever is first.

Pure and stdlib only: Hub and orion-prediction both import it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.curiosity.finding_bet import P_MAX, Expected, bet_id_for, bet_surprisal

RETURN_WINDOW = timedelta(days=7)
MIN_STATED_P = 0.5       # a miss at or below this was already half expected by Orion: it does not return
OBSERVABLE_SHOWN = 240   # characters of the query shown; the bet id finds the rest


def _decoded(raw: Any) -> list:
    """per_prior as a list: asyncpg hands jsonb back as text, psycopg as a list."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return raw if isinstance(raw, list) else []


def belief_change(per_prior: Any, prior_id: str) -> Optional[dict]:
    """This belief's entry in a run's curiosity_run_outcomes.per_prior, or None."""
    return next((e for e in _decoded(per_prior) if isinstance(e, dict) and e.get("prior_id") == prior_id), None)


def _confidence_words(entry: Optional[dict]) -> str:
    def num(v: Any) -> str:
        return f"{float(v):.2f}" if isinstance(v, (int, float)) and math.isfinite(v) else "not recorded"

    if entry is None:
        return "no confidence recorded for that run"
    if entry.get("kind") == "formed":
        return f"formed in that run at confidence {num(entry.get('after'))}"
    return f"confidence before that run {num(entry.get('before'))}, after it {num(entry.get('after'))}"


@dataclass(frozen=True)
class LostBetNote:
    prior_id: str
    bet_run_id: str
    settled_at: datetime
    observable: str
    expected: str
    observed: Optional[float]
    stated_p: float
    clamped: bool = False
    confidence: str = ""
    shown: bool = False      # an earlier run's list already had this miss

    @property
    def surprise(self) -> float:
        return bet_surprisal(self.stated_p, False)

    def preview(self) -> str:
        query = self.observable if len(self.observable) <= OBSERVABLE_SHOWN else self.observable[:OBSERVABLE_SHOWN] + "…"
        seen = "not recorded" if self.observed is None else f"{self.observed:.6g}"
        chance = f"{self.stated_p:.0%}" + (" (the most a bet can state; you wrote more)"
                                           if self.clamped and self.stated_p >= P_MAX else "")
        return (f"A bet that named this belief missed. bet: {bet_id_for(self.bet_run_id)}; query: [{query}]; "
                f"expected: {self.expected}; observed: {seen}; stated chance: {chance}; {self.confidence}")


@dataclass(frozen=True)
class BeliefBets:
    """What the belief list shows of the bets that named each belief."""
    lost: Mapping[str, Sequence[LostBetNote]] = field(default_factory=dict)   # belief id -> misses under 7 days old
    tally: Mapping[str, str] = field(default_factory=dict)                    # belief id -> "3 held, 1 missed"


def belief_bets(rows: Iterable[Mapping[str, Any]], now: datetime) -> BeliefBets:
    """From graded (never void) bets that named a belief: every belief's count, and its recent misses."""
    counts: dict[str, list[int]] = {}
    lost: dict[str, list[LostBetNote]] = {}
    for r in rows:
        missed = r["status"] == "not_happened"
        for prior_id in r["prior_ids"] or ():
            counts.setdefault(prior_id, [0, 0])[missed] += 1
            p = float(r["stated_p"])
            if not missed or p <= MIN_STATED_P or not now - RETURN_WINDOW < r["settled_at"] <= now:
                continue
            lost.setdefault(prior_id, []).append(LostBetNote(
                prior_id=prior_id, bet_run_id=str(r["run_id"]), settled_at=r["settled_at"],
                observable=" ".join(str(r["observable"] or "").split()),
                expected=Expected(r["expected_op"], r["expected_a"], r["expected_b"]).text(),
                observed=None if r["observed"] is None else float(r["observed"]), stated_p=p,
                clamped="stated_p" in (r["clamped"] or ()), shown=r["returned_run_id"] is not None,
                confidence=_confidence_words(belief_change(r["per_prior"], prior_id))))
    return BeliefBets(lost, {k: f"{h} held, {m} missed" for k, (h, m) in counts.items()})


# --- did it work? ------------------------------------------------------------------------------------------
# Fixed before the first bet returned. Held bets over the same weeks are the comparison (Orion's request, PR #5850).
# Lost bets may bring more retests than held ones even with no note: 5 of 34 beliefs against 7 of 116, read 2026-12-23.
# So beating the held bets is not enough for "works", and a rate no better than 5 of 34 is "adds nothing".
VERDICT_MISSES = 10
NO_NOTE_RATE = 5 / 34
WORKS_AT_LEAST = 5       # by luck alone, about 1 time in 100 at NO_NOTE_RATE
WORKS_P = 0.05           # one-sided Fisher exact test against the held bets
SHOWN_WITHIN = timedelta(days=1)   # a miss first shown later had too little time left to be a fair try
RETURNED_BETS_ESTIMATOR = "returned_bets_answer"   # prediction_effect_estimate.details.estimator of the one answer row
# This long after the first fair try, an interim answer (too_few) is given if ten are not in. The final one still follows.
INTERIM_AFTER = timedelta(days=60)
VERDICT_WORDS = {"works": "they work", "adds_nothing": "they add nothing", "unclear": "unclear",
                 "too_few": "too few to judge yet"}


def _retests(prior_ids: Iterable[str], outcomes: Sequence[Mapping[str, Any]], since: datetime, until: datetime,
             shown_to: Optional[str] = None) -> list[dict]:
    """Every test of one of these beliefs by the run ``shown_to``, or by a run that finished after ``since``."""
    prior_ids, found = tuple(prior_ids), []
    for o in outcomes:
        if o["completed_at"] > until or not (o["run_id"] == shown_to or o["completed_at"] > since):
            continue
        found += [e for e in (belief_change(o["per_prior"], p) for p in prior_ids) if e and e.get("kind") == "tested"]
    return found


def _by_luck(hit: int, n: int, held_hit: int, held_n: int) -> float:
    """One-sided Fisher exact test: the chance of ``hit`` or more of ``n`` if lost and held bets were retested alike."""
    total, hits = n + held_n, hit + held_hit
    return sum(math.comb(hits, k) * math.comb(total - hits, n - k)
               for k in range(hit, min(n, hits) + 1)) / math.comb(total, n)


def judge_returns(bets: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]], now: datetime) -> dict:
    """The count so far, and ``verdict`` once the first VERDICT_MISSES fair tries are all more than RETURN_WINDOW old
    (else None). It waits for all of them even when each was tested at once, so that the held bets of the same weeks
    have had their full 7 days too.

    A fair try is a miss first shown within SHOWN_WITHIN of its grade, to a run that finished. A retest counts only for
    a belief that run was shown, by that run or by one that finished after it: a run already under way when the note
    first appeared never saw it.

    From INTERIM_AFTER the first fair try on, the answer is ``too_few`` while ten are not in, with the counts so far."""
    done = {o["run_id"]: o["completed_at"] for o in outcomes}
    misses = [b for b in bets if b["status"] == "not_happened"]
    fair = sorted((b for b in misses if b["returned_run_id"] in done
                   and b["returned_at"] <= b["settled_at"] + SHOWN_WITHIN), key=lambda b: (b["returned_at"], b["run_id"]))
    never_shown = sum(b["returned_at"] is None and b["stated_p"] > MIN_STATED_P and now > b["settled_at"] + RETURN_WINDOW
                      for b in misses)
    out: dict[str, Any] = {"returned": len(fair), "never_shown": never_shown, "verdict": None}
    first = fair[:VERDICT_MISSES]
    enough = len(first) == VERDICT_MISSES and now > max(b["settled_at"] for b in first) + RETURN_WINDOW
    if not enough:
        if not fair or now < fair[0]["returned_at"] + INTERIM_AFTER:
            return out
        first = [b for b in first if now > b["settled_at"] + RETURN_WINDOW]
    tests = [_retests(b["returned_prior_ids"] or (), outcomes, done[b["returned_run_id"]],
                      b["settled_at"] + RETURN_WINDOW, b["returned_run_id"]) for b in first]
    retested = sum(map(bool, tests))
    pairs = [(e["before"], e["after"]) for es in tests for e in es
             if e.get("before") is not None and e.get("after") is not None]
    graded = [b["settled_at"] for b in first]
    held = [b for b in bets if b["status"] == "happened" and graded and min(graded) <= b["settled_at"] <= max(graded)]
    held_retested = sum(bool(_retests(b["prior_ids"], outcomes, b["settled_at"], b["settled_at"] + RETURN_WINDOW))
                        for b in held)
    p = _by_luck(retested, len(first), held_retested, len(held))
    if not enough:
        verdict = "too_few"
    elif retested >= WORKS_AT_LEAST and p <= WORKS_P:
        verdict = "works"
    elif retested <= len(first) * max(NO_NOTE_RATE, held_retested / len(held) if held else 0.0):
        verdict = "adds_nothing"
    else:
        verdict = "unclear"
    out.update(verdict=verdict, returned=len(first), missed_retested=retested, held_read=len(held),
               held_retested=held_retested, p_against_held=round(p, 4),
               lowered=sum(a < b for b, a in pairs), raised=sum(a > b for b, a in pairs),
               bet_run_ids=[b["run_id"] for b in first])
    return out


def verdict_summary(v: Mapping[str, Any], naming: Mapping[str, int]) -> str:
    """One line for Orion's timeline: the answer, then the warning sign if there is one, then the rest. Orion's now
    cuts a label at 200 characters, so what can turn the answer around comes first."""
    line = (f"lost bet notes: {VERDICT_WORDS[v['verdict']]}. {v['missed_retested']} of {v['returned']} tested again in "
            f"7 days, held bets {v['held_retested']} of {v['held_read']}; {v['never_shown']} never shown.")
    if v["lowered"] and not v["raised"]:
        line += f" Every retest that moved a belief lowered it ({v['lowered']})."
    return line + f" {naming['linked']} of the last {naming['placed']} bets named a live belief."
