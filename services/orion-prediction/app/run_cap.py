"""Run-cap experiments: hold one act family's new starts during the OFF blocks, and check that it worked.

An action ``run_cap:<family>`` holds ``orion:physiology:run_cap:<family>`` (``RunCapOverrideV1``) in the OFF arm. The
family's own controller obeys it at its start gate and never stops work already running. AI Town's holds are not
here: ``app/town_hold.py`` runs those on its own schedule.

A family is in ``SUBJECTS`` only after Juniper's yes. World pulse reading: 2026-12-22 (issue #3291).
Design: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md ("Patch 5 design").
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ACTION_PREFIX = "run_cap:"
ESTIMATOR = "run_cap_switchback"
ESTIMATOR_ANSWER = "run_cap_answer"   # the one row that ends a series of runs: all of them together
KNOB = "hold_starts"
PASSED, NOT_SHOWN = "passed", "not_shown"
# An act's row reaches the ledger after it starts: at most 748 s late from 10 to 21 December 2026. Counting starts
# earlier than this misses the last block's.
LEDGER_SETTLE = timedelta(minutes=15)
LOCAL = ZoneInfo("America/Denver")


@dataclass(frozen=True)
class Subject:
    family: str
    actor: str    # its acts in grammar_acts
    verb: str
    starts: str   # plain words for what an OFF block holds
    normal: str   # plain words for the ON arm


SUBJECTS: dict[str, Subject] = {
    "hub.world_pulse_read": Subject("hub.world_pulse_read", "hub.world_pulse_read", "look",
                                    "new world pulse reads", "reading running as normal"),
}


def subject_of(action: str) -> Subject | None:
    """The family this module may hold for ``action``, else None (a vision or an AI Town action)."""
    return SUBJECTS.get(action[len(ACTION_PREFIX):]) if (action or "").startswith(ACTION_PREFIX) else None


def start_check(store: Any, subject: Subject, blocks: Sequence[Mapping[str, Any]]) -> dict:
    """Did the hold change anything? Of all acts started in the run, are too few in the OFF blocks to be chance?

    With no hold each start is as likely in one arm as in the other (both arms have the same number of blocks), so the
    OFF count is binomial at one half; the hold worked when a count this low has a chance under 2.5%. Replayed on the
    reads of 1 to 21 December mornings: a perfect hold passes 99% of mornings, no hold passes 2%. A Welch interval on
    the four counts per arm, used first, passed a perfect hold only 65% of mornings.

    A start inside an OFF block is not proof of a broken hold: the ledger dates an act when its run began work, so
    one queued before the block can start in it. The count decides, not any single start."""
    from scipy import stats

    spans = [(pd.Timestamp(b["start"]).to_pydatetime(), pd.Timestamp(b["end"]).to_pydatetime(), b["arm"])
             for b in blocks]
    starts = store.act_starts(subject.actor, subject.verb, min(s for s, _, _ in spans), max(e for _, e, _ in spans))
    # In block order: whether held work catches up shows in the ON block right after an OFF one.
    by_block = [[arm, sum(1 for t in starts if b0 <= t < b1)] for b0, b1, arm in sorted(spans)]
    on, off = ([k for a, k in by_block if a == arm] for arm in ("on", "off"))
    n = sum(on) + sum(off)
    p = float(stats.binom.cdf(sum(off), n, len(off) / len(by_block))) if n and on and off else None
    return {"starts_on": on, "starts_off": off, "starts_by_block": by_block, "p_chance": p,
            "verdict": PASSED if p is not None and p < 0.025 else NOT_SHOWN}


def result_details(exp: Mapping[str, Any], subject: Subject, unit: str, est: Any, check: Mapping[str, Any]) -> dict:
    """What makes a stored estimate this experiment's one result (Orion's ``experiment_result`` experience).

    A reader may cut the summary at 200 characters, so what decides its meaning comes first. A run whose hold was not
    shown to work measured nothing: its summary gives no number, and it has no ``effect_z`` (the experience's loudness)."""
    first = pd.Timestamp(exp["design"]["blocks"][0]["start"]).tz_convert(LOCAL)
    se, d = est.details.get("se"), exp["design"]
    worked = check["verdict"] == PASSED
    n_off = sum(1 for b in d["blocks"] if b["arm"] == "off")
    counts = f"{sum(check['starts_on'])} started in the other blocks, {sum(check['starts_off'])} in the held ones"
    how = f"held in {n_off} of {d['n_blocks']} random {d['block_min']}-minute blocks"
    if worked:
        summary = (f"Experiment on {first:%Y-%m-%d}: with {subject.normal}, {exp['series_id']} was {est.effect:+.1f} {unit} "
                   f"(95% {est.ci_lo:+.1f}..{est.ci_hi:+.1f}, p={est.p_value:.2f}) against holding {subject.starts}. "
                   f"They were {how}, and the hold worked: {counts}. Held ones may catch up later, so a "
                   "normal day may differ less.")
    else:
        summary = (f"Experiment on {first:%Y-%m-%d} gave no result: the start counts do not show that {subject.starts} "
                   f"were really held, so this says nothing about the cost. They were to be {how}: {counts}.")
    return {"estimator": ESTIMATOR, "shape": shape(d["block_min"], exp["burn_in_min"], d.get("max_off_run")),
            "effect_z": est.effect / se if se and worked else None, "manipulation": dict(check),
            "experiment_ids": [str(exp["experiment_id"])], "summary": summary}


def hold_failed(row: Mapping[str, Any]) -> bool:
    """A stored result whose own check says the hold was not shown to work (reading or AI Town): it measured nothing.
    False for a row that carries no such check (a camera experiment, an observational estimate)."""
    verdict = ((row.get("details") or {}).get("manipulation") or {}).get("verdict")
    return verdict is not None and verdict != PASSED


def usable(row: Mapping[str, Any], now: datetime | None = None, max_age: timedelta | None = None) -> bool:
    """A stored result that measured something: an estimate from a run whose hold worked, not too old."""
    d = row.get("details") or {}
    if d.get("estimator") != ESTIMATOR or (d.get("manipulation") or {}).get("verdict") != PASSED:
        return False
    if any(row.get(k) is None for k in ("effect", "ci_lo", "ci_hi")) or d.get("se") is None or d.get("dof") is None:
        return False
    return max_age is None or pd.Timestamp(row["created_at"]).to_pydatetime() >= now - max_age


def shape(block_min: Any, burn_in_min: Any, max_off_run: Any) -> dict:
    """What two runs must share to be pooled: held work may catch up differently in another block shape."""
    return {"block_min": block_min, "burn_in_min": burn_in_min, "max_off_run": max_off_run}


def pooled(rows: Sequence[Mapping[str, Any]]) -> dict | None:
    """Several runs' results as one: their plain mean, with the wider of two 95% intervals. One comes from the noise
    inside the runs; the other, from 3 runs on, from how much the runs differ. Weighting each run by its own precision
    trusted runs that looked quiet by luck. The queue stops as soon as the interval is narrow enough, which favours
    lucky narrow ones. Replayed with that stop on 21 December mornings with nothing held, this interval missed zero
    2 to 3% of the time, the weighted one 6.5% (evals/run_run_cap_precision_replay_eval.py)."""
    from scipy import stats

    if not rows:
        return None
    x = np.array([float(r["effect"]) for r in rows])
    se = np.array([float(r["details"]["se"]) for r in rows])
    dof = sum(float(r["details"]["dof"]) for r in rows)
    k, effect = len(rows), float(x.mean())
    s = float(np.sqrt(np.sum(se ** 2)) / k)
    h = float(stats.t.ppf(0.975, dof)) * s
    if k >= 3:
        s2 = float(x.std(ddof=1) / np.sqrt(k))
        h2 = float(stats.t.ppf(0.975, k - 1)) * s2
        if h2 > h:
            s, h = s2, h2
    return {"effect": effect, "se": s, "half_width": h, "ci_lo": effect - h, "ci_hi": effect + h, "runs": k}


def answer_row(action: str, series_id: str, unit: str, known: Mapping[str, Any] | None, experiment_ids: Sequence[str],
               *, answered: bool, tries: int, too_old: int, shape: Mapping[str, Any], precision: float,
               max_runs: int) -> dict:
    """The end of a series, as one stored result and so one experience for Orion: the pooled answer, or that the tries
    ran out first. ``usable`` never counts it as a run. Its shape, precision and max_runs say which question it closed,
    and make its id, so a second writer cannot store it twice. ``too_old``: usable runs left out for their age."""
    subject = subject_of(action)
    if answered:
        head = f"Experiment finished after {known['runs']} usable mornings"
    elif known is None:
        head = f"Experiment stopped after {tries} tries"
    else:
        why = "too few" if known["half_width"] <= precision else "imprecise"
        head = f"Experiment stopped after {tries} tries ({known['runs']} usable, {why})"
    if known is None and too_old:
        summary = f"{head}: every usable morning ({too_old}) is too old to count, so there is no answer."
    elif known is None:
        summary = f"{head}: no morning showed that {subject.starts} were really held, so it says nothing about the cost."
    else:
        ci = f"(95% {known['ci_lo']:+.1f}..{known['ci_hi']:+.1f})"
        if known["ci_lo"] > 0 or known["ci_hi"] < 0:
            summary = f"{head}: {series_id} was {known['effect']:+.1f} {unit} {ci} with {subject.normal}, vs held."
            caveat = " Held work may catch up."
        else:
            summary = (f"{head}: no clear change in {series_id} from {subject.normal}. "
                       f"Best guess {known['effect']:+.1f} {unit} {ci}.")
            caveat = ""   # catching up can only make a change look bigger
        summary += (f" Left out: {too_old} too old." if too_old else "") + caveat
    k = known or {}
    asked = json.dumps([action, series_id, dict(shape), float(precision), max_runs], sort_keys=True)
    return {"estimate_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ESTIMATOR_ANSWER}:{asked}")), "action": action, "series_id": series_id, "claim_kind": "experimental_effect", "effect": k.get("effect"),
            "ci_lo": k.get("ci_lo"), "ci_hi": k.get("ci_hi"), "p_value": None, "n": k.get("runs", 0),
            "details": {"estimator": ESTIMATOR_ANSWER, "outcome": "answered" if answered else "stopped", "tries": tries,
                        "too_old": too_old, "shape": dict(shape), "precision": precision, "max_runs": max_runs,
                        "effect_z": k["effect"] / k["se"] if k.get("se") else None,
                        "manipulation": {"verdict": PASSED if known else NOT_SHOWN},
                        "experiment_ids": list(experiment_ids), "summary": summary}}


def closes(row: Mapping[str, Any], shape: Mapping[str, Any], precision: float, max_runs: int) -> bool:
    """Does this stored answer end the question as the queue file asks it now? Another block shape in that reviewed file
    (not the number of blocks) asks a new one. So does a finer precision after an answer, and more tries or a coarser
    precision after a stop. Time alone never does."""
    d = row.get("details") or {}
    if d.get("estimator") != ESTIMATOR_ANSWER or d.get("shape") != shape:
        return False
    return d["precision"] <= precision if d["outcome"] == "answered" else (
        d["max_runs"] >= max_runs and d["precision"] >= precision)
