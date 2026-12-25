"""Scores, the significance test, and the win rule. Fixed on 2026-12-25, before any run."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

K = 3                      # a hunch proposes at most three messages
ALPHA = 0.05
MIN_EFFECT = {"invented": 0.10, "real": 0.05}
ROUNDS = 20_000
SEED = 20261225
HUNCHES = ("look", "say")
# What each hunch has to beat. ``say_blind`` is the same 8B model asked the same thing with no memory.
RIVALS = {"look": ("recall", "embed_bge", "embed_qwen"),
          "say": ("recall", "embed_bge", "embed_qwen", "say_blind")}
MIN_JUDGE_ACCURACY = 0.80
MIN_CLUSTERS = 20
MAX_DROPPED = 0.05         # share of real probes the judge may leave unanswered


def hit(ranked: Sequence[str], gold: Sequence[str], k: int = K) -> float:
    return float(bool(set(ranked[:k]) & set(gold)))


def cluster_test(diffs: Sequence[float], clusters: Sequence[str], *, rounds: int = ROUNDS,
                 seed: int = SEED) -> dict[str, float]:
    """Mean difference per probe, with whole clusters flipped (one-sided p) and resampled (95% range).

    Probes from one story, or one day, rise and fall together, so the cluster is the unit.
    """
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0 or len(d) != len(clusters):
        raise ValueError("need one cluster per difference, and at least one")
    names, index = np.unique(np.asarray(clusters), return_inverse=True)
    sums, sizes = np.bincount(index, weights=d), np.bincount(index)
    rng = np.random.default_rng(seed)
    observed = sums.sum()
    flips = rng.choice([-1.0, 1.0], size=(rounds, len(names))) @ sums
    p = (1 + int((flips >= observed - 1e-9).sum())) / (rounds + 1)
    pick = rng.integers(0, len(names), size=(rounds, len(names)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"effect": float(d.mean()), "low": float(low), "high": float(high), "p": p, "n": len(d),
            "clusters": len(names)}


def holm(ps: Mapping[str, float]) -> dict[str, float]:
    out, worst = {}, 0.0
    for i, (name, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        worst = max(worst, min(1.0, p * (len(ps) - i)))
        out[name] = worst
    return out


def compare(scores: Mapping[str, Sequence[float]], clusters: Sequence[str], part: str) -> dict[str, Any]:
    """Each hunch against every rival. It must beat all of them, so its p is the worst of its p's; Holm then
    pays for having two hunches."""
    detail: dict[str, Any] = {}
    for arm in HUNCHES:
        detail[arm] = {rival: cluster_test(np.subtract(scores[arm], scores[rival]), clusters)
                       for rival in RIVALS[arm]}
    adjusted = holm({arm: max(t["p"] for t in tests.values()) for arm, tests in detail.items()})
    wins = {arm: adjusted[arm] < ALPHA and all(t["effect"] >= MIN_EFFECT[part] - 1e-9 for t in tests.values())
            for arm, tests in detail.items()}
    return {"part": part, "means": {a: float(np.mean(s)) for a, s in scores.items()}, "tests": detail,
            "p_adjusted": adjusted, "wins": wins, "clusters": len(set(clusters)), "probes": len(clusters)}


def verdict(invented: dict[str, Any] | None, real: dict[str, Any] | None, *, port_ok: bool | None,
            rewrites_complete: bool, judge_accuracy: float | None) -> dict[str, str]:
    """VOID says the test could not tell. STOP is a loss. RUN_REAL and BEATS_SEARCH are the two passes."""
    if port_ok is not True:
        return {"verdict": "VOID", "why": "the port check has not passed, so a loss could be our own bug"}
    if invented is None:
        return {"verdict": "VOID", "why": "no scored invented run"}
    if not rewrites_complete:
        return {"verdict": "VOID", "why": "recall ran without its query rewrites, so the baseline is too weak"}
    if invented["clusters"] < MIN_CLUSTERS:
        return {"verdict": "VOID", "why": "too few independent stories"}
    passed = [a for a in HUNCHES if invented["wins"][a]]
    if not passed:
        return {"verdict": "STOP", "why": "no hunch beat every baseline on the invented days"}
    if real is None:
        return {"verdict": "RUN_REAL", "why": f"passed on invented days: {', '.join(passed)}"}
    if judge_accuracy is None or judge_accuracy < MIN_JUDGE_ACCURACY:
        return {"verdict": "VOID", "why": "the local judge is not good enough on known answers"}
    if real["unjudged"]:
        return {"verdict": "VOID", "why": f"judging is not finished: {real['unjudged']} pairs left, run judge again"}
    if real["dropped"] > MAX_DROPPED * (real["dropped"] + real["probes"]):
        return {"verdict": "VOID", "why": "the judge left too many real pairs unanswered"}
    if real["clusters"] < MIN_CLUSTERS:
        return {"verdict": "VOID", "why": "too few independent days"}
    both = [a for a in passed if real["wins"][a]]
    if not both:
        return {"verdict": "STOP", "why": "the win on invented days did not hold on real chats"}
    return {"verdict": "BEATS_SEARCH", "why": f"won on both parts: {', '.join(both)}"}


def power(gain: float, *, stories: int = 60, per_story: int = 2, base: float = 0.5, trials: int = 300,
          seed: int = 1) -> float:
    """How often a true gain wins on the invented days, against ONE rival, by simulation.

    Assumes: the rival is right ``base`` of the time; two probes of one story share 30% of their luck; the
    hunch and the rival share half of theirs on each probe; Holm's worst case (p doubled).
    """
    from statistics import NormalDist

    rng, cut = np.random.default_rng(seed), NormalDist().inv_cdf
    story = np.repeat(np.arange(stories), per_story)
    wins = 0
    for _ in range(trials):
        luck = np.sqrt(0.3) * rng.normal(size=stories)[story] + np.sqrt(0.7) * rng.normal(size=len(story))
        rival, hunch = (np.sqrt(0.5) * luck + np.sqrt(0.5) * rng.normal(size=len(story)) < cut(level)
                        for level in (base, base + gain))
        test = cluster_test(hunch.astype(float) - rival, story.astype(str), rounds=2000)
        wins += 2 * test["p"] < ALPHA and test["effect"] >= MIN_EFFECT["invented"] - 1e-9
    return wins / trials
