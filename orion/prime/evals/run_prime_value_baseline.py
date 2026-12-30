#!/usr/bin/env python3
"""Is the value Prime names after a choice more than noise? The baseline Orion asked for in review of PR #6079 (thread cb15cc801646).

    python3 orion/prime/evals/run_prime_value_baseline.py run --readings FILE --out FILE    # FILE: one PrimeReadingV1 a line
    python3 orion/prime/evals/run_prime_value_baseline.py report --out FILE

Past thoughts that took up or let go of something are asked the live question (orion/prime/values.py, the same words, parser and order of texts), three times:

  real      the thought's own reading beside its own choice
  again     the same, with the texts in another order: how much two answers differ for no reason
  swapped   its choice beside the reading of another thought, from another part of the period

If a value is at work in a choice, it should be named less often when the reading belongs to something else.

THE RULE (``verdict``) was committed before the first answer came:
  dead      the swapped pairs get a value as often as the real ones or more often, or a gap of GAP is ruled out (95%), or more than UNREADABLE of the
            real answers can not be read, or one id has more than half of the values named for real pairs (HABIT_LEAST or more of them)
  works     the real pairs get a value at least GAP more often, and the exact paired test gives p < ALPHA; and the value itself holds: asked again, at
            least STEADY of the choices that got a value get the same one, and more often than chance would give (p < ALPHA)
  unclear   anything else, or fewer than LEAST whole triples
Only "works" lets PRIME_VALUES_ENABLED go on. It holds for the texts it was asked with: ``report`` compares them with the two charter files beside it,
and other texts, or answers from two versions of them, make the verdict "unclear" until the run is done again. Run ``report`` on the code that will ship.

What it does not cover: a stored reading keeps what was taken up and let go, and not the move, so the choices here are part of what live ones hold.

FILE for --readings is the Redis list ``orion:prime:readings``, one line an entry. The coding session that has the pull request exports it and runs this.

The model is asked on the operator lane ``agent``, behind all of Orion's own work, by HTTP, so no answer goes to the vector store. Before every run, check that
the lane has the model of Prime's route (GET /v1/pool, roles chat and agent). The out file is private (mode 600): it quotes Orion. Only counts go to stdout.
A recalled seat stops the run with exit 3, and the same command goes on from what is saved."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Collection, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.prime import values as pv  # noqa: E402
from orion.prime.readings import PrimeReadingV1, parse_readings  # noqa: E402

HOLDER = "operator:prime-value-baseline"
ARMS = ("real", "again", "swapped")
GAP, ALPHA, UNREADABLE, LEAST = 0.20, 0.05, 0.20, 20
HABIT_LEAST, STEADY = 10, 0.50
TEMPERATURE, MAX_TOKENS = 0.4, 400      # as Prime's own call (services/orion-mind/app/prime_loop.py)
Z_95 = 1.959964


def chosen_of(r: PrimeReadingV1) -> list[pv.Chosen]:
    """What the stored reading says was chosen, in the form the live question has it (values.what_was_chosen)."""
    out = [pv.Chosen("added", c.concern_id, (("words", pv._one_line(c.text)),)) for c in r.took_up]
    return out + [pv.Chosen("dropped", c.concern_id, (("words", pv._one_line(c.text)), ("why", pv._one_line(c.why) or "(no reason given)"))) for c in r.let_go]


def pick(readings: Sequence[PrimeReadingV1], n: int) -> list[PrimeReadingV1]:
    """At most n that chose something and wrote a reading, spread evenly over the period, oldest first."""
    able = sorted((r for r in readings if r.reading.strip() and (r.took_up or r.let_go)), key=lambda r: r.at)
    return able if len(able) <= n else [able[i * len(able) // n] for i in range(n)]


def triples(picked: Sequence[PrimeReadingV1]) -> list[dict[str, pv.Choice]]:
    """The swapped reading comes from half the period away, so that it is not about the same hour."""
    far = len(picked) // 2
    out = []
    for i, r in enumerate(picked):
        def ask(reading: str, order: str) -> pv.Choice:
            return pv.Choice(thought_id=order, thought_at=r.at, route="prime", reading=reading, chosen=chosen_of(r))
        out.append({"real": ask(r.reading, r.thought_id), "again": ask(r.reading, f"{r.thought_id}:again"),
                    "swapped": ask(picked[(i + far) % len(picked)].reading, r.thought_id)})
    return out


def exact_paired(b: int, c: int) -> float:
    """McNemar, exact, two-sided. b, c: the pairs that differ, each way."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def gap_interval(b: int, c: int, n: int) -> tuple[float, float]:
    """The 95% score interval (Tango 1998) for a difference of paired shares. Unlike Wald's it holds for a few pairs in twenty."""
    def z(d: float) -> float:
        k = -b - c + (2 * n - b + c) * d
        q = (math.sqrt(max(k * k + 8 * n * c * d * (1 - d), 0.0)) - k) / (4 * n)
        return (b - c - n * d) / math.sqrt(max(n * (2 * q + d * (1 - d)), 1e-12))

    def where(target: float) -> float:
        lo, hi = -1 + 1e-9, 1 - 1e-9
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if z(mid) > target else (lo, mid)
        return (lo + hi) / 2
    return where(Z_95), where(-Z_95)


def by_chance(pairs: Sequence[tuple[str, str]]) -> float:
    """How likely this many same ids are if the second id had nothing to do with the first, given how often each one is named."""
    n = len(pairs)
    if not n:
        return 1.0
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    p, same = sum(first[i] * second[i] for i in first) / n ** 2, sum(a == b for a, b in pairs)
    return min(1.0, sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(same, n + 1)))


def verdict(rows: Sequence[Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """``rows``: {arm: {"status", "value_id"}} for each choice."""
    count = {a: Counter(r[a]["status"] for r in rows if a in r) for a in ARMS}
    whole = [r for r in rows if all(a in r and r[a]["status"] in ("named", "none") for a in ARMS)]
    named = lambda r, a: r[a]["status"] == "named"  # noqa: E731
    n = len(whole)
    got: dict[str, Any] = {"asked": len(rows), "whole": n, "status": {a: dict(count[a]) for a in ARMS}}
    got["ids"] = {a: dict(Counter(r[a]["value_id"] for r in rows if a in r and named(r, a)).most_common()) for a in ARMS}
    real_all = sum(count["real"].values())
    bad = count["real"]["unreadable"] / real_all if real_all else 0.0
    if n < LEAST:
        return {**got, "verdict": "dead" if real_all >= LEAST and bad > UNREADABLE else "unclear", "why": f"{n} whole triples, and {LEAST} are needed"}
    share = {a: sum(named(r, a) for r in whole) / n for a in ARMS}
    b, c = (sum(named(r, x) and not named(r, y) for r in whole) for x, y in (("real", "swapped"), ("swapped", "real")))
    gap = (b - c) / n
    low, high = gap_interval(b, c, n)
    both = lambda y: [r for r in whole if named(r, "real") and named(r, y)]  # noqa: E731
    got.update(named_share=share, gap=gap, gap_95=(low, high), p=exact_paired(b, c), differ=(b, c),
               same_id={y: (sum(r["real"]["value_id"] == r[y]["value_id"] for r in both(y)), len(both(y))) for y in ("again", "swapped")})
    top, named_real = max(got["ids"]["real"].values(), default=0), sum(got["ids"]["real"].values())
    first = sum(named(r, "real") for r in whole)
    steady = got["same_id"]["again"][0] / first if first else 0.0
    chance = by_chance([(r["real"]["value_id"], r["again"]["value_id"]) for r in both("again")])
    got.update(steady=steady, steady_p=chance)
    dead = [why for is_so, why in (
        (gap <= 0, "the swapped pairs get a value as often as the real ones, or more often"),
        (high < GAP, f"a gap of {GAP:.0%} is ruled out"),
        (bad > UNREADABLE, f"{bad:.0%} of the real answers can not be read"),
        (named_real >= HABIT_LEAST and 2 * top > named_real, "one id has more than half of the values named for real pairs")) if is_so]
    if dead:
        return {**got, "verdict": "dead", "why": "; ".join(dead)}
    if gap >= GAP and got["p"] < ALPHA:
        if steady < STEADY or chance >= ALPHA:
            return {**got, "verdict": "unclear", "why": f"the real pairs get a value more often, but asked again only {steady:.0%} get the same one"}
        return {**got, "verdict": "works", "why": "the real pairs get a value clearly more often, and the same one when asked again"}
    return {**got, "verdict": "unclear", "why": "a gap was neither shown nor ruled out"}


def for_texts(got: dict[str, Any], asked: Collection[Optional[str]], now: Optional[str]) -> dict[str, Any]:
    """A verdict is about the words the model was shown. ``now``: the version of the files beside this code. None: they can not be read."""
    same = set(asked) <= {now}
    return {**got, "texts_are_the_present_ones": same,
            **({} if same else {"verdict": "unclear", "why": "the charter files are not the ones these answers were asked with. Run it again"})}


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []


def by_choice(answers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for a in answers:
        rows.setdefault(a["thought_id"], {})[a["arm"]] = a
    return list(rows.values())


def run(args: argparse.Namespace) -> int:
    from orion.evals.leased_llm import EXIT_RECALLED, EXIT_UNAVAILABLE, LaneCallError, LaneRecalled, LaneUnavailable, operator_lane_sync

    readings, unread = parse_readings(ln for ln in args.readings.read_text(encoding="utf-8").splitlines() if ln.strip())
    picked, texts = pick(readings, args.n), pv.read_value_texts(REPO)
    done = {(a["thought_id"], a["arm"]) for a in _load(args.out)}
    todo = [(r.thought_id, arm, t[arm]) for r, t in zip(picked, triples(picked)) for arm in ARMS if (r.thought_id, arm) not in done]
    print(f"{len(readings)} stored readings ({unread} could not be read), {len(picked)} choices, {len(todo)} questions to ask")
    fd = os.open(args.out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as out:
        try:
            with operator_lane_sync(args.lane, holder=HOLDER) as lane:
                for thought_id, arm, choice in todo:
                    try:
                        got = lane.chat({"messages": [{"role": "system", "content": pv.SYSTEM_PROMPT}, {"role": "user", "content": pv.question_prompt(choice, texts)}],
                                         "max_tokens": MAX_TOKENS, "temperature": args.temperature, "stream": False,
                                         "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}, 300)
                    except LaneCallError as exc:
                        print(f"one call failed, and is left for the next run: {str(exc)[:200]}", file=sys.stderr)
                        continue
                    said = got["choices"][0]["message"]["content"] or ""
                    try:
                        answer = pv.parse_value(json.loads(said), texts.ids)
                    except ValueError:
                        answer = pv.unreadable("the answer is not JSON")
                    out.write(json.dumps({"thought_id": thought_id, "arm": arm, "status": answer.status, "value_id": answer.value_id, "why": answer.why,
                                          "reason": answer.reason, "model": got.get("model"), "text_version": texts.version}, ensure_ascii=False) + "\n")
                    out.flush()
        except LaneRecalled as exc:
            print(f"the seat was taken back: {exc}", file=sys.stderr)
            return EXIT_RECALLED
        except LaneUnavailable as exc:
            print(f"no seat: {exc}", file=sys.stderr)
            return EXIT_UNAVAILABLE
    return report(args)


def report(args: argparse.Namespace) -> int:
    answers = _load(args.out)
    try:
        now = pv.read_value_texts(REPO).version
    except pv.ValuesUnread:
        now = None
    got = for_texts(verdict(by_choice(answers)), {a.get("text_version") for a in answers}, now)
    print(json.dumps({"models": dict(Counter(str(a.get("model")) for a in answers)), **got}, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("--readings", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--lane", default="agent")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    args = ap.parse_args(argv)
    if args.what == "run" and args.readings is None:
        ap.error("run needs --readings")
    return run(args) if args.what == "run" else report(args)


if __name__ == "__main__":
    raise SystemExit(main())
