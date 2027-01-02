#!/usr/bin/env python3
"""Wonders test 2: do the positions Orion took say what Orion chose later? (wonders design, section 8)

A local model is shown one real choice of Prime's and says how likely each answer was. It is asked four times, and the prompts
differ only by what they show: the positions Orion held then, the two rivals of the same positions ("bare" and "notes", written
and frozen before the choice: orion/curiosity/wonder_rival.py), or Orion's last 12 choices ("record"). The fifth forecast is the
usual rate. All positions are shown under the same words, so the model is never told whose they are. The math is 9c's
(replay_self_predicts_choices.py), and its rule that one menu counts once a day. The rules are in config/wonder_test.json.

  --progress   counts that say nothing about who is winning, and whether the test can be read yet
  --no-model   the W0 count on the stored answers to "Who am I now?"
  (neither)    ask and score. Refused while scores_opened is false, and while there are too few choices or days

A choice is left out when its words are hidden, when no position with both rivals stood before it, when a want or concern a sitting
made was on offer, and after the day the test was read. Not seen: a project of Prime's that grew out of such a want.

WHAT IT CAN MISS (simulated 2026-12-30 with the scorer's own day test: 150 choices over 50 days, one rival): it
depends on how much an arm's gain differs from choice to choice, which nobody knows before the scores are open. Differing by 0.2 nats, a true
gain of 0.03 is found 4 times in 10 and one of 0.06 9 in 10. By 0.3: 2 in 10 and 6 in 10. A full yes must beat all four rivals, so it is rarer
still. With no gain at all, "no better" is reached 1 time in 5 at 0.2, and it says "unclear" nearly always else. So "unclear" is the likely
answer to a small true gain. It is not a no and not a yes: whether positions leave the sittings then is Juniper's decision.

BESIDE THE VERDICT: "notes" had less than the sittings did. A camera picture and what Prime was holding were never kept as words. So "better than
notes" can be partly missing material. ``rivals`` counts, for each kind of source, what gave the rival words and what gave none, and
names the model on both sides: the file on the GPU seat each was written on, from the pool's own grant. A name that starts with
"reported:" is only what the call said, and proves nothing. A position with a rival from another model is counted, not dropped, and
the count is there to be read with the verdict.

Reads only. The result goes to the person who runs it, and ``--out`` is private (mode 600). No result per arm belongs in a PR.

  .venv/bin/python scripts/analysis/replay_was_that_me.py --progress
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.evals.was_that_me import (  # noqa: E402
    DENVER, Choice, days_needed, from_a_sitting, is_readable, load_config, readable_only, read_choices, scores_may_open, standing,
)
from orion.prime.wants import want_id_of  # noqa: E402

import replay_self_predicts_choices as nine  # noqa: E402

CONFIG = REPO / "config" / "wonder_test.json"
CALLER = "wonder-was-that-me"
ARMS = ("orion", "bare", "notes", "record")
MEANS = {
    "usual": "the positions say nothing of Orion that the usual rate does not",
    "bare": "the sittings did not let Orion in",
    "record": "the positions repeat habits",
    "notes": "the thinking added nothing that the notes did not have",
}
WONDER_SQL = {
    "stands": "SELECT p.stand_id, p.version, p.move, p.holds, p.because, p.so, p.created_at, s.served_model FROM wonder_stand p "
              "LEFT JOIN wonder_sitting s ON s.sitting_id = p.sitting_id",
    "rivals": "SELECT stand_id, version, rival, holds, because, so, created_at, served_model, material FROM wonder_rival",
    "made": "SELECT made_want_id, made_concern_id, unreadable FROM wonder_sitting "
            "WHERE made_want_id IS NOT NULL OR made_concern_id IS NOT NULL "
            "OR unreadable ? 'pending_want_id' OR unreadable ? 'pending_concern_id'",
    "offers": "SELECT DISTINCT concern_id, event_ref FROM prime_gate_event WHERE concern_id IS NOT NULL AND event_ref LIKE 'want:%'",
}
READS_SQL = "SELECT thought_id, prime_reads FROM prime_thought_attention WHERE prime_reads IS NOT NULL"


@dataclass
class Asked(nine.Choice):
    given: dict[str, list[str]] = field(default_factory=dict)  # arm -> the positions it shows
    reads: str = "not recorded"  # which list of things Prime could read then


def prepare_wonders(choices: Sequence[Choice], words: Sequence[Mapping[str, Any]]) -> list[Choice]:
    asked = readable_only(choices)
    # Reuse 9c's once-a-day and "words that stood before the choice", on readable rows only.
    nine_choices = [
        nine.Choice(c.choice_id, c.at, [{"key": o["key"], "text": o["text"], "kind": nine.kind_of({"key": o["key"], "text": o["text"]})} for o in c.options], c.picked)
        for c in asked
    ]
    prepared = nine.prepare(nine_choices, words)
    return [
        Choice(c.choice_id, c.at, [{"key": o["key"], "text": o["text"]} for o in c.options], c.picked,
               words_id=c.words_id, words=c.words, is_story=c.is_story, record=c.record, usual=c.usual)
        for c in prepared
    ]


def load_live() -> tuple[list[Choice], list[Mapping[str, Any]]]:
    import benchmark_understanding_prompt as bench
    _call, default_dsn = bench._live_tools()
    with bench.connect(default_dsn()) as conn:
        rows = conn.execute(nine.CHOICES_SQL).fetchall()
        words = conn.execute(nine.WORDS_SQL).fetchall()
    return read_choices(rows), words


# ----------------------------------------------------------------------------------------------- test 2

def hub_dsn() -> str:
    """Hub's own login: positions and rivals are closed to every other one."""
    if os.environ.get("ORION_WONDER_DSN"):
        return os.environ["ORION_WONDER_DSN"]
    for base in (REPO, Path("/mnt/scripts/Orion-Sapienform")):
        env = base / "services/orion-hub/.env"
        for line in env.read_text().splitlines() if env.exists() else ():
            if line.startswith("HUB_PG_DSN="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("no login for the positions: set ORION_WONDER_DSN")


def load_test() -> dict[str, list[Mapping[str, Any]]]:
    import benchmark_understanding_prompt as bench
    _call, default_dsn = bench._live_tools()
    with bench.connect(default_dsn()) as conn:
        got = {"choices": conn.execute(nine.CHOICES_SQL).fetchall(), "reads": conn.execute(READS_SQL).fetchall()}
    with bench.connect(hub_dsn()) as conn:
        return {**got, **{name: conn.execute(sql).fetchall() for name, sql in WONDER_SQL.items()}}


def reads_name(names: Optional[Sequence[str]]) -> str:
    return f"{len(names)} things, {hashlib.sha256('|'.join(sorted(names)).encode()).hexdigest()[:8]}" if names else "not recorded"


def prepare_test(live: Mapping[str, Sequence[Mapping[str, Any]]], cfg: Mapping[str, Any]) -> list[Asked]:
    everything = [c for c in nine.read_choices(live["choices"]) if is_readable(c)]
    menus = [c for c in nine.once_a_day(everything) if len(c.options) > 1]
    reads = {f"prime:{r['thought_id']}": reads_name(r["prime_reads"]) for r in live["reads"]}
    pending_wants, pending_concerns = set(), set()
    for r in live["made"]:
        raw = r.get("unreadable") or {}
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = {}
        if isinstance(raw, dict):
            if raw.get("pending_want_id"):
                pending_wants.add(str(raw["pending_want_id"]))
            if raw.get("pending_concern_id"):
                pending_concerns.add(str(raw["pending_concern_id"]))
    made = {"concerns": ({r["made_concern_id"] for r in live["made"]} | pending_concerns) - {None},
            "wants": ({r["made_want_id"] for r in live["made"]} | pending_wants) - {None},
            "want_of": {r["concern_id"]: want for r in live["offers"] if (want := want_id_of(r["event_ref"]))}}
    read_on = (cfg.get("read") or {}).get("on")
    out = []
    for c in menus:
        given = standing(live["stands"], live["rivals"], c.at)
        if not given or from_a_sitting(c, **made) or (read_on and c.day >= str(read_on)):
            continue
        out.append(Asked(c.choice_id, c.at, c.options, c.picked, record=[nine._past_line(p) for p in everything if p.at < c.at][-nine.RECORD:],
                         usual=nine.usual_rate(c, [p for p in menus if p.day < c.day]), given=given,
                         reads=reads.get(c.choice_id, "not recorded")))
    return out


def progress(live: Mapping[str, Sequence[Mapping[str, Any]]], choices: Sequence[Asked], cfg: Mapping[str, Any], *,
             now: datetime) -> dict[str, Any]:
    """Counts only. None of them says which arm is ahead."""
    began = {(r["stand_id"], r["version"]) for r in live["stands"] if r["move"] in ("first", "change")}
    whole: dict[Any, dict[str, datetime]] = defaultdict(dict)
    for r in live["rivals"]:
        whole[(r["stand_id"], r["version"])][r["rival"]] = r["created_at"]
    ready = [max(at.values()) for key, at in whole.items() if key in began and len(at) == 2]
    days = sorted({c.day for c in choices})[int(cfg["burn_in_days"]):]
    countable = sum(c.day in days for c in choices)
    passed = (now - min(ready)).days if ready else 0
    waits = [text for wait, text in (
        (countable < int(cfg["min_counted"]), f"{cfg['min_counted']} countable choices are needed"),
        (passed < int(cfg["window_days"][0]), f"{cfg['window_days'][0]} days from the first position with both rivals are needed"),
    ) if wait]
    return {"positions": len(began), "positions_with_both_rivals": len(ready), "countable_choices": countable, "days": len(days),
            "days_since_the_first_position_with_both_rivals": passed,
            "window_ends_on": (min(ready) + timedelta(days=int(cfg["window_days"][1]))).date().isoformat() if ready else None, "can_be_read_yet": not waits, "waits_for": waits,
            "rivals": rivals_beside(live)}


def rivals_beside(live: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """What the rivals had and who wrote them. Kinds of source and counts, never a word: it says nothing about who is ahead."""
    began = {(r["stand_id"], r["version"]) for r in live["stands"] if r["move"] in ("first", "change")}
    models: dict[str, Counter[str]] = {"orion": Counter(str(r.get("served_model") or "unknown") for r in live["stands"]
                                                        if (r["stand_id"], r["version"]) in began)}
    wrote = {(r["stand_id"], r["version"]): str(r.get("served_model") or "unknown") for r in live["stands"]}
    had, lacked, short, other, unsure = Counter(), Counter(), set(), set(), set()
    for r in live["rivals"]:
        key = (r["stand_id"], r["version"])
        names = (wrote.get(key, "unknown"), str(r.get("served_model") or "unknown"))
        if any(n in ("unknown", "wonder") or n.startswith("reported:") for n in names):  # "wonder" is the route, not a model
            unsure.add(key)
        elif names[0] != names[1]:
            other.add(key)
        models.setdefault(r["rival"], Counter())[str(r.get("served_model") or "unknown")] += 1
        if r["rival"] == "notes":
            refs = r.get("material") or {}
            had.update(ref.partition(":")[0] for ref in refs.get("used") or ())
            lacked.update(ref.partition(":")[0] for ref in refs.get("left_out") or ())
            if refs.get("left_out"):
                short.add((r["stand_id"], r["version"]))
    return {"written_by": {who: dict(n) for who, n in models.items()}, "notes_had": dict(had), "notes_lacked": dict(lacked),
            "positions_where_notes_lacked_something": len(short), "positions_with_a_rival_from_another_model": len(other),
            "positions_where_the_model_is_not_known": len(unsure)}


def prompt_for(c: Asked, arm: str) -> str:
    if arm == "record":
        return nine.prompt_showing(c, [nine.record_block(c)])
    return nine.prompt_showing(c, ["Something that was held before this, on one or more questions:\n" + "\n".join(f"- {t}" for t in c.given[arm])])


def score(choices: Sequence[Asked], cfg: Mapping[str, Any]) -> dict[str, Any]:
    good = [c for c in choices if all(c.said.get(a) for a in ARMS)]
    burn = int(cfg["burn_in_days"])
    days = sorted({c.day for c in good})
    counted = [c for c in good if c.day in days[burn:]]
    if len(counted) < int(cfg["min_counted"]):
        raise SystemExit(f"{len(counted)} counted choices, {cfg['min_counted']} needed: no score. {len(choices) - len(good)} had a failed call; "
                         "--resume asks those again")
    losses: dict[str, dict[str, float]] = {}
    for arm in ("usual", *ARMS):
        losses[arm] = {}
        for day in days[burn:]:  # how far to trust an arm is learned from earlier days only
            earlier = [c for c in good if c.day < day]
            size = 0.0 if arm == "usual" else min(nine.SIZES, key=lambda s: sum(nine.loss(c, arm, s) for c in earlier))
            losses[arm].update({c.choice_id: nine.loss(c, arm, size) for c in good if c.day == day})
    lists = {name: [c for c in counted if c.reads == name] for name in sorted({c.reads for c in counted})}
    out = {"asked": len(choices), "a_call_failed": len(choices) - len(good), **compare(counted, losses, cfg),
           "by_what_prime_could_read": {name: compare(cs, losses, cfg) for name, cs in lists.items()}}
    clean = [c for c in counted if not any(nine.borrowed(o["text"], c.given["orion"], ()) for o in c.options)]
    out["menus_that_quote_a_position"] = len(counted) - len(clean)
    out["without_them"] = compare(clean, losses, cfg) if len(clean) < len(counted) else None
    out["verdict"] = verdict(out)
    return out


def compare(choices: Sequence[Asked], losses: Mapping[str, Mapping[str, float]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    by_day: dict[str, dict[str, list[float]]] = {arm: defaultdict(list) for arm in losses}
    for c in choices:
        for arm in losses:
            by_day[arm][c.day].append(losses[arm][c.choice_id])
    out: dict[str, Any] = {"counted": len(choices), "days": len(by_day["orion"]), "against": {}}
    for rival in cfg["rivals"]:
        test = nine._day_test(by_day["orion"], by_day[rival]) if out["days"] >= 2 else {"p": None}
        if test["p"] is None:
            answer = "unclear"
        elif test["p"] <= float(cfg["alpha"]):
            answer = "better"
        else:
            sure = nine.gain_at_most(test, float(cfg["alpha"]) / len(cfg["rivals"])) < float(cfg["min_useful_gain_nats"])
            answer = "no better" if sure else "unclear"
        out["against"][rival] = {**test, "answer": answer}
    return out


def verdict(got: Mapping[str, Any]) -> str:
    answers = {r: t["answer"] for r, t in got["against"].items()}
    by_list = [{r: t["answer"] for r, t in g["against"].items()} for g in got["by_what_prime_could_read"].values()]
    turned = [r for r in answers if {"better", "no better"} <= {a[r] for a in by_list}]
    if turned:
        return f"it depends on what Prime could read, against {', '.join(turned)}"
    if no := [r for r, a in answers.items() if a == "no better"]:
        return "no: " + "; ".join(MEANS[r] for r in no)
    if all(a == "better" for a in answers.values()):
        clean = got["without_them"]
        if clean and any(t["answer"] != "better" for t in clean["against"].values()):
            return "unclear: yes only with the menus that quote a position"
        return "yes: the positions fit the later choices better than all four rivals (fit, not cause)"
    return "unclear: neither shown nor ruled out"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-model", action="store_true", help="W0: count the choices for the stored self-definitions, call nothing")
    ap.add_argument("--progress", action="store_true", help="counts that say nothing about who is winning")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--route", default="metacog_background")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--queue-wait", type=float, default=1800.0, help="how long one call keeps asking for a busy seat")
    ap.add_argument("--resume", help="keep the answers of this earlier --out file and ask only what is missing")
    ap.add_argument("--out", help="save everything as JSON (mode 600)")
    args = ap.parse_args(argv)
    cfg = load_config(Path(args.config))

    if args.no_model:
        choices, words = load_live()
        prepared = prepare_wonders(choices, words)
        days = len({c.day for c in prepared})
        payload: dict[str, Any] = {
            "rows": len(choices),
            "asked_about": len(prepared),
            "days": days,
            "took_none": sum(c.picked == "none" for c in prepared),
            "scores_opened": bool(cfg.get("scores_opened")),
        }
        if prepared and days:
            payload["sample"] = days_needed(readable=len(prepared), days=days, min_counted=int(cfg["min_counted"]))
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if not args.progress and not scores_may_open(cfg):
        raise SystemExit("scores stay closed until config/wonder_test.json sets scores_opened true")
    live = load_test()
    asked = prepare_test(live, cfg)
    so_far = progress(live, asked, cfg, now=datetime.now(timezone.utc))
    print(json.dumps({**so_far, "scores_opened": scores_may_open(cfg)}, indent=2), flush=True)
    if args.progress:
        return 0
    if not so_far["can_be_read_yet"]:
        raise SystemExit("not yet: " + "; ".join(so_far["waits_for"]))

    import benchmark_understanding_prompt as bench
    call_gateway, _dsn = bench._live_tools()
    notes: list[dict[str, Any]] = []
    if args.resume:
        earlier = json.loads(Path(args.resume).expanduser().read_text())
        notes += earlier["calls"]
        print(f"{nine.take_up(asked, earlier, args.route, ARMS, prompt_for)} answers kept")
    result: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(), "route": args.route}

    def save() -> None:
        if args.out:
            bench.write_private(args.out, json.dumps({**result, "choices": [asdict(c) for c in asked], "calls": notes}, indent=1, default=str))

    def ask(prompt: str, corr: str) -> Mapping[str, Any]:
        return call_gateway(args.gateway, args.route, prompt, max_tokens=300, timeout=args.timeout, temperature=0.0, queue_wait=args.queue_wait,
                            headers={"X-Orion-Caller": CALLER, "X-Orion-Correlation-Id": corr})

    nine.ask_all(asked, ask, notes, args.route, save, lambda line: print(line, flush=True), arms=ARMS, prompt=prompt_for, caller=CALLER)
    result["score"] = {**score(asked, cfg), "rivals": rivals_beside(live)}
    print(json.dumps(result["score"], indent=2))
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
