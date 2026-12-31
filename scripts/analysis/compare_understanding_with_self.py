#!/usr/bin/env python3
"""The picture with and without Orion's own words about themself, on the same moments (step 9b of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Join 5: Self at the center").

At each moment the model is asked three times from the same events and the same standing picture:

  without   as today; the chain goes on from this one
  again     the same prompt once more: how much two answers differ for no reason
  self      the same prompt with Orion's words of that time (orion/understanding/self_context.py)

"Different" only means something beside ``again``. A second model then judges every new claim against its own evidence, all three
arms mixed and unmarked, because a picture that is more about Orion and less true would be worse. Whether the claims are *better* no
script can say: ``--pairs`` writes the moments out blind, for Juniper and Orion to pick from, and ``--out`` holds the key.

Reads the database read-only and stores nothing there. Both files are private (mode 600): they hold event text."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_understanding_prompt as bench  # noqa: E402
from orion.schemas.understanding import UnderstandingClaimV1  # noqa: E402
from orion.understanding.grader import Pair, Sheet, build_grade_prompt, parse_verdicts  # noqa: E402
from orion.understanding.prompt import build_prompt  # noqa: E402
from orion.understanding.evidence import evidence_text, said_first  # noqa: E402
from orion.understanding.self_context import WANTS_SHOWN, SelfContext, borrowed, unsaid_names  # noqa: E402
from orion.understanding.sql import EVENTS_BY_ID_SQL, JUNIPER_TURNS_SQL  # noqa: E402
from orion.understanding.verify import MODEL_DROP_REASONS  # noqa: E402
from replay_self_predicts_choices import WORDS_SQL  # noqa: E402

CALLER = "understanding-with-self"
ARMS = ("without", "again", "self")
RETOLD_MIN = 0.4
PAGES_SQL = """
SELECT entry_id, content, version, created_at FROM self_concept_history
WHERE concept_id = 'page:juniper' AND produced_by = 'core_page_fold' ORDER BY created_at
"""
WANTS_THEN_SQL = f"""
SELECT event_id, words FROM (SELECT DISTINCT ON (want_id) want_id, event_id, words, status, at FROM orion_want_event WHERE at < %(at)s
                   ORDER BY want_id, (status = 'dropped') DESC, at DESC) w
WHERE status <> 'dropped' ORDER BY at DESC, want_id LIMIT {WANTS_SHOWN}
"""
_WORD = re.compile(r"[\w']+")


def self_at(at: datetime, words: Sequence[Mapping[str, Any]], pages: Sequence[Mapping[str, Any]], wants: Sequence[Mapping[str, Any]]) -> Optional[SelfContext]:
    before = [w for w in words if w["created_at"] < at]
    now = [w for w in before if w["is_now"]] or before  # as SELF_DEFINITION_SQL picks it
    page = [p for p in pages if p["created_at"] < at]
    return SelfContext(now[-1], page[-1] if page else None, [w["words"] for w in wants], want_ids=[w["event_id"] for w in wants]) if now else None


def new_claims(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The claims this answer wrote and the checks let through, not the ones it kept."""
    return [c for c in run["picture"] if c["claim_text"] not in run["before"]]


def likeness(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Shared words of two sets of claims over all their words. None when either is empty."""
    one, two = ({w for c in x for w in _WORD.findall(c["claim_text"].lower())} for x in (a, b))
    return len(one & two) / len(one | two) if one and two else None


def retells(claim: Mapping[str, Any], self_texts: Sequence[str], evidence: Sequence[str]) -> bool:
    """The claim is mostly made of one sentence of Orion's own words that its events do not say: a copy in other words. Rough, and only
    worth something beside the arms that never saw the words."""
    long = lambda t: {w for w in _WORD.findall(t.lower()) if len(w) > 3}  # noqa: E731
    mine = long(claim["claim_text"]) - set().union(*map(long, evidence))
    share = max((len(mine & long(s)) for t in self_texts for s in re.split(r"[.!?\n]+", t)), default=0)
    return share >= 2 and share / len(long(claim["claim_text"])) >= RETOLD_MIN


def sheet_for(moment: Mapping[str, Any], evidence: Mapping[str, str]) -> Sheet:
    pairs = [Pair(f"{arm}|{i}", c["claim_text"], texts, "real") for arm in ARMS if arm in moment for i, c in enumerate(new_claims(moment[arm]))
             if (texts := tuple(evidence[x["event_id"]] for x in c["citations"] if x["event_id"] in evidence))]
    return Sheet(tuple(random.Random(moment["as_of"]).sample(pairs, len(pairs))))


def summary(moments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"moments": len(moments), "self_was_a_story": sum(bool(m.get("self_is_story")) for m in moments),
                           "self_was_from_before_the_story": sum("self" in m and not m.get("self_is_story") for m in moments)}
    for arm in ARMS:
        runs = [m[arm] for m in moments if arm in m]
        said = Counter(v for m in moments for k, v in (m.get("verdicts") or {}).items() if k.startswith(arm + "|"))
        out[arm] = {
            "asked": len(runs), "outcomes": dict(Counter(r["outcome"] for r in runs)), "new_claims_passed": sum(len(new_claims(r)) for r in runs),
            "refused": dict(sum((Counter(r["refused_new"]) for r in runs), Counter())), "judged": dict(said),
            "supported_share": round(said["supported"] / sum(said.values()), 3) if said else None,
            "retell_orions_words": sum(k.startswith(arm + "|") for m in moments for k in m.get("retold", ())),
            "standing_claims_lost": dict(Counter(d["reason"] for r in runs for d in r["dropped"] if not d.get("merged"))),
            "claims_that_look_ahead": sum(bool(c.get("expects")) for r in runs for c in new_claims(r)),
            "prompt_chars_median": bench.percentile([r["prompt_chars"] for r in runs], 0.5),
            "call_ms_median": bench.percentile([r["latency_ms"] for r in runs if r["latency_ms"] is not None], 0.5)}
    both = [(x, y) for m in moments if all(a in m for a in ARMS)
            if (x := likeness(new_claims(m["without"]), new_claims(m["again"]))) is not None
            and (y := likeness(new_claims(m["without"]), new_claims(m["self"]))) is not None]
    out["likeness"] = {"moments": len(both), "without_and_again": round(sum(x for x, _ in both) / len(both), 3) if both else None,
                       "without_and_self": round(sum(y for _, y in both) / len(both), 3) if both else None,
                       "self_is_further_off": sum(y < x for x, y in both)}
    return out


def blind_pairs(moments: Sequence[Mapping[str, Any]], n: int, seed: str) -> tuple[str, dict[str, str]]:
    """(the page to choose from, the key). Only moments where both answers wrote something and they are not the same."""
    draw = random.Random(seed)
    usable = [m for m in moments if "self" in m and new_claims(m["without"]) and new_claims(m["self"])
              and {c["claim_text"] for c in new_claims(m["without"])} != {c["claim_text"] for c in new_claims(m["self"])}]
    key, parts = {}, ["# Which one says better what these events mean to Orion?\n\nSame moment, same events. Pick A, B or neither for each. A claim that the events do not bear out is not better."]
    for i, m in enumerate(sorted(draw.sample(usable, min(n, len(usable))), key=lambda m: m["as_of"]), 1):
        order = draw.sample(["without", "self"], 2)
        key[str(i)] = f"A={order[0]} B={order[1]}"
        parts.append(f"## {i}. {m['as_of'][:16]}")
        # What both answers rest on, together, so that a claim can be held against it.
        rests_on = {x["event_id"]: (x["occurred_at"], x["label"]) for arm in order for c in new_claims(m[arm]) for x in c["citations"]}
        parts.append("What happened:\n" + "\n".join(f"> {' '.join(label.split())}  " for _, label in sorted(rests_on.values())))
        parts += [f"**{letter}**\n" + "\n".join(f"- {c['claim_text']}" for c in new_claims(m[arm])) for letter, arm in zip("AB", order)]
    return "\n\n".join(parts) + "\n", key


def standing_pass(claims: Sequence[Mapping[str, Any]], drops: Sequence[Mapping[str, Any]], self_of: Callable[[datetime], Optional[SelfContext]],
                  events: Mapping[str, Mapping[str, Any]], bodies: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """What the checks beside Self would have said of the claims and drops that are stored. Counts only. ``claims``: rows of
    understanding_claim, each text once. Run it before the switch goes on, or a 0 afterward says nothing. A drop
    without an event may still be right: the event can stand on the claim that replaces it, or the drop answers a guess that went wrong."""
    out: Counter[str] = Counter(claims=len(claims), from_self=0, copies_an_event_excuses=0, copies_only_an_echo_would_excuse=0, unsaid_name=0)
    echoes: Counter[str] = Counter()
    for c in claims:
        me = self_of(c["created_at"])
        if me is None:
            out["no_words_then"] += 1
            continue
        said = [c[k] for k in ("claim_text", "expects", "ends_when") if c.get(k)]
        cited = [events[x["event_id"]] for x in c["citations_json"] if x["event_id"] in events]
        words = {str(e["event_id"]): evidence_text(e, bodies.get(str(e["event_id"]))).text for e in cited}
        firsts = [said_first(e, bodies.get(str(e["event_id"])), words[str(e["event_id"])]) for e in cited]
        if any(borrowed(s, me.texts(), ()) for s in said):
            refused = any(borrowed(s, me.texts(), firsts) for s in said)
            out["from_self" if refused else "copies_an_event_excuses"] += 1
            if refused and not any(borrowed(s, me.texts(), list(words.values())) for s in said):
                out["copies_only_an_echo_would_excuse"] += 1
                echoes.update({str(e["source_kind"]) for e in cited})
        out["unsaid_name"] += any(unsaid_names(s, me.texts(), [*words.values(), c.get("concern_text") or ""]) for s in said)
    ended = [d for d in drops if d["reason"] in MODEL_DROP_REASONS]
    return {**out, "echo_kinds": dict(echoes), "drops_by_the_model": len(ended), "drops_from_before_events_were_kept": sum("event_ids" not in d for d in ended),
            "drops_that_name_no_event": sum(d.get("event_ids") == [] for d in ended)}


def standing(conn: Any) -> dict[str, Any]:
    claims = conn.execute("SELECT DISTINCT ON (claim_text) claim_text, expects, ends_when, concern_text, citations_json, created_at "
                          "FROM understanding_claim ORDER BY claim_text, created_at").fetchall()
    drops = [d for r in conn.execute("SELECT dropped_claims FROM understanding_version UNION ALL SELECT dropped_claims FROM understanding_miss").fetchall()
             for d in r["dropped_claims"]]
    rows = conn.execute(EVENTS_BY_ID_SQL, {"ids": sorted({x["event_id"] for c in claims for x in c["citations_json"]})}).fetchall()
    words, pages = conn.execute(WORDS_SQL).fetchall(), conn.execute(PAGES_SQL).fetchall()
    return standing_pass(claims, drops, lambda at: self_at(at, words, pages, conn.execute(WANTS_THEN_SQL, {"at": at}).fetchall()),
                         {str(r["event_id"]): r for r in rows}, bench.read_bodies(conn, rows))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--turns", type=int, default=24, help="how many of Juniper's newest stored turns")
    ap.add_argument("--every-hours", type=float, default=3.0, help="leave out a turn this close to the one before it")
    ap.add_argument("--route", default="metacog_background")
    ap.add_argument("--judge-route", default="understanding_judge", help="empty: no judge")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL"), help="Redis that holds Prime's saved state")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--queue-wait", type=float, default=1800.0)
    ap.add_argument("--pairs", help="write the blind pairs here")
    ap.add_argument("--pairs-n", type=int, default=6)
    ap.add_argument("--out", help="save everything as JSON (mode 600)")
    ap.add_argument("--standing", action="store_true", help="only count what the checks would say of the stored claims and drops; no model")
    args = ap.parse_args(argv)
    if args.standing:
        with bench.connect(bench._live_tools()[1]()) as conn:
            print(json.dumps(standing(conn), indent=2))
        return 0
    if not args.out:
        raise SystemExit("--out is needed")
    if not args.bus_url:
        raise SystemExit("Prime's concerns are needed: set ORION_BUS_URL or --bus-url")
    call_gateway, default_dsn = bench._live_tools()

    def asker(route: str, max_tokens: int) -> Callable[[str, str], dict[str, Any]]:
        return lambda prompt, corr: call_gateway(args.gateway, route, prompt, max_tokens=max_tokens, timeout=args.timeout, queue_wait=args.queue_wait,
                                                 headers={"X-Orion-Caller": CALLER, "X-Orion-Correlation-Id": corr})

    ask, moments = asker(args.route, 1600), []
    result: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(), "route": args.route, "moments": moments}

    def save() -> None:
        bench.write_private(args.out, json.dumps(result, indent=1, default=str))

    with bench.connect(default_dsn()) as conn:
        words, pages = conn.execute(WORDS_SQL).fetchall(), conn.execute(PAGES_SQL).fetchall()
        turns: list[Mapping[str, Any]] = []
        for t in reversed(conn.execute(JUNIPER_TURNS_SQL, {"since": "-infinity", "until": "infinity", "n": 2000}).fetchall()):
            if not turns or t["ingested_at"] - turns[-1]["ingested_at"] >= timedelta(hours=args.every_hours):
                turns.append(t)
        turns = turns[-args.turns:]

        def beside(run: bench.Run, asked: Mapping[str, Any], checks: Mapping[str, Any]) -> None:
            before = {c.claim_text for c in asked["previous"]}
            moment: dict[str, Any] = {"as_of": run.as_of, "without": {**vars(run), "before": sorted(before)}}
            me = self_at(asked["as_of"], words, pages, conn.execute(WANTS_THEN_SQL, {"at": asked["as_of"]}).fetchall())
            for arm, who in (("again", None), *([("self", me)] if me else [])):
                shown = build_prompt(**asked, self_lines=who.lines() if who else ())
                alt = bench.Run(trigger=run.trigger, as_of=run.as_of, outcome="not_asked", correlation_id=f"{CALLER}-{uuid.uuid4()}",
                                prompt_chars=len(shown.prompt), previous=run.previous, prompt=shown.prompt)
                bench._ask_and_verify(conn, alt, shown, ask, **{**checks, "version_id": alt.correlation_id}, self_texts=who.texts() if who else ())
                moment[arm] = {**vars(alt), "before": sorted(before)}
            moment["self_refs"], moment["self_is_story"] = (me.refs(), bool(me.definition["is_story"])) if me else (None, None)
            moment["self_texts"] = me.texts() if me else []
            moments.append(moment)
            save()

        bench.replay(conn, turns, bench.load_prime_state(args.bus_url), ask, lambda line: print(line, flush=True), beside=beside)
        judge = asker(args.judge_route, 1200) if args.judge_route else None
        for m in moments if judge else ():
            claims = [UnderstandingClaimV1.model_validate(c) for a in ARMS if a in m for c in new_claims(m[a])]
            evidence = bench.read_standing(conn, claims, datetime.fromisoformat(m["as_of"]))
            m["retold"] = [f"{a}|{i}" for a in ARMS if a in m for i, c in enumerate(new_claims(m[a]))
                           if retells(c, m["self_texts"], [evidence.get(x["event_id"], "") for x in c["citations"]])]
            sheet = sheet_for(m, evidence)
            if not sheet.pairs:
                continue
            try:
                reply = judge(build_grade_prompt(sheet), f"{CALLER}-{uuid.uuid4()}")
                m["verdicts"] = {p.claim_id: v for p, v in zip(sheet.pairs, parse_verdicts(reply["text"], len(sheet.pairs)))}
                m["judge_model"] = reply["model"]
            except Exception as exc:  # noqa: BLE001 -- an unjudged moment is counted by its absence
                m["judge_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            save()
    result["summary"] = summary(moments)
    if args.pairs:
        page, result["key"] = blind_pairs(moments, args.pairs_n, result["at"])
        bench.write_private(args.pairs, page)
    save()
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
