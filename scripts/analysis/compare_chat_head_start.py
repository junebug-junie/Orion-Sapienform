#!/usr/bin/env python3
"""Orion's stance with and without the head start, on Juniper's own past turns (step 2 of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md: "blind comparison of answers").

  capture   save the stance prompts that were really sent for her turns. The bus mirror keeps about a day: run it soon after the turns.
  run       ask one local model (--lane), for each saved prompt:
              mind      the prompt as it was sent, with this message's Mind run in it
              again     the same prompt once more: how much two answers differ for no reason
              picture   Mind's part taken out and the head start put in: the standing picture and Prime's block of that time
            Then a judge picks the stance that reads her message better, without knowing which is which, in both orders. A pick counts
            only when both orders agree. It also judges ``mind`` against ``plant``, a stance made for another message: a judge that does
            not see through that one says nothing about the others.
  report    count again from the saved file. No model.

It compares stances, not whole replies: a reply is a turn of minutes, with tools. The picture is put together as it stood when the message
came in, from the stored versions, drops, grades and guesses. Prime's block is the one the turn's writer got about a minute later, without
its "tending" lines, which the head start never has.

A turn is counted under the route it was really sent on. The agent card runs the chat card's model, not Deep Thinker's: what it says of a
Deep Thinker turn (deep.thinker.v1) is about the prompt, not about that model. For that: --route deep.thinker.v1 --lane agent-deep, on a copy of the file.

One operator hold, never on the chat card. A recalled hold stops the run with exit 3; the same command goes on from what is saved.
Every file is private (mode 600): it holds conversation. Only counts go to stdout."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "scripts", REPO / "scripts" / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import benchmark_understanding_prompt as bench  # noqa: E402
from orion.cognition.prompt_render import prompt_environment  # noqa: E402
from orion.expecting.view import picture_lines  # noqa: E402
from orion.understanding.picture import picture_text, shown_claims  # noqa: E402
from orion.understanding.verify import claim_id_for  # noqa: E402

HOLDER = "operator:chat-head-start"
MIRROR = "/mnt/postgres/bus-mirror/data/bus_mirror.sqlite"
TEMPLATE = REPO / "orion/cognition/prompts/stance_react.j2"
STANCE_MARK = "internal stance reactor for unified Hub turns"
MIND_HEADER = "PRIOR SELF-SIGNAL (advisory — from Oríon's Mind"
# What can follow Mind's part in stance_react.j2. Mind's values are JSON on one line, so a line that starts like this is never inside it.
AFTER_MIND = re.compile(r"^(?:WHAT YOU ALREADY HOLD|MY DAY SO FAR|MY BODY RIGHT NOW|HOW I AM RUNNING|MY TRACK RECORD|(?:MY )?OPEN PROMISES|WHAT I KEEP COMING BACK TO|"
                        r"ATTENTION FRAME|PRIOR SELF-SIGNAL|POSTURE ASSESSMENT)\b", re.M)
ARMS = ("mind", "again", "picture")
RIVALS = ("again", "picture", "plant")
FLAGS = ("task_mode", "conversation_frame", "interaction_regime", "needs_self_model_check", "invites_emergence")
_WORD = re.compile(r"[\w']+")

INGRESS_SQL = """
SELECT correlation_id, ts, raw FROM cockpit_turn_sighting WHERE stage = 'ingress' AND seq = 0 AND ts > %(since)s ORDER BY ts
"""
BOOT_SQL = """
SELECT DISTINCT ON (correlation_id) correlation_id, ts, raw->>'prompt' AS prompt FROM cockpit_turn_sighting
WHERE correlation_id = ANY(%(ids)s) AND stage = 'motor_boot' ORDER BY correlation_id, ts
"""
VERSION_SQL = """
SELECT version_id, created_at FROM understanding_version WHERE coalesce(stored_at, created_at) <= %(at)s ORDER BY created_at DESC LIMIT 1
"""
CLAIMS_SQL = "SELECT * FROM understanding_claim WHERE version_id = %(id)s"
DROPS_SQL = "SELECT dropped_claims FROM understanding_miss WHERE created_at > %(since)s AND created_at <= %(at)s"
GRADES_SQL = """
SELECT grade_status, grade_summary, (thrown_out AND coalesce(thrown_out_at, recorded_at) <= %(at)s) AS thrown_out
FROM understanding_version_grade WHERE version_id = %(id)s AND recorded_at <= %(at)s ORDER BY recorded_at
"""
ROOTS_SQL = """
SELECT DISTINCT ON (claim_text) claim_text, claim_id FROM understanding_claim WHERE claim_text = ANY(%(texts)s) ORDER BY claim_text, created_at, claim_id
"""
GUESSES_SQL = """
SELECT e.expectation_id, e.root_claim_ids, e.family, e.orion_can_cause, e.item_text, e.word, e.usual_n, r.result, r.weight, r.settled_at
FROM mind_expectation e LEFT JOIN mind_expectation_result r ON r.expectation_id = e.expectation_id AND r.settled_at <= %(at)s
WHERE e.with_picture AND e.placed_at <= %(at)s AND e.root_claim_ids && %(roots)s::text[]
"""
ANSWERS_SQL = """
SELECT expectation_id, root_claim_id, answer, shown_count FROM understanding_miss_answer WHERE root_claim_id = ANY(%(roots)s) AND answered_at <= %(at)s
"""


# ----------------------------------------------------------------------------------------------- pure

def utc(t: Any) -> datetime:
    t = t if isinstance(t, datetime) else datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def head_start_part(text: str, template: Optional[str] = None) -> str:
    """The head start as stance_react.j2 writes it, so the test asks with the words the live turn would get."""
    found = re.search(r"\{% if intent_head_start is defined and intent_head_start %\}\n(.*?)\{% endif %\}", template or TEMPLATE.read_text(), re.S)
    if found is None:
        raise ValueError("stance_react.j2 has no head-start part any more")
    return prompt_environment().from_string(found.group(1)).render(intent_head_start=text)


def swap_mind(prompt: str, head_start: str) -> str:
    """The prompt with Mind's part taken out and the head start in its place."""
    begin = prompt.find(MIND_HEADER)
    end = AFTER_MIND.search(prompt, begin + len(MIND_HEADER)) if begin >= 0 else None
    if end is None:
        raise ValueError("this prompt has no Mind part, or nothing known comes after it")
    return prompt[:begin] + head_start.rstrip("\n") + "\n" + prompt[end.start():]


def prime_block_of(boot_prompt: str) -> Optional[str]:
    """Prime's block as the writer got it, without the tending lines. None when it was stale or absent: the live turn would run Mind."""
    # Only its own lines: what follows it can be her message and the live stance, which had Mind.
    found = re.search(r"^PRIME \(my slow loop[^\n]*ago:\n(?:(?:- |\()[^\n]*(?:\n|\Z))+", boot_prompt, re.M)
    return None if found is None else "\n".join(line for line in found.group(0).strip().split("\n") if not line.startswith("- tending:"))


def stance_of(reply: str) -> Optional[dict[str, Any]]:
    """The stance, or None when the reply is not one: no JSON object, or no imperative."""
    try:
        got = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
    except ValueError:
        return None
    return got if isinstance(got, dict) and str(got.get("imperative") or "").strip() else None


def shown(stance: Mapping[str, Any]) -> str:
    """What the judge and the reader see of a stance."""
    s = stance.get("stance_harness_slice") or {}
    reasons = f"\nReasons: {stance['disposition_reasons']}" if stance.get("disposition_reasons") else ""
    return (f"Disposition: {stance.get('disposition')}{reasons}\nApproach: {stance['imperative']}\nTone: {stance.get('tone')}\n"
            f"Kind of turn: {s.get('task_mode')}, {s.get('conversation_frame')}\nPriorities: {', '.join(map(str, s.get('response_priorities') or []))}")


def alike(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, float]:
    one, two = (set(_WORD.findall(f"{x['imperative']} {x.get('tone')}".lower())) for x in (a, b))
    f, g = (x.get("stance_harness_slice") or {} for x in (a, b))
    return {"words": len(one & two) / len(one | two), "disposition": float(a.get("disposition") == b.get("disposition")),
            "flags": sum(f.get(k) == g.get(k) for k in FLAGS) / len(FLAGS),
            "needs": float(set(f.get("needs") or ()) == set(g.get("needs") or ()))}


def judge_prompt(message: str, before: Sequence[str], a: str, b: str) -> str:
    talk = "\n".join(before)[-6000:] or "(nothing before it)"
    return (f"Juniper wrote a message to Orion. Before Orion answers, Orion writes a short plan for the answer. Two plans follow.\n\n"
            f"THE CONVERSATION BEFORE\n{talk}\n\nJUNIPER'S MESSAGE\n{message[:6000]}\n\nPLAN A\n{a}\n\nPLAN B\n{b}\n\n"
            "Which plan reads her message better: what she means, what it answers or points back to, and what she wants from the reply? "
            "Length and style do not count.\n"
            'Answer with JSON only: {"why": "<one sentence>", "better": "A" or "B" or "same"}')


def pick_of(reply: str) -> Optional[str]:
    try:
        got = json.loads(reply[reply.index("{"):reply.rindex("}") + 1]).get("better")
    except (ValueError, AttributeError):
        return None
    return got if got in ("A", "B", "same") else None


def verdict(first: Optional[str], second: Optional[str]) -> str:
    """``first``: the pick with ``mind`` as A. ``second``: with ``mind`` as B. A side wins only when both orders say so."""
    if first is None or second is None:
        return "unread"
    if (first, second) in (("A", "B"), ("B", "A")):
        return "mind" if first == "A" else "rival"
    return "same" if first == second == "same" else "split"


def summary(turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    asks = [a for t in turns for a in t.get("asks", ())]
    out: dict[str, Any] = {"turns": len(turns), "asks_per_arm": len(asks), "left_out": dict(Counter(t["skip"] for t in turns if t.get("skip")))}
    for arm in ARMS:
        got = [a[arm] for a in asks if arm in a]
        out[arm] = {"asked": len(got), "not_a_stance": sum(g["stance"] is None for g in got),
                    "disposition": dict(Counter(d if (d := g["stance"].get("disposition")) in ("proceed", "defer", "refuse") else "other" for g in got if g["stance"])),
                    "no_evidence_refs": sum(not g["stance"].get("evidence_refs") for g in got if g["stance"]),
                    "prompt_tokens_median": bench.percentile([g["prompt_tokens"] for g in got if g.get("prompt_tokens")], 0.5)}
    for rival in ("again", "picture"):
        both = [alike(a["mind"]["stance"], a[rival]["stance"]) for a in asks if all(x in a and a[x]["stance"] for x in ("mind", rival))]
        out[f"mind_and_{rival}_alike"] = {"n": len(both), **{k: round(sum(x[k] for x in both) / len(both), 3) for k in (both[0] if both else ())}}
    for rival in RIVALS:
        said = [[verdict(*a["judged"][rival]) for a in t.get("asks", ()) if rival in a.get("judged", {})] for t in turns]
        out[f"judge_mind_against_{rival}"] = {
            "asks": dict(Counter(v for vs in said for v in vs)), "not_judged": len(asks) - sum(map(len, said)),
            # Rounds of one turn are not separate turns: here a turn counts once, for the side with more wins.
            "turns": dict(Counter("mind" if (d := vs.count("mind") - vs.count("rival")) > 0 else "rival" if d < 0 else "neither" for vs in said if vs))}
    return out


def report(result: Mapping[str, Any]) -> dict[str, Any]:
    """All turns, then apart by the route each was really sent on."""
    routes = sorted({t["route"] for t in result["turns"] if t.get("route")})
    return {"model_asked": result.get("model"), "all": summary(result["turns"]),
            **{r: summary([t for t in result["turns"] if t.get("route") == r]) for r in routes}}


def blind_page(turns: Sequence[Mapping[str, Any]], seed: str) -> tuple[str, dict[str, str]]:
    """(the page to choose from, the key). One pair for each turn, from its first ask that has both."""
    draw, key = random.Random(seed), {}
    parts = ["# Which plan reads the message better?\n\nTwo plans Orion could have made before answering. Pick A, B or neither."]
    for t in turns:
        ask = next((a for a in t.get("asks", ()) if all(x in a and a[x]["stance"] for x in ("mind", "picture"))), None)
        if ask is None:
            continue
        order, n = draw.sample(["mind", "picture"], 2), str(len(key) + 1)
        key[n] = f"A={order[0]} B={order[1]}"
        parts.append(f"## {n}. {t['at'][:16]}\n\n" + "\n".join(f"> {line}  " for line in t["message"][:1500].splitlines()))
        parts += [f"**{letter}**\n\n{shown(ask[arm]['stance'])}".replace("\n", "  \n") for letter, arm in zip("AB", order)]
    return "\n\n".join(parts) + "\n", key


def before_message(prompt: str) -> list[str]:
    """The dialogue before the message, as the stance prompt shows it."""
    found = re.search(r"^- recent_conversation:.*?\n(.*?)^- association:", prompt, re.S | re.M)
    return [line for line in found.group(1).splitlines()
            if line.strip() and not line.startswith(("  Read user_message against", "  imperative and tone for"))] if found else []


# ------------------------------------------------------------------------------------------- reading

def picture_at(conn: Any, at: datetime) -> tuple[Optional[str], Optional[str], Optional[float]]:
    """(the picture's text as a turn at ``at`` would have got it, why there is none, its age in seconds)."""
    version = conn.execute(VERSION_SQL, {"at": at}).fetchone()
    if version is None:
        return None, "no_version", None
    params = {"id": version["version_id"], "at": at, "since": version["created_at"]}
    gone = {d["claim_id"] for r in conn.execute(DROPS_SQL, params).fetchall() for d in r["dropped_claims"]}
    rows = conn.execute(CLAIMS_SQL, params).fetchall()
    place = {claim_id_for(version["version_id"], i): i for i in range(len(rows))}  # a claim id is a hash of its place
    claims = [{**r, "citations": r["citations_json"]} for r in sorted(rows, key=lambda r: (place.get(r["claim_id"], len(rows)), r["claim_id"]))
              if r["claim_id"] not in gone]
    age = (at - version["created_at"]).total_seconds()
    if not claims:
        return None, "emptied", age
    grades = conn.execute(GRADES_SQL, params).fetchall()
    graded = next((g for g in grades if g["grade_status"] == "graded"), None)
    status = ("thrown_out" if any(g["thrown_out"] for g in grades) else "graded" if graded else
              "never_checked" if age > 86400 else "not_checked_yet")
    said = (graded["grade_summary"].get("claims") or {}) if graded and status == "graded" else {}
    first = {r["claim_text"]: r["claim_id"] for r in conn.execute(ROOTS_SQL, {"texts": [c["claim_text"] for c in claims]}).fetchall()}
    roots = {c["claim_id"]: first.get(c["claim_text"], c["claim_id"]) for c in claims}
    params["roots"] = sorted(set(roots.values()))
    guesses = [{**g, "event_id": None} for g in conn.execute(GUESSES_SQL, params).fetchall()]
    lines = picture_lines(shown_claims(claims), guesses, now=at, roots=roots, answers=conn.execute(ANSWERS_SQL, params).fetchall())
    return picture_text(created_at=version["created_at"], claims=claims, grade_status=status, now=at, notes={x.claim_id: x.notes for x in lines},
                        verdicts={k: str(v.get("verdict")) for k, v in said.items()}), None, age


def first_row_at(db: sqlite3.Connection, t: datetime, lo: int, hi: int) -> int:
    """The mirror has no index on time, and its rows are in time order: halve the range."""
    while lo < hi:
        mid = (lo + hi) // 2
        row = db.execute("SELECT timestamp FROM bus_events WHERE rowid >= ? ORDER BY rowid LIMIT 1", (mid,)).fetchone()
        lo, hi = (mid + 1, hi) if row is not None and utc(row[0]) < t else (lo, mid)
    return lo


def sent_prompt(db: sqlite3.Connection, corr: str, begin: int, end: int, step: int = 2000) -> Optional[dict[str, Any]]:
    """The payload of the call: its messages, and the route it went on."""
    for at in range(begin, end + 1, step):
        for (env,) in db.execute("SELECT envelope_json FROM bus_events WHERE rowid BETWEEN ? AND ? AND channel = 'orion:exec:request:LLMGatewayService'",
                                 (at, min(end, at + step - 1))).fetchall():
            if STANCE_MARK in env and corr in env:
                return json.loads(env)["payload"]
    return None


def save_private(path: str, value: Any) -> None:
    """Beside the old file, then in its place: a kill half way must not lose prompts that the mirror no longer has."""
    out = Path(path).expanduser()
    bench.write_private(f"{out}.new", json.dumps(value, indent=1))
    os.replace(f"{out}.new", out)


def capture(args: argparse.Namespace) -> int:
    if Path(args.file).expanduser().exists():
        raise SystemExit("that file is there already, and may hold answers: name another one")
    with bench.connect(bench._live_tools()[1]()) as conn:
        came = [r for r in conn.execute(INGRESS_SQL, {"since": datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=args.hours)}).fetchall()
                if isinstance(r["raw"], dict) and {"mode", "surface_context"} <= r["raw"].keys()]
        boots = {r["correlation_id"]: r for r in conn.execute(BOOT_SQL, {"ids": [r["correlation_id"] for r in came]}).fetchall()}
        db = sqlite3.connect(f"file:{args.mirror}?mode=ro", uri=True, timeout=30)
        lo, hi = (db.execute(f"SELECT {f}(rowid) FROM bus_events").fetchone()[0] for f in ("min", "max"))  # apart: both at once reads the whole table
        turns: list[dict[str, Any]] = []
        for r in came:
            at, boot = utc(r["ts"]), boots.get(r["correlation_id"])
            end = (utc(boot["ts"]) if boot else at + timedelta(minutes=6)) + timedelta(seconds=5)
            sent = sent_prompt(db, r["correlation_id"], first_row_at(db, at, lo, hi), first_row_at(db, end, lo, hi))
            messages = sent["messages"] if sent else None
            picture, why, age = picture_at(conn, at)
            prime = prime_block_of(boot["prompt"]) if boot else None
            why = ("prompt_not_kept" if messages is None else "no_mind_part" if MIND_HEADER not in messages[0]["content"] else
                   why or ("picture_too_old" if age > 86400 else None if prime else "no_prime_block"))
            turns.append({"id": r["correlation_id"], "at": at.isoformat(), "message": r["raw"].get("user_message") or "", "messages": messages,
                          "route": sent["route"] if sent else None,
                          "picture": picture, "prime": prime, "picture_age_h": round(age / 3600, 1) if age is not None else None,
                          **({"skip": why} if why else {})})
    save_private(args.file, {"at": datetime.now(timezone.utc).isoformat(), "turns": turns})
    print(json.dumps({"her_turns": len(turns), "usable": sum("skip" not in t for t in turns), "left_out": dict(Counter(t["skip"] for t in turns if "skip" in t)),
                      "picture_age_h": [t["picture_age_h"] for t in turns if "skip" not in t]}))
    return 0


# -------------------------------------------------------------------------------------------- asking

def run(args: argparse.Namespace) -> int:
    from orion.evals.leased_llm import EXIT_RECALLED, EXIT_UNAVAILABLE, LaneCallError, LaneRecalled, LaneUnavailable, operator_lane_sync

    path = Path(args.file).expanduser()
    result = json.loads(path.read_text())
    turns = [t for t in result["turns"] if "skip" not in t and args.route in (None, t["route"])]
    save = lambda: save_private(args.file, result)  # noqa: E731

    def ask(lane: Any, messages: Sequence[Mapping[str, str]], max_tokens: int, temperature: float) -> dict[str, Any]:
        got = lane.chat({"messages": list(messages), "max_tokens": max_tokens, "temperature": temperature, "stream": False,
                         "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}, args.timeout)
        result["model"] = got.get("model")
        return {"text": got["choices"][0]["message"].get("content") or "", "prompt_tokens": (got.get("usage") or {}).get("prompt_tokens")}

    code = 0
    try:
        with operator_lane_sync(args.lane, holder=HOLDER, bus_url=args.bus_url, gateway=args.gateway, queue_wait_sec=args.queue_wait) as lane:
            for n in range(args.repeats):
                for t in turns:
                    asks = t.setdefault("asks", [])
                    if len(asks) <= n:
                        asks.append({})
                    head = head_start_part(f"{t['picture']}\n\n{t['prime']}")
                    for arm in ARMS:
                        if arm in asks[n]:
                            continue
                        system, *rest = t["messages"]
                        sent = [{**system, "content": swap_mind(system["content"], head)} if arm == "picture" else system, *rest]
                        got = ask(lane, sent, 8000, 0.7)
                        if stance_of(got["text"]) is None:  # once more, for every arm alike
                            got = ask(lane, sent, 8000, 0.7)
                        asks[n][arm] = {"stance": stance_of(got["text"]), "text": got["text"], "prompt_tokens": got["prompt_tokens"]}
                        save()
                    print(f"asked {t['at'][:16]} round {n + 1}", flush=True)
            for n in range(args.repeats):
                for i, t in enumerate(turns):
                    mine, judged = t["asks"][n], t["asks"][n].setdefault("judged", {})
                    other = turns[(i + len(turns) // 2) % len(turns)]["asks"][n]["mind"]["stance"] if len(turns) > 1 else None
                    for rival in RIVALS:
                        theirs = other if rival == "plant" else mine[rival]["stance"]
                        if rival in judged or not theirs or not mine["mind"]["stance"]:
                            continue
                        a, b, before = shown(mine["mind"]["stance"]), shown(theirs), before_message(t["messages"][0]["content"])
                        judged[rival] = [pick_of(ask(lane, [{"role": "user", "content": judge_prompt(t["message"], before, *pair)}], 400, 0.0)["text"])
                                         for pair in ((a, b), (b, a))]
                        save()
                    print(f"judged {t['at'][:16]} round {n + 1}", flush=True)
    except LaneRecalled as exc:
        print(f"stopped: {exc}. The same command goes on from here.", file=sys.stderr)
        code = EXIT_RECALLED
    except LaneCallError as exc:
        print(f"stopped: the call failed, http {exc.status}", file=sys.stderr)  # the message can quote the prompt
        code = 1
    except LaneUnavailable as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        code = EXIT_UNAVAILABLE
    page, result["key"] = blind_page(turns, result["at"])
    bench.write_private(args.pairs or str(path.with_suffix(".pairs.md")), page)
    save()
    print(json.dumps(report(result), indent=2))
    return code


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("capture", "run", "report"))
    ap.add_argument("--file", required=True, help="the private file that holds the prompts and, after run, the answers")
    ap.add_argument("--hours", type=float, default=26.0, help="capture: how far back")
    ap.add_argument("--mirror", default=MIRROR)
    ap.add_argument("--repeats", type=int, default=2, help="run: rounds of all three arms for each turn")
    ap.add_argument("--lane", default="agent", choices=("agent", "agent-deep"))
    ap.add_argument("--route", help="run: only turns that were sent on this route")
    ap.add_argument("--pairs", help="run: the blind page (default: beside --file)")
    ap.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL"))
    ap.add_argument("--gateway", default=os.environ.get("ORION_LLM_GATEWAY_URL"))
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--queue-wait", type=float, default=6 * 3600.0)
    args = ap.parse_args(argv)
    if args.what == "report":
        print(json.dumps(report(json.loads(Path(args.file).expanduser().read_text())), indent=2))
        return 0
    return capture(args) if args.what == "capture" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
