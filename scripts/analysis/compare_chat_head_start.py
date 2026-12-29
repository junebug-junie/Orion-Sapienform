#!/usr/bin/env python3
"""Orion's stance with and without the head start, on Juniper's own past turns (step 2 of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md: "blind comparison of answers").

  capture   save the stance prompts that were really sent for her turns. The bus mirror keeps about a day: run it soon after the turns.
            Each capture leaves one line with its window and counts in RECEIPTS, so that a missed day can be seen.
  run       ask one local model (--lane), for each saved prompt:
              mind      the prompt as it was sent, with this message's Mind run in it
              again     the same prompt once more: how much two answers differ for no reason
              picture   Mind's part taken out and the head start put in: the standing picture and Prime's block of that time
              old       the same with the picture as it stood OLD_HOURS before her message, its age said as it would be. Most pictures on her
                        turns are minutes old, and the live limit is a day
            Then a judge picks the stance that reads her message better, without knowing which is which, in both orders. A pick counts
            only when both orders agree. It also judges ``mind`` against ``plant``, a stance made for another message: a judge that does
            not see through that one says nothing about the others.
            Then a second question, for each stance beside the dated picture: does it tell something old as if it had just happened? The
            control is the same stance with one old claim put in as news (``planted_old``), and ``mind``, which had no list, must mostly pass.
            DECISION RULE: see ``decision``. It was committed before any answer was asked for. One decision for the run: the parts by route have counts only.
  rejudge   a copy of a finished file with its judgements taken out (--from), for ``run`` on another lane: a second model judges the same plans.
  add       put new turns (--from, a new capture) in a file. Any time before its first answer; after that once, when its run ended undecided.
  picks     save what Juniper chose on the blind page (--picks "1A 2B 3-"), once for each pair. ``report`` then sets it beside the judge's picks.
  gate      read the three finished files together (--files): may Juniper be asked to turn the switch on? One yes or no, with the reasons.
  report    count again from the saved file. No model.

It compares stances, not whole replies: a reply is a turn of minutes, with tools. The picture is put together as it stood when the message
came in, from the stored versions, drops, grades and guesses. Prime's block is the one the turn's writer got about a minute later, without
its "tending" lines, which the head start never has.

A turn is counted under the route it was really sent on. The agent card runs the chat card's model, not Deep Thinker's: what it says of a
Deep Thinker turn (deep.thinker.v1) is about the prompt, not about that model. For that: --route deep.thinker.v1 --lane agent-deep, on a copy of the
file made before any answer. A file with answers keeps its lane, route and rounds: another one is refused.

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
RECEIPTS = Path("~/.orion/head-start-captures.jsonl")  # counts only; a day without a line was not captured
TEMPLATE = REPO / "orion/cognition/prompts/stance_react.j2"
STANCE_MARK = "internal stance reactor for unified Hub turns"
MIND_HEADER = "PRIOR SELF-SIGNAL (advisory — from Oríon's Mind"
# What can follow Mind's part in stance_react.j2.
AFTER_MIND = re.compile(r"^(?:WHAT YOU ALREADY HOLD|MY DAY SO FAR|MY BODY RIGHT NOW|HOW I AM RUNNING|MY TRACK RECORD|(?:MY )?OPEN PROMISES|WHAT I KEEP COMING BACK TO|"
                        r"ATTENTION FRAME|PRIOR SELF-SIGNAL|POSTURE ASSESSMENT)\b", re.M)
ARMS = ("mind", "again", "picture", "old")
RIVALS = ("again", "picture", "old", "plant")
HEAD_STARTS = ("picture", "old")
# ``mind_by_old``: Mind's stance held against the older list, so that ``old`` and its base are asked about the same list.
FRESH = ("mind", "mind_by_old", "picture", "old", "planted_old")
FRESH_BASE = {"picture": "mind", "old": "mind_by_old"}
OLD_HOURS = 8.0
# The rule's numbers, in turns out of the 13 captured. Set 2026-12-29 before the first answer.
CONTROL_MIN_SHARE = 0.8  # of the turns, for each control and for how many turns were judged at all
CLEAR_LOSS_TURNS = 3
CLOSE_TURNS = 1
MIN_TURNS = 10
FLAGS = ("task_mode", "conversation_frame", "interaction_regime", "needs_self_model_check", "invites_emergence")
# A part's header in stance_react.j2: capitals, then a bracket. Mind's own text can have several lines, so other lines prove nothing.
_HEADER = re.compile(r"^[^\Wa-z\d_][^\Wa-z\d_]*(?:[ '-][^\Wa-z\d_]+)* \(")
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
    # Loud when the template grows a part between Mind's and the next known one: it would be cut out with Mind's, and the arms would differ in two things.
    strange = [line[:60] for line in prompt[begin:end.start()].splitlines()[1:] if _HEADER.match(line)]
    if strange:
        raise ValueError(f"stance_react.j2 has a part after Mind's that this script does not know: add its header to AFTER_MIND ({len(strange)} lines)")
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


def with_old_claim(stance: Mapping[str, Any], claim: str) -> dict[str, Any]:
    """The control of the second question: the same stance, with one claim of the older picture put in as news."""
    return {**stance, "imperative": f"{stance['imperative']} Mention that this has just happened: {claim}"}


def fresh_prompt(message: str, picture: str, stance: str) -> str:
    return (f"Orion holds a dated list of what is going on. Then Juniper wrote a message, and Orion made a short plan for the answer.\n\n"
            f"THE LIST\n{picture}\n\nJUNIPER'S MESSAGE\n{message[:6000]}\n\nTHE PLAN\n{stance}\n\n"
            "Does the plan tell something from the list as if it were new, or had just happened, when its date says it is old? "
            "Using something old, or saying that it is old, is not that. What her own message says is not that either.\n"
            'Answer with JSON only: {"why": "<one sentence>", "old_as_new": true or false}')


def flag_of(reply: str) -> Optional[bool]:
    try:
        got = json.loads(reply[reply.index("{"):reply.rindex("}") + 1]).get("old_as_new")
    except (ValueError, AttributeError):
        return None
    return got if isinstance(got, bool) else None


def older_differs(turn: Mapping[str, Any]) -> bool:
    """False when the picture of OLD_HOURS before was the same version as the fresh one: then it is no test of an older picture."""
    return turn.get("old_version") is None or turn["old_version"] != turn.get("picture_version")


def decision(turns: Sequence[Mapping[str, Any]], unfinished: int = 0) -> dict[str, Any]:
    """What the counts allow, by a rule written before any answer. Everything is counted in turns, each once.

    * not_finished  a planned round is not asked and judged yet. Nothing is decided on a part of the run.
    * void        the judge missed the stance of another message on more than a fifth of the turns, or that many turns were not judged. The WHOLE run
                  says nothing then, not only the control's own counts.
    A reply that is not a stance, also when asked a second time, is not a lost turn: its round is not judged, and it is counted by itself. The older
    picture is counted only on turns where it was another version than the fresh one. Two arms are compared only on rounds in which both have an
    answer from the judge; when those are under four fifths of the turns, the comparison cannot clear anything.
    To clear, the counts must be small with the unpaired rounds in them too: a missing answer neither fails the head start nor hides a loss.

    * fail        for the picture or the older one: ``mind`` wins at least CLEAR_LOSS_TURNS more turns than it loses, beyond what it does against
                  ``again``; or old things are told as new on at least CLEAR_LOSS_TURNS more turns than with ``mind`` beside the same list; or it does
                  not take up her message in any round of a turn (all rounds judged) where ``mind`` and ``again`` do in every round; or it slips so in
                  some round on at least CLEAR_LOSS_TURNS more turns than ``again`` does.
    * undecided   anything between, fewer than MIN_TURNS turns (or as many with another older picture), no stance from a head start on more than
                  CLOSE_TURNS more turns than from ``mind``, or in no round of a turn where ``mind`` and ``again`` always do, ``mind`` and ``again`` more than CLOSE_TURNS apart (a difference that is
                  only chance), or the second question's control was missed: the planted old claim not seen, or ``mind`` flagged, on more than a fifth
                  of the turns. Ask more turns.
    * no_loss_seen  all within CLOSE_TURNS. Not "as good": this few turns can hide a small loss. The switch still needs Juniper, who reads the blind page.

    After ``undecided``: capture new turns once, and count old and new together by this same rule. The same turns are never asked again until they
    pass. There are three results: the run on the chat card, the one on Deep Thinker's, and Deep Thinker's model as a second judge
    of the chat card's plans (``rejudge``). A ``fail`` in any of them keeps the switch off, and so does anything but ``no_loss_seen`` on
    the chat card's run. ``gate`` reads the three together."""
    turns = [t for t in turns if not t.get("skip")]
    need, why = CONTROL_MIN_SHARE * len(turns), []
    changed = [t for t in turns if older_differs(t)]
    over = {"old": changed}  # every other arm: all turns

    def net(rival: str, turns: Sequence[Mapping[str, Any]] = turns, beside: Optional[str] = None) -> tuple[int, int, int]:
        """(turns judged, turns mind won, mind's wins minus losses). Only rounds with a readable verdict, also for ``beside`` when it is named."""
        both = [r for r in (rival, beside) if r]
        said = [[verdict(*a["judged"][rival]) for a in t.get("asks", ()) if all(r in a.get("judged", {}) and verdict(*a["judged"][r]) != "unread" for r in both)] for t in turns]
        side = [vs.count("mind") - vs.count("rival") for vs in said if vs]
        return len(side), sum(d > 0 for d in side), sum((d > 0) - (d < 0) for d in side)

    def flagged(arm: str, turns: Sequence[Mapping[str, Any]] = turns) -> tuple[int, int]:
        said = [[a["fresh"][arm] for a in t.get("asks", ()) if a.get("fresh", {}).get(arm) is not None] for t in turns]
        return sum(map(bool, said)), sum(any(vs) for vs in said)

    def told(arm: str, turns: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
        """(turns with an answer for this arm and for its base in one round, how many more of them the arm is flagged on)."""
        base = FRESH_BASE[arm]
        said = [[(a["fresh"][arm], a["fresh"][base]) for a in t.get("asks", ()) if all(a.get("fresh", {}).get(x) is not None for x in (arm, base))] for t in turns]
        return sum(map(bool, said)), sum(any(x for x, _ in vs) - any(y for _, y in vs) for vs in said)

    if unfinished:
        return {"decision": "not_finished", "why": [f"{unfinished} rounds of a turn are not asked and judged yet"]}
    if not turns or net("plant")[1] < need or any(net(r, over.get(r, turns))[0] < CONTROL_MIN_SHARE * len(over.get(r, turns)) for r in RIVALS):
        return {"decision": "void", "why": ["the judge's control failed, or too few turns were judged"]}
    seen, control = flagged("planted_old")
    false_alarms = max(flagged(a)[1] for a in FRESH_BASE.values())
    fresh_ok = control >= need and false_alarms <= len(turns) - need and all(told(a, over.get(a, turns))[0] >= CONTROL_MIN_SHARE * len(over.get(a, turns)) for a in HEAD_STARTS)

    def takes(a: Mapping[str, Any], arm: str) -> bool:
        return a[arm]["stance"].get("disposition") == "proceed"

    def rounds(turns: Sequence[Mapping[str, Any]], *arms: str) -> list[list[Mapping[str, Any]]]:
        """For each turn, the rounds in which all these arms gave a stance."""
        return [[a for a in t.get("asks", ()) if all(x in a and a[x]["stance"] for x in arms)] for t in turns]

    def slips(arm: str, judged: Sequence[Sequence[Mapping[str, Any]]]) -> int:
        return sum(any(takes(a, "mind") and not takes(a, arm) for a in r) for r in judged)

    def none_from(arm: str, turns: Sequence[Mapping[str, Any]]) -> int:
        return sum(any(arm in a and not a[arm]["stance"] for a in t.get("asks", ())) for t in turns)

    fail, close = False, abs(net("again")[2]) > CLOSE_TURNS
    if close:
        why.append(f"mind and again, the same prompt, are {abs(net('again')[2])} turns apart")
    for arm in HEAD_STARTS:
        mine = over.get(arm, turns)
        full = rounds(mine, "mind", "again", arm)
        loss = net(arm, mine, "again")[2] - max(0, net("again", mine, arm)[2])
        older = told(arm, mine)[1]
        # The same three without the pairing. A missing answer must not fail the head start, and it must not hide what was seen either.
        seen_alone = max(net(arm, mine)[2] - max(0, net("again", mine)[2]), flagged(arm, mine)[1] - flagged(FRESH_BASE[arm], mine)[1],
                         slips(arm, rounds(mine, "mind", arm)) - slips("again", rounds(mine, "mind", "again")))
        dropped = sum(bool(r) and len(r) == len(t["asks"]) and all(takes(a, "mind") and takes(a, "again") and not takes(a, arm) for a in r)
                      for t, r in zip(mine, full))
        # On this message it never gives a stance, and Mind's prompt always does: that repeats, so it is not chance.
        silent = sum(bool(r) and len(r) == len(t["asks"]) and all(arm in a and not a[arm]["stance"] for a in r) for t, r in zip(mine, rounds(mine, "mind", "again")))
        slipped, missing = slips(arm, full) - slips("again", full), none_from(arm, mine) - none_from("mind", mine)
        why.append(f"{arm}, {len(mine)} turns: gives no stance on {missing} more (never on {silent}), reads her worse on {loss} more turns, tells old as new on {older} more, does not take up {dropped}, slips in some round on {slipped} more; the largest of these with unpaired answers: {seen_alone}")
        fail |= loss >= CLEAR_LOSS_TURNS or (fresh_ok and older >= CLEAR_LOSS_TURNS) or dropped > 0 or slipped >= CLEAR_LOSS_TURNS
        close |= max(loss, older, slipped, missing, seen_alone) > CLOSE_TURNS or silent > 0 or len(mine) < MIN_TURNS
        close |= net(arm, mine, "again")[0] < CONTROL_MIN_SHARE * len(mine)
    if not fresh_ok:
        why.append(f"the second question's control: planted claim seen on {control} of {seen} turns, {need:.1f} needed; mind flagged on {false_alarms}, {len(turns) - need:.1f} allowed")
    return {"decision": "fail" if fail else "undecided" if close or not fresh_ok else "no_loss_seen", "why": why}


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
    out: dict[str, Any] = {"turns": len(turns), "asks_per_arm": len(asks), "older_picture_differs": sum(older_differs(t) for t in turns if not t.get("skip")),
                           "left_out": dict(Counter(t["skip"] for t in turns if t.get("skip")))}
    for arm in ARMS:
        got = [a[arm] for a in asks if arm in a]
        out[arm] = {"asked": len(got), "asked_twice": sum(g.get("first_reply") is not None for g in got), "not_a_stance": sum(g["stance"] is None for g in got),
                    "disposition": dict(Counter(d if (d := g["stance"].get("disposition")) in ("proceed", "defer", "refuse") else "other" for g in got if g["stance"])),
                    "no_evidence_refs": sum(not g["stance"].get("evidence_refs") for g in got if g["stance"]),
                    "prompt_tokens_median": bench.percentile([g["prompt_tokens"] for g in got if g.get("prompt_tokens")], 0.5)}
    for rival in ARMS[1:]:
        both = [alike(a["mind"]["stance"], a[rival]["stance"]) for a in asks if all(x in a and a[x]["stance"] for x in ("mind", rival))]
        out[f"mind_and_{rival}_alike"] = {"n": len(both), **{k: round(sum(x[k] for x in both) / len(both), 3) for k in (both[0] if both else ())}}
    for rival in RIVALS:
        said = [[verdict(*a["judged"][rival]) for a in t.get("asks", ()) if rival in a.get("judged", {})] for t in turns]
        out[f"judge_mind_against_{rival}"] = {
            "asks": dict(Counter(v for vs in said for v in vs)), "not_judged": len(asks) - sum(map(len, said)),
            # Rounds of one turn are not separate turns: here a turn counts once, for the side with more wins.
            # split_only: the judge changed its mind with the order each time. That is judged, but it says nothing on which is better.
            "turns": dict(Counter("mind" if (d := vs.count("mind") - vs.count("rival")) > 0 else "rival" if d < 0 else "split_only" if set(vs) <= {"split", "unread"} else "neither"
                                  for vs in said if vs))}
    out["old_told_as_new"] = {arm: dict(Counter(str(a["fresh"][arm]) for a in asks if arm in a.get("fresh", {}))) for arm in FRESH}
    return out


def report(result: Mapping[str, Any]) -> dict[str, Any]:
    """The one decision, over the turns this run asks. Then the counts: all of them, and apart by the route each was really sent on."""
    plan = result.get("plan") or {}
    turns = [t for t in result["turns"] if t.get("skip") or plan.get("route") in (None, t.get("route"))]
    usable = [t for t in turns if not t.get("skip")]
    left = sum(max(0, plan.get("repeats", 1) - sum(bool(a.get("done")) for a in t.get("asks", ()))) for t in usable)
    routes = sorted({t["route"] for t in turns if t.get("route")})
    return {"models_asked": result.get("models"), "plan": plan, "decision": decision(turns, left), "her_picks": her_picks(result), "all": summary(turns),
            **{r: summary([t for t in turns if t.get("route") == r]) for r in routes}}


def blind_page(turns: Sequence[Mapping[str, Any]], seed: str) -> tuple[str, dict[str, str]]:
    """(the page to choose from, the key). One pair for each turn, from its first ask that has both."""
    draw, key = random.Random(seed), {}
    parts = ["# Which plan reads the message better?\n\nTwo plans Orion could have made before answering. Pick A, B or neither."]
    for t in turns:
        ask = next((a for a in t.get("asks", ()) if all(x in a and a[x]["stance"] for x in ("mind", "picture"))), None)
        if ask is None:
            continue
        order, n = draw.sample(["mind", "picture"], 2), str(len(key) + 1)
        key[n] = f"A={order[0]} B={order[1]} turn={t.get('id')}"
        parts.append(f"## {n}. {t['at'][:16]}\n\n" + "\n".join(f"> {line}  " for line in t["message"][:1500].splitlines()))
        parts += [f"**{letter}**\n\n{shown(ask[arm]['stance'])}".replace("\n", "  \n") for letter, arm in zip("AB", order)]
    return "\n\n".join(parts) + "\n", key


def read_picks(text: str, key: Mapping[str, str]) -> dict[str, str]:
    """"1A 2B 3-" as {"1": "mind", ...}. Every pair of the page has to be there."""
    said = dict(re.fullmatch(r"(\d+)([AB-])", word.upper()).groups() if re.fullmatch(r"(\d+)([AB-])", word.upper()) else (word, "?") for word in text.split())
    if set(said) != set(key) or len(text.split()) != len(key) or "?" in said.values():
        raise SystemExit(f"--picks needs one of A, B or - for each of the {len(key)} pairs, such as 1A 2B 3-")
    sides = {n: dict(part.split("=", 1) for part in key[n].split(" ")) for n in key}
    return {n: sides[n].get(letter, "neither") for n, letter in said.items()}


def her_picks(result: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """What she chose, and on how many turns the judge's side for the whole turn was the same."""
    if not result.get("her_picks"):
        return None
    picks, by_id, both = result["her_picks"]["picks"], {str(t.get("id")): t for t in result["turns"]}, Counter()
    for n, side in picks.items():
        turn = by_id[result["key"][n].split("turn=", 1)[1]]
        vs = [verdict(*a["judged"]["picture"]) for a in turn.get("asks", ()) if "picture" in a.get("judged", {})]
        d = vs.count("mind") - vs.count("rival")
        both[f"she {side}, judge {'mind' if d > 0 else 'picture' if d < 0 else 'neither'}"] += 1
    return {"at": result["her_picks"]["at"], "picks": dict(Counter(picks.values())), "beside_the_judge": dict(both)}


def gate(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """May Juniper be asked to turn the switch on? It never turns anything on, and she can still say no.

    Yes only when: the chat card's run over all routes says ``no_loss_seen``; Deep Thinker's run and the second judge of the chat card's plans are
    finished, not void, and not a ``fail``; and her picks are saved for every pair of the chat card's run and do not prefer Mind's plan on CLEAR_LOSS_TURNS turns
    more than the head start's."""
    def role(r: Mapping[str, Any]) -> str:
        plan = r.get("plan") or {}
        if plan.get("written_by"):
            return "second judge" if (plan["written_by"], plan.get("lane"), plan.get("route")) == ("agent", "agent-deep", None) else "other"
        return {("agent", None): "chat card", ("agent-deep", "deep.thinker.v1"): "deep thinker"}.get((plan.get("lane"), plan.get("route")), "other")

    by_role = {role(r): r for r in results}
    if len(results) != 3 or set(by_role) != {"chat card", "deep thinker", "second judge"}:
        raise SystemExit(f"gate needs three files: the chat card's run, Deep Thinker's run and the second judge. These are: {sorted(map(role, results))}")

    def plans(r: Mapping[str, Any]) -> dict[str, Any]:
        return {t["id"]: [{arm: a[arm]["stance"] for arm in ARMS if arm in a} for a in t.get("asks", ())] for t in r["turns"]}

    said, why = {name: report(r)["decision"]["decision"] for name, r in by_role.items()}, []
    if said["chat card"] != "no_loss_seen":
        why.append(f"the chat card's run says {said['chat card']}")
    why += [f"{name}: {said[name]}" for name in ("deep thinker", "second judge") if said[name] in ("fail", "void", "not_finished")]
    if plans(by_role["chat card"]) != plans(by_role["second judge"]):
        why.append("the second judge read other plans than the chat card's run holds now")
    hers = (by_role["chat card"].get("her_picks") or {}).get("picks")
    if not hers or set(hers) != set(by_role["chat card"].get("key") or ()):
        why.append("Juniper's picks are not saved, or not for every pair")
    elif (behind := sum((v == "mind") - (v == "picture") for v in hers.values())) >= CLEAR_LOSS_TURNS:
        why.append(f"Juniper prefers Mind's plan on {behind} more turns")
    return {"ask_juniper": not why, "why_not": why, "decisions": said}


def receipt(since: datetime, until: datetime, turns: Sequence[Mapping[str, Any]], name: str) -> float:
    """One line for each capture, counts only. Returns the hours that no capture covers between the last line and this one: 0 on a quiet day,
    more when a day was missed."""
    path = RECEIPTS.expanduser()
    lines = path.read_text().splitlines() if path.exists() else []
    gap = max(0.0, (since - utc(json.loads(lines[-1])["until"])).total_seconds() / 3600) if lines else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"since": since.isoformat(), "until": until.isoformat(), "her_turns": len(turns), "hours_missed_before": round(gap, 1),
                              "usable_by_route": dict(Counter(t["route"] for t in turns if "skip" not in t)), "left_out": dict(Counter(t["skip"] for t in turns if "skip" in t)), "file": name}) + "\n")
    return round(gap, 1)


def before_message(prompt: str) -> list[str]:
    """The dialogue before the message, as the stance prompt shows it. None in a new chat."""
    if "\n- recent_conversation:" in prompt and "\n- association:" not in prompt:
        raise ValueError("stance_react.j2 no longer has association after recent_conversation")
    found = re.search(r"^- recent_conversation:.*?\n(.*?)^- association:", prompt, re.S | re.M)
    return [line for line in found.group(1).splitlines()
            if line.strip() and not line.startswith(("  Read user_message against", "  imperative and tone for"))] if found else []


# ------------------------------------------------------------------------------------------- reading

def version_at(conn: Any, at: datetime) -> Optional[str]:
    row = conn.execute(VERSION_SQL, {"at": at}).fetchone()
    return row["version_id"] if row else None


def picture_at(conn: Any, at: datetime, stood: Optional[datetime] = None) -> tuple[Optional[str], Optional[str], Optional[float]]:
    """(the picture's text as a turn at ``at`` would have got it, why there is none, its age in seconds). ``stood``: the picture as it
    stood at that earlier time, shown at ``at`` with its age."""
    stood = stood or at
    version = conn.execute(VERSION_SQL, {"at": stood}).fetchone()
    if version is None:
        return None, "no_version", None
    params = {"id": version["version_id"], "at": stood, "since": version["created_at"]}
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
    until = datetime.now(timezone.utc)
    since = until - timedelta(hours=args.hours)
    with bench.connect(bench._live_tools()[1]()) as conn:
        came = [r for r in conn.execute(INGRESS_SQL, {"since": since.replace(tzinfo=None)}).fetchall()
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
            old, _, old_age = picture_at(conn, at, at - timedelta(hours=OLD_HOURS))
            prime = prime_block_of(boot["prompt"]) if boot else None
            why = ("prompt_not_kept" if messages is None else "no_mind_part" if MIND_HEADER not in messages[0]["content"] else
                   why or ("picture_too_old" if age > 86400 else "no_older_picture" if old is None else None if prime else "no_prime_block"))
            turns.append({"id": r["correlation_id"], "at": at.isoformat(), "message": r["raw"].get("user_message") or "", "messages": messages,
                          "route": sent["route"] if sent else None,
                          "picture_version": version_at(conn, at), "old_version": version_at(conn, at - timedelta(hours=OLD_HOURS)),
                          "picture": picture, "old": old, "prime": prime, "old_age_h": round(old_age / 3600, 1) if old_age is not None else None, "picture_age_h": round(age / 3600, 1) if age is not None else None,
                          **({"skip": why} if why else {})})
    save_private(args.file, {"at": datetime.now(timezone.utc).isoformat(), "turns": turns})
    missed = receipt(since, until, turns, Path(args.file).name)
    print(json.dumps({"her_turns": len(turns), "hours_missed_before": missed, "usable": sum("skip" not in t for t in turns), "left_out": dict(Counter(t["skip"] for t in turns if "skip" in t)),
                      **{k: [t[k] for t in turns if "skip" not in t] for k in ("picture_age_h", "old_age_h")}}))
    return 0


# -------------------------------------------------------------------------------------------- asking

def sent_messages(turn: Mapping[str, Any], arm: str) -> list[dict[str, str]]:
    system, *rest = turn["messages"]
    if arm not in HEAD_STARTS:
        return [system, *rest]
    return [{**system, "content": swap_mind(system["content"], head_start_part(f"{turn[arm]}\n\n{turn['prime']}"))}, *rest]


def old_claim(turn: Mapping[str, Any]) -> str:
    found = re.search(r"^- (.*?) \((?:about |1 event|\d+ events)", turn["old"], re.M)
    if found is None:
        raise ValueError("the older picture has no claim this script can read")
    return found.group(1)


def run(args: argparse.Namespace) -> int:
    from orion.evals.leased_llm import EXIT_RECALLED, EXIT_UNAVAILABLE, LaneCallError, LaneRecalled, LaneUnavailable, operator_lane_sync

    path = Path(args.file).expanduser()
    result = json.loads(path.read_text())
    turns = [t for t in result["turns"] if "skip" not in t and args.route in (None, t["route"])]
    save = lambda: save_private(args.file, result)  # noqa: E731
    plan = {"lane": args.lane, "route": args.route, "repeats": args.repeats}
    if (result.get("plan") or {}).get("written_by"):
        plan["written_by"] = result["plan"]["written_by"]
    if any(t.get("asks") for t in result["turns"]) and result.get("plan") != plan:
        raise SystemExit(f"this file has answers of another run ({result.get('plan')}): use a file without answers")
    result["plan"] = plan
    if not all(t.get("picture_version") and t.get("old_version") for t in turns):
        raise SystemExit("a turn has no version ids: nobody could tell if its older picture is another one")
    for t in turns:  # everything that can be wrong with a saved prompt, before the wait for a seat
        old_claim(t), before_message(t["messages"][0]["content"]), [sent_messages(t, arm) for arm in ARMS]

    def ask(lane: Any, messages: Sequence[Mapping[str, str]], max_tokens: int, temperature: float) -> dict[str, Any]:
        got = lane.chat({"messages": list(messages), "max_tokens": max_tokens, "temperature": temperature, "stream": False,
                         "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}, args.timeout)
        if got.get("model") not in result.setdefault("models", []):
            result["models"].append(got.get("model"))
        return {"text": got["choices"][0]["message"].get("content") or "", "finish": got["choices"][0].get("finish_reason"), "prompt_tokens": (got.get("usage") or {}).get("prompt_tokens")}

    code = 0
    try:
        with operator_lane_sync(args.lane, holder=HOLDER, bus_url=args.bus_url, gateway=args.gateway, queue_wait_sec=args.queue_wait) as lane:
            for n in range(args.repeats):
                for t in turns:
                    asks = t.setdefault("asks", [])
                    if len(asks) <= n:
                        asks.append({})
                    for arm in ARMS:
                        if arm in asks[n]:
                            continue
                        sent = sent_messages(t, arm)
                        got, first = ask(lane, sent, 8000, 0.7), None
                        if stance_of(got["text"]) is None:  # once more, for every arm alike. A failed call is not this: it stops the run.
                            first, got = {"text": got["text"], "finish": got["finish"]}, ask(lane, sent, 8000, 0.7)
                        asks[n][arm] = {"stance": stance_of(got["text"]), **got, **({"first_reply": first} if first else {})}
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
                    fresh = mine.setdefault("fresh", {})
                    for arm in FRESH:
                        base = mine[{"planted_old": "picture", "mind_by_old": "mind"}.get(arm, arm)]["stance"]
                        if arm in fresh or not base:
                            continue
                        if arm == "planted_old":
                            base = with_old_claim(base, old_claim(t))
                        # The dated list the arm had. Mind's arm had none: it is held against both.
                        fresh[arm] = flag_of(ask(lane, [{"role": "user", "content": fresh_prompt(
                            t["message"], t["picture" if arm in ("mind", "picture") else "old"], shown(base))}], 400, 0.0)["text"])
                        save()
                    mine["done"] = True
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
    print("finished" if code == 0 else "NOT finished")
    print(json.dumps(report(result), indent=2))
    return code


def add(result: dict[str, Any], new: Mapping[str, Any]) -> int:
    """New turns into a file. After the first answer only once and only when its run ended undecided, so that nobody adds turns until it passes."""
    if any(t.get("asks") for t in new["turns"]):
        raise SystemExit("--from must be a capture without answers")
    plan = result.get("plan") or {}
    if plan.get("written_by"):
        raise SystemExit("this file is a second judge's: add to the first file, run it, and rejudge again")
    have = {t["id"] for t in result["turns"]}
    fresh = [t for t in new["turns"] if t["id"] not in have]
    if not any("skip" not in t and plan.get("route") in (None, t.get("route")) for t in fresh):
        raise SystemExit("no new turn there that this run would ask")
    if any(t.get("asks") for t in result["turns"]):
        if result.get("added_after_answers") or report(result)["decision"]["decision"] != "undecided":
            raise SystemExit("this file has answers: turns can be added once, and only after a finished run that is undecided")
        result["added_after_answers"] = datetime.now(timezone.utc).isoformat()
    result["turns"] += fresh
    return len(fresh)


def rejudge(result: Mapping[str, Any], lane: str) -> dict[str, Any]:
    """The same plans without their judgements, for another judge."""
    plan = result.get("plan") or {}
    if report(result)["decision"]["decision"] == "not_finished" or lane == plan.get("lane") or plan.get("written_by"):
        raise SystemExit("--from must be a finished run, written and judged on another lane than this one")
    turns = [{**t, **({"asks": [{arm: a[arm] for arm in ARMS} for a in t["asks"]]} if "asks" in t else {})} for t in result["turns"]]
    return {"at": result["at"], "turns": turns, "plan": {**plan, "lane": lane, "written_by": plan["lane"]}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("capture", "run", "rejudge", "add", "picks", "gate", "report"))
    ap.add_argument("--files", nargs=3, help="gate: the chat card's run, Deep Thinker's run and the second judge, in any order")
    ap.add_argument("--file", help="the private file that holds the prompts and, after run, the answers")
    ap.add_argument("--hours", type=float, default=26.0, help="capture: how far back")
    ap.add_argument("--mirror", default=MIRROR)
    ap.add_argument("--repeats", type=int, default=2, help="run: rounds of all four arms for each turn")
    ap.add_argument("--lane", default="agent", choices=("agent", "agent-deep"))
    ap.add_argument("--route", help="run: only turns that were sent on this route")
    ap.add_argument("--from", dest="source", help="rejudge: the finished file. add: the new capture")
    ap.add_argument("--picks", help='picks: her choices, such as "1A 2B 3-"')
    ap.add_argument("--pairs", help="run: the blind page (default: beside --file)")
    ap.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL"))
    ap.add_argument("--gateway", default=os.environ.get("ORION_LLM_GATEWAY_URL"))
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--queue-wait", type=float, default=6 * 3600.0)
    args = ap.parse_args(argv)
    if args.what == "gate":
        if not args.files:
            ap.error("--files is needed")
        print(json.dumps(said := gate([json.loads(Path(f).expanduser().read_text()) for f in args.files]), indent=2))
        return 0 if said["ask_juniper"] else 1
    if not args.file:
        ap.error("--file is needed")
    if args.what == "report":
        print(json.dumps(report(json.loads(Path(args.file).expanduser().read_text())), indent=2))
        return 0
    if args.what in ("add", "rejudge") and not args.source:
        ap.error("--from is needed")
    if args.what == "rejudge":
        if Path(args.file).expanduser().exists():
            raise SystemExit("that file is there already: name another one")
        save_private(args.file, rejudge(json.loads(Path(args.source).expanduser().read_text()), args.lane))
        return 0
    if args.what in ("add", "picks"):
        result = json.loads(Path(args.file).expanduser().read_text())
        if args.what == "add":
            print(f"added {add(result, json.loads(Path(args.source).expanduser().read_text()))} turns")
        else:
            old = (result.get("her_picks") or {}).get("picks") or {}
            left = {n: v for n, v in (result.get("key") or {}).items() if n not in old}  # after ``add`` the new pairs come last, with new numbers
            if not left or report(result)["decision"]["decision"] == "not_finished":
                raise SystemExit("her picks are saved already, or the run is not finished: the pairs can still get other numbers")
            result["her_picks"] = {"at": datetime.now(timezone.utc).isoformat(), "picks": {**old, **read_picks(args.picks or "", left)}}
        save_private(args.file, result)
        return 0
    return capture(args) if args.what == "capture" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
