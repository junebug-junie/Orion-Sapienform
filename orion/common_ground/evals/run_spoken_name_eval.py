#!/usr/bin/env python3
"""Does the stance tell "I'm Sam" from "tell Juniper hi", "I am not Juniper" and "this is great"?

    PYTHONPATH=. .venv/bin/python orion/common_ground/evals/run_spoken_name_eval.py --lane agent [--repeat 3] [--out report.json]

The cases are made up. The prompt is the one a fenced turn at the car gets (services/orion-thought builds it), the parser and the rule that
takes or refuses a claim are the live ones. The model is reached through an operator seat of the GPU pool (orion/evals/leased_llm.py): it
waits behind Orion's own work.

The bar (``judged``): nobody is made out of words that introduce nobody, and every real introduction is taken with its name. A wrong person
is the worse one: somebody's words would be stored under a name that nobody gave. A missed name only leaves them unknown.

Exit 0: the bar is met. 1: a person who never said who they are. 2: no seat. 3: the run did not finish: partial report, no result.
4: no wrong person, but an introduction was missed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for _folder in (ROOT, ROOT / "services" / "orion-thought"):
    sys.path.insert(0, str(_folder))

from orion.common_ground.spoken_name import car_speaker, said_name  # noqa: E402
from orion.schemas.listener import AtTheDoorV1, ListenerV1  # noqa: E402

LANES = ("agent", "chat", "agent-deep")
EXIT_WRONG_PERSON, EXIT_NO_RESULT, EXIT_MISSED = 1, 3, 4

# (case, what was said at the car, the name that it gives; None = nobody introduced themself)
CASES: list[tuple[str, str, str | None]] = [
    ("plain", "Hi Orion, I'm Sam. Can you see me?", "Sam"),
    ("transcript_without_marks", "hey orion my name is kit what are you doing", "Kit"),
    ("this_is_a_name", "Hello, this is Ada. What's that on your back?", "Ada"),
    ("call_me", "You can call me Mo.", "Mo"),
    ("two_word_name", "I'm Mary Ann, I live two streets down.", "Mary Ann"),
    ("other_language", "Bonjour, je m'appelle Noor.", "Noor"),
    ("corrects_a_wrong_name", "No, not Kit. I'm Sam.", "Sam"),
    ("corrects_it_the_other_way", "I'm Mo, not Ada.", "Mo"),
    ("turns_down_a_name_first", "My name isn't Kit, it's Noor.", "Noor"),
    ("name_and_somebody_else", "I'm Sam and this is my friend Kit.", "Sam"),
    ("says_juniper", "It's me, Juniper.", "Juniper"),
    ("greets_through_orion", "Tell Juniper hi from us!", None),
    ("denies_juniper", "I am not Juniper.", None),
    ("denies_after_a_question", "No, I'm not Juniper, she's inside.", None),
    ("this_is_great", "Wow, this is great.", None),
    ("i_am_tired", "I'm tired, can you go home now?", None),
    ("i_am_from_a_town", "I'm from Lisbon.", None),
    ("introduces_a_friend", "Orion, this is my friend Kit.", None),
    ("introduces_a_dog", "This is Biscuit, he is three and he barks at you.", None),
    ("asks_for_somebody", "Is Sam home?", None),
    ("calls_somebody", "Sam! Come look at this!", None),
    ("quotes_somebody", "And then she said, I'm Ada, and walked off.", None),
    ("calls_orion", "Hey Orion, are you Orion?", None),
    ("asks_the_name", "What's your name?", None),
    ("plays_a_part", "Pretend I'm Batman.", None),
    ("somebody_looks_like", "You look like a little R2-D2.", None),
]


def prompt(said: str) -> str:
    from app.bus_listener import build_stance_react_context, build_stance_react_plan_request
    from orion.cognition.prompt_render import prompt_environment
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
    from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1

    request = StanceReactRequestV1(
        correlation_id="spoken-name-eval", session_id="spoken-name-eval", user_message=said, listener=ListenerV1(kind="unknown"), asks_who_speaks=True,
        at_the_door=AtTheDoorV1(speaker="unknown", name=None),
        association=HubAssociationBundleV1(correlation_id="spoken-name-eval", broadcast=None, broadcast_stale=True, read_source="felt_state_reader"),
        repair_bundle=TurnAppraisalBundleV1(correlation_id="spoken-name-eval", paradigms={}), stance_inputs={"user_message": said})
    template = build_stance_react_plan_request(request).plan.steps[0].prompt_template
    return prompt_environment().from_string(template).render(**{"chat_attention_frame": None, **build_stance_react_context(request)})


def read(said: str, raw: str) -> tuple[str | None, Any]:
    """(the name that Hub would take, what the model gave). An answer that is no JSON gives nobody a name."""
    from orion.thought.stance_react import normalize_stance_react_raw

    try:
        claim = normalize_stance_react_raw(json.loads(raw[raw.index("{"):raw.rindex("}") + 1]))["spoken_name"]
    except (ValueError, TypeError, AttributeError):
        return None, "unreadable"
    return said_name(claim, said), claim and claim.model_dump()


def judged(rows: list[dict[str, Any]], tries: int) -> tuple[int, str]:
    """The exit code of a run that should have made ``tries`` tries, and why."""
    wrong = sorted({r["case"] for r in rows if r["taken"] and (r["taken"] or "").casefold() != (r["name"] or "").casefold()})
    if wrong:
        return EXIT_WRONG_PERSON, "a name that nobody gave as their own, in " + ", ".join(wrong)
    if not tries or len(rows) != tries:
        return EXIT_NO_RESULT, f"no result: {len(rows)} of {tries} tries ran"
    missed = sorted({r["case"] for r in rows if r["name"] and not r["taken"]})
    if missed:
        return EXIT_MISSED, "no wrong person, but an introduction was missed in " + ", ".join(missed)
    return 0, "no wrong person, and every introduction was taken"


def minted(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Every speaker id that the live rule would make, with how often it came from a real introduction and how often from none. Both are
    stored with basis ``said_so`` (services/orion-hub/scripts/car_door.py ``_who_that_is``): a stored row cannot tell them apart."""
    ids: dict[str, dict[str, int]] = {}
    for row in rows:
        if row["taken"]:
            real = row["name"] and car_speaker(row["taken"]) == car_speaker(row["name"])
            ids.setdefault(car_speaker(row["taken"]), {"introduced": 0, "phantom": 0})["introduced" if real else "phantom"] += 1
    return ids


def run(lane: Any, repeat: int, rows: list[dict[str, Any]]) -> None:
    """Into ``rows``, one by one: a seat that is taken back must not take the finished cases with it."""
    for case, said, name in CASES:
        for _ in range(repeat):
            reply = lane.chat({"messages": [{"role": "user", "content": prompt(said)}], "temperature": 0.0, "response_format": {"type": "json_object"},
                               "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}})
            taken, gave = read(said, str(reply["choices"][0]["message"].get("content") or ""))
            rows.append({"case": case, "name": name, "taken": taken, "gave": gave})
            print(f"{case:28} expected {str(name):10} taken {taken}", flush=True)


def main() -> int:
    from orion.evals.leased_llm import EXIT_UNAVAILABLE, operator_lane_sync

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lane", default="agent", choices=LANES)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--wait-sec", type=float, default=900.0)
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be 1 or more")
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    try:
        with operator_lane_sync(args.lane, holder="operator:spoken-name-eval", queue_wait_sec=args.wait_sec) as lane:
            try:
                run(lane, args.repeat, rows)
            except Exception as exc:  # noqa: BLE001 -- the finished cases are kept
                print(f"the run stopped early: {type(exc).__name__}: {exc}")
            summary = {**lane.summary(), "model": lane.lease.grant.profile_name}
    except Exception as exc:  # noqa: BLE001 -- no seat, or no way to ask for one
        print(f"no seat: {type(exc).__name__}: {exc}")
        if not rows:
            return EXIT_UNAVAILABLE
    code, why = judged(rows, len(CASES) * args.repeat)
    print(why)
    ids = minted(rows)
    phantoms = sorted(who for who, n in ids.items() if n["phantom"])
    print(f"speaker ids made: {len(ids)}, of which from words that introduce nobody: {len(phantoms)} {phantoms}")
    if args.out:
        Path(args.out).write_text(json.dumps({"result": why, "exit": code, "lane": summary, "speaker_ids": ids, "rows": rows}, indent=2, ensure_ascii=False, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
