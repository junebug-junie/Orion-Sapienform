#!/usr/bin/env python3
"""The paper trial of the expeditions (step 0): do two rivals beat one checker at guessing how Orion's own bets came out?

Protocol, fixed before any scored call: docs/superpowers/specs/2026-12-29-explorer-expeditions-paper-trial-protocol.md
Design: docs/superpowers/specs/2026-12-25-explorer-expeditions-design.md, "Step 0".

    freeze     fix the list of bets, their clusters and the numbers that need no model
    library    build each bet's records, dated before the bet, and store them (read only, no model)
    run        make the model calls: --dry <ids that will never be scored>, or --scored
    score      losses and tests, from what is stored
    power      what the sample could show, from the freeze alone

Raw questions, records, prompts and answers stay in ~/.orion/expeditions-trial/ and are never printed. What is printed or committed holds ids, counts and scores.
The run reads only the library, and the library never holds how a bet came out, its stated chance or its why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expeditions_records as lib  # noqa: E402

from orion.core.llm_json import parse_json_object  # noqa: E402
from orion.curiosity.finding_bet import Expected, parse_expected  # noqa: E402
from orion.exploration import expedition as rules  # noqa: E402
from orion.exploration.investigation import (OPEN_AT_ONCE, OPTIONS_SHOWN, ROUNDS_MAX, Unusable, WORDS_SHOWN, _line, _numbers,  # noqa: E402
                                             _parsed, _said)

ROOT = Path(__file__).resolve().parents[3]
HOME = Path(os.environ.get("EXPEDITIONS_TRIAL_HOME", Path.home() / ".orion/expeditions-trial"))
FREEZE = Path(__file__).resolve().parent / "expeditions_trial_freeze.json"
SEED = "expeditions-paper-trial-1"
SCORE_MIN, SCORE_MAX = 0.02, 0.98       # the clamp Orion's own stated chances have
PLACES_SHOWN, TESTS_EACH, READINGS_MAX = 12, 4, 6
CHECKER_CALLS = ROUNDS_MAX + 1
TEMPERATURE, MAX_TOKENS, READER_TOKENS, CALL_SEC = 0.3, 1200, 300, 120.0
FLIPS = 100_000
UTC = timezone.utc


# --- the calls ------------------------------------------------------------------------------------------------------------------------------------------


class Stop(RuntimeError):
    """End the run now. Everything so far is stored, and the same command goes on from here."""


class Calls:
    """Every model call, stored before it is used. A call that is stored is never made again, and its times prove the order."""

    def __init__(self, where: Path, send: Callable[..., tuple[str, str]], now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.where, self.send, self.now, self.made = where, send, now, 0

    def ask(self, step: str, lane: str, prompt: str, max_tokens: int = MAX_TOKENS) -> str:
        path = self.where / f"{step}.json"
        if path.exists():
            got = json.loads(path.read_text())
            if got["prompt"] != prompt or got["lane"] != lane:
                raise Stop(f"{path.name} was stored for another prompt: the code or the records changed in the middle of a run")
            return got["answer"]
        sent = self.now()
        answer, model = self.send(lane, prompt, max_tokens, seed=int(hashlib.sha256(f"{SEED}:{self.where.name}:{step}".encode()).hexdigest()[:7], 16))
        save(path, {"step": step, "lane": lane, "model": model, "sent_at": sent.isoformat(), "stored_at": self.now().isoformat(), "prompt": prompt,
                    "answer": answer})
        self.made += 1
        return answer

    def note(self, name: str, what: dict[str, Any]) -> dict[str, Any]:
        """A step code did, stored once with its time."""
        path = self.where / f"{name}.json"
        if not path.exists():
            save(path, {**what, "stored_at": self.now().isoformat()})
        return json.loads(path.read_text())

    def tried(self, step: str, lane: str, build: Callable[[Optional[str]], str], read: Callable[[str], Any], max_tokens: int = MAX_TOKENS) -> Any:
        """One step with one more try, as investigations do it. None when both answers were unusable."""
        problem = None
        for n in (1, 2):
            try:
                return read(self.ask(f"{step}-{n}", lane, build(problem), max_tokens))
            except Unusable as exc:
                problem = str(exc)
        return None


def save(path: Path, what: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(what, indent=1, ensure_ascii=False, default=str))
    tmp.replace(path)


class Pool:
    """One background call at a time through the gateway, on an operator route. Never chat's card, never route prime."""

    LANES = ("fast", "agent", "agent-gpu2", "agent-deep")

    def __init__(self, pool: str, *, wait_sec: float = 30.0, give_up_sec: float = 3 * 3600.0) -> None:
        from orion.gpu_pool.config import load_pool_config

        self.pool, self.wait_sec, self.give_up_sec, self.cfg = pool, wait_sec, give_up_sec, load_pool_config(ROOT / "config/gpu_pool.yaml")
        self.waited = 0.0

    def busy(self, lane: str) -> Optional[str]:
        """Why not now. Operator work is last in line, so it does not even ask while anybody's work waits for the card or fills it. An unread pool is a no."""
        from orion.exploration.lane_rule import sharing

        classes = set(sharing(self.cfg, [lane]))
        try:
            state = httpx.get(f"{self.pool}/v1/pool", timeout=10).raise_for_status().json()
        except (httpx.HTTPError, ValueError) as exc:
            return f"the pool could not be read ({type(exc).__name__})"
        if any(x["status"] == "queued" and x["work_class"] in classes and not x["work_class"].startswith("operator") for x in state["leases"]):
            return "other work waits for this card"
        role = next(r for r in state["roles"] if r["role"] == lane)
        if role["status"] != "confirmed":
            return f"the card is {role['status']}"
        if sum(x["status"] in ("granted", "recalling") and x["role"] == lane for x in state["leases"]) >= role["slots"]:
            return "the card is full"
        if any(c["lendable"] and not c["lent"] for c in state["cards"] if c["card"] in role["cards"]):
            return "Juniper has not lent this card"
        return None

    def __call__(self, lane: str, prompt: str, max_tokens: int, *, seed: int) -> tuple[str, str]:
        from orion.evals.leased_llm import gateway_call

        if lane not in self.LANES:
            raise Stop(f"{lane} is not a lane this trial may use")
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": TEMPERATURE, "max_tokens": max_tokens, "seed": seed, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        since, broken = time.monotonic(), 0
        while True:
            if (HOME / "STOP").exists():
                raise Stop("the stop file is there")
            why = self.busy(lane)
            if why is None:
                try:
                    got = gateway_call(lane, body, holder="operator:expeditions-paper-trial", timeout_sec=CALL_SEC + 90)
                    if got.status_code == 200:
                        self.waited += time.monotonic() - since
                        reply = got.json()
                        return str(reply["choices"][0]["message"].get("content") or ""), str(reply.get("model") or "")
                    why = f"http {got.status_code}"
                    broken += got.status_code not in (429, 503)
                except httpx.HTTPError as exc:
                    why, broken = type(exc).__name__, broken + 1
            if broken >= 3 or time.monotonic() - since > self.give_up_sec:
                raise Stop(f"{lane}: no reply ({why})")
            time.sleep(self.wait_sec)


# --- what both ways are told ----------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    run_id: str
    sql: str
    rule: str
    placed: str
    deadline: str
    records: list[dict[str, Any]]

    @classmethod
    def load(cls, run_id: str) -> "Question":
        got = json.loads((HOME / "library" / f"{run_id}.json").read_text())
        if set(got) != {"run_id", "sql", "rule", "placed", "deadline", "records"}:
            raise Stop(f"the library of {run_id} holds something it should not")
        return cls(**got)

    def words(self) -> str:
        return (f"Now is {self.placed}. At {self.deadline} this query will be run once on Orion's database:\n\n{self.sql}\n\n"
                "Until then Orion's parts go on storing rows as they do now, and the query will see those rows too. In it, now() is the time it is run.\n\n"
                f"THE QUESTION: will the number it gives be {self.rule}?")


ABOUT = """Orion is a digital mind. Its database holds what its parts did, saw and stored. You are a worker, not Orion: never write as Orion.
You can not run the query. Nothing you are told about is later than now."""
ONE_OBJECT = "Answer with ONE JSON object and nothing else."


def chance(got: Any, key: str = "chance_yes") -> float:
    p = got.get(key) if isinstance(got, dict) else None
    if isinstance(p, str):
        try:
            p = float(p.strip().rstrip("%")) / (100 if p.strip().endswith("%") else 1)
        except ValueError:
            p = None
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise Unusable(f"{key} is not a number from 0 to 1")
    return float(p)


def agrees(answer: str, p: float) -> None:
    """"no" with a high chance of yes means the number was read as the chance of the answer. It is asked again and not guessed at."""
    if (answer == "yes" and p < 0.5) or (answer == "no" and p > 0.5):
        raise Unusable(f'the answer is "{answer}" and chance_yes is {p:g}. chance_yes is how likely YES is, whatever you answer')


def guessed(got: dict[str, Any], test_id: str) -> float:
    """The chance of "yes" on one test. Asked for as an answer and how sure, because a bare chance was read as the chance of the bet itself (dry run)."""
    if got.get("test_answer") not in ("yes", "no"):
        raise Unusable(f"test_answer of {test_id} is not yes or no")
    sure = chance(got, "sure")
    if sure < 0.5:
        raise Unusable(f"sure of {test_id} is under 0.5. Then the other answer is the likelier one")
    return sure if got["test_answer"] == "yes" else 1 - sure


def again(prompt: str, problem: Optional[str]) -> str:
    return prompt + (f"\n\nYour last answer could not be used: {_line(problem, 200)}. Answer again." if problem else "")


# --- way 2: one checker, as investigations work ---------------------------------------------------------------------------------------------------------

CHECKER_RULES = """You check one claim: "yes, the number will be as the question says". You are a checker.

Rules:
- Work from the records below only.
- Your job is to try to break the claim, not to defend it. "no" and "unclear" are good answers.
- Name a record as R1, R2 and so on, and only one that is listed as opened."""
CHECKER_LOOK = """{"claim": "one sentence: what will happen, as you see it now",
 "would_be_false_if": "one sentence: what a record would have to say for that to be wrong",
 "open": ["O1"]}
"open": up to %d records to open next, the ones most likely to show the claim is wrong. [] when none of them could."""
CHECKER_END = """{"verdict": "yes" | "no" | "unclear",
 "claim": "at most 3 sentences: what the records show",
 "for": ["R1"], "against": ["R2"],
 "chance_yes": <a number>}
"for" and "against": opened records only. "chance_yes": how likely it is that the answer to the question is YES, from 0 to 1, whatever your verdict is."""


def checker(q: Question, name: str, lane: str, calls: Calls, budget: int) -> dict[str, Any]:
    """The loop of services/orion-durable-runs/app/commission_graph.py: say the claim and what would break it, open that, and again; then answer."""
    opened: list[int] = []
    claim = false_if = None

    def page(last: bool) -> str:
        left = [i for i in range(len(q.records)) if i not in opened][:OPTIONS_SHOWN]
        lines = [ABOUT, "", CHECKER_RULES, "- " + ONE_OBJECT, "", q.words(), "", "RECORDS OPENED:"]
        lines += [f"R{n}: {q.records[i]['words']}" for n, i in enumerate(opened, 1)] or ["(none)"]
        if claim:
            lines += ["", f"THE CLAIM SO FAR: {claim}", f"IT WOULD BE FALSE IF: {false_if}"]
        if last:
            return "\n".join([*lines, "", "No more records can be opened. Give your answer in this shape:", CHECKER_END])
        shown = [f"O{n}: {_line(q.records[i]['words'], WORDS_SHOWN)}" for n, i in enumerate(left, 1)] or ["(none)"]
        return "\n".join([*lines, "", "COULD BE OPENED NEXT:", *shown, "", "Say what the claim is and what to open to break it, in this shape:",
                          CHECKER_LOOK % OPEN_AT_ONCE])

    def look(text: str) -> tuple[str, str, list[int]]:
        got, left = _parsed(text), [i for i in range(len(q.records)) if i not in opened][:OPTIONS_SHOWN]
        wanted = _numbers(got.get("open"), "O", "open")
        if bad := [n for n in wanted if not 1 <= n <= len(left)]:
            raise Unusable(f"open names O{bad[0]}, which was not offered")
        return _line(_said(got, "claim"), 600), _line(_said(got, "would_be_false_if"), 300), [left[n - 1] for n in wanted][:OPEN_AT_ONCE]

    def end(text: str) -> float:
        got = _parsed(text)
        for k in ("for", "against"):
            if bad := [n for n in _numbers(got.get(k), "R", k) if not 1 <= n <= len(opened)]:
                raise Unusable(f"{k} cites R{bad[0]}, which was not opened")
        if got.get("verdict") not in ("yes", "no", "unclear"):
            raise Unusable("verdict is not yes, no or unclear")
        agrees(got["verdict"], chance(got))
        return chance(got)

    used = 0
    for n in range(1, budget):
        used += 1
        got = calls.tried(f"{name}-look{n}", lane, lambda problem: again(page(False), problem), look)
        if got is None:
            break
        claim, false_if, wanted = got
        opened += wanted
        if not wanted or len(opened) == len(q.records):
            break
    p = calls.tried(f"{name}-end", lane, lambda problem: again(page(True), problem), end)
    return {"lane": lane, "p": p, "used": used + 1, "opened": len(opened)}


def shares(n: int) -> list[int]:
    """n calls as checkers of 4 calls, or of 3 where 4 does not fit. Every n from 6 up works."""
    fours = next(f for f in range(n // 4, -1, -1) if (n - 4 * f) % 3 == 0)
    return [4] * fours + [3] * ((n - 4 * fours) // 3)


def way_two(q: Question, lanes: tuple[str, str], calls: Calls, budget: int) -> dict[str, Any]:
    """Whole checkers, one after the other and blind to each other, until the calls of way 3 are used. The lanes take turns."""
    turn, got, left = coin(q.run_id, "checker"), [], budget
    while left >= 3 or not got:
        size = shares(left)[0] if left >= 6 else min(left, CHECKER_CALLS)
        got.append(checker(q, f"two-{len(got) + 1}", lanes[(turn + len(got)) % 2], calls, size))
        left -= got[-1]["used"]
    odds = [logit(0.5 if c["p"] is None else c["p"]) for c in got]
    return {"p": held(1 / (1 + math.exp(-sum(odds) / len(odds)))), "first": held(0.5 if got[0]["p"] is None else got[0]["p"]),
            "calls": sum(c["used"] for c in got), "checkers": len(got), "unusable": sum(c["p"] is None for c in got), "opened": sum(c["opened"] for c in got)}


# --- way 3: Red and Blue --------------------------------------------------------------------------------------------------------------------------------

FIRST = """You are one of two workers who will hold opposite answers and be tested against each other.
Say which answer you think is right, and why. No record is open yet: work from the question and from what you know of such systems.
{"answer": "yes" | "no", "because": "at most 3 sentences: what makes it so", "chance_yes": <a number>}
"chance_yes": how likely it is that the answer to the question is YES, from 0 to 1, whatever you answer. Say what you really think."""
SECOND = """You are one of two workers who hold opposite answers and will be tested against each other.
The other worker says "%s", because: %s
Your answer is "%s". Write the strongest reason for it that rules out the other one. Say how the world would have to be, and do not only doubt the other.
{"because": "at most 3 sentences: what makes it so", "chance_yes": <a number>}
"chance_yes": how likely it is that the answer to the question is YES, from 0 to 1, whatever your side is. Here say what you really think, also if it speaks
against your side."""
PROPOSE = """You hold the answer "%s", because: %s
The other worker holds "%s", because: %s

These places can be opened. You see what they are, and not what they say. None of them holds anything from after now:
%s

Propose up to %d tests that would come out one way if you are right and the other way if the other worker is right. A test is a yes-or-no question about ONE place.
{"tests": [{"place": "P1", "rule": "> 0"}, {"place": "P2", "ask": "a yes-or-no question that the place's own words can answer"}]}
A place marked NUMBER needs "rule": one of "> x", "< x", "== x", "between a b". Code checks it. Every other place needs "ask"."""
GUESS = """You hold the answer "%s", because: %s

Here are tests. Each is a yes-or-no question about one place. Nothing has been opened yet. SUPPOSE YOUR ANSWER IS RIGHT: what would each test come out as, and how sure
are you of that? The other worker does the same for theirs, and neither of you sees what the other says. A test that would come out the same whoever is right
tells nothing.
%s
%s
"shows": in a few words, what the place would show if you are right. "test_answer": the answer to the test's own question, "yes" or "no", if the place shows that.
"sure": from 0.5 (no idea) to 1 (certain)."""
READER = """You read one record and answer one question about it. Use the record only, and nothing you know from elsewhere.

THE RECORD:
%s

THE QUESTION: %s

{"answer": "yes" | "no" | "unclear", "quote": "one short piece of the record your answer rests on, copied exactly"}
"unclear" when the record does not say."""


def way_three(q: Question, lanes: tuple[str, str], calls: Calls, *, swap: bool = False) -> dict[str, Any]:
    """``swap``: the same trip with the names Red and Blue changed over. Only for the test that no reading depends on them."""
    turn = coin(q.run_id, "red")
    first, second, reader = lanes[turn], lanes[1 - turn], lanes[coin(q.run_id, "reader")]
    top = [ABOUT, "", q.words(), ""]

    def side(text: str, answer: Optional[str] = None) -> dict[str, Any]:
        got = _parsed(text)
        if answer is None:
            if got.get("answer") not in ("yes", "no"):
                raise Unusable("answer is not yes or no")
            agrees(got["answer"], chance(got))
        return {"answer": answer or got["answer"], "because": _line(_said(got, "because"), 600), "chance": chance(got)}

    unusable = 0
    one = calls.tried("three-first", first, lambda problem: again("\n".join([*top, FIRST, ONE_OBJECT]), problem), side)
    unusable += one is None
    one = one or {"answer": "yes", "because": "(no reason given)", "chance": 0.5}
    other = "no" if one["answer"] == "yes" else "yes"
    two = calls.tried("three-second", second, lambda problem: again("\n".join([*top, SECOND % (one["answer"], one["because"], other), ONE_OBJECT]), problem),
                      lambda text: side(text, other))
    unusable += two is None
    two = two or {"answer": other, "because": "(no reason given)", "chance": 0.5}
    start = (one["chance"] + two["chance"]) / 2         # of "yes", before anything is opened
    used = 2

    places = {f"P{n}": r for n, r in enumerate(q.records[:PLACES_SHOWN], 1)}
    tests: list[dict[str, str]] = []
    if places:
        shown = "\n".join(f"{p} ({'NUMBER' if r['kind'] == 'measure' else 'TEXT'}): {r['label']}" for p, r in places.items())

        def proposals(text: str) -> list[dict[str, str]]:
            out = []
            raw = _parsed(text).get("tests")
            for t in raw if isinstance(raw, list) else []:
                place = str(t.get("place") or "").strip().upper() if isinstance(t, dict) else ""
                if place not in places:
                    continue
                if places[place]["kind"] == "measure":
                    try:
                        out.append({"place": place, "rule": parse_expected(t.get("rule")).text()})
                    except ValueError:
                        continue
                elif isinstance(t.get("ask"), str) and len(t["ask"].split()) >= 3:
                    out.append({"place": place, "ask": _line(t["ask"], 300)})
            if not out:
                raise Unusable("no test names a listed place with a rule or a question that can be used")
            return out[:TESTS_EACH]

        for name, lane, mine, theirs in (("three-tests-first", first, one, two), ("three-tests-second", second, two, one)):
            ask = "\n".join([*top, PROPOSE % (mine["answer"], mine["because"], theirs["answer"], theirs["because"], shown, TESTS_EACH), ONE_OBJECT])
            got = calls.tried(name, lane, lambda problem, ask=ask: again(ask, problem), proposals)
            unusable += got is None
            tests += [t for t in got or [] if t not in tests]
            used += 1
        random.Random(f"{SEED}:{q.run_id}:tests").shuffle(tests)        # nobody can tell whose a test is

    trip = rules.Trip(start if (one["answer"] == "yes") != swap else 1 - start,
                      [rules.Test(f"T{n}", t["place"], cost=1.0 if "rule" in t else 2.0) for n, t in enumerate(tests, 1)])

    def says(t: dict[str, str]) -> str:
        return f"Is the number in {t['place']} {t['rule']}?" if "rule" in t else t["ask"]

    if tests:
        listed = "\n".join(f"T{n}: {says(t)} [{t['place']}: {places[t['place']]['label']}]" for n, t in enumerate(tests, 1))

        shape = "{" + ", ".join('"%s": {"shows": "...", "test_answer": "yes" | "no", "sure": <a number>}' % t.test_id for t in trip.tests) + "}"

        def guesses(text: str) -> dict[str, float]:
            got = _parsed(text)
            if gone := [t.test_id for t in trip.tests if not isinstance(got.get(t.test_id), dict)]:
                raise Unusable(f"there is no guess on {gone[0]}")
            return {t.test_id: guessed(got[t.test_id], t.test_id) for t in trip.tests}

        both = []
        for name, lane, mine in (("three-guess-first", first, one), ("three-guess-second", second, two)):
            ask = "\n".join([*top, GUESS % (mine["answer"], mine["because"], listed, shape), ONE_OBJECT])
            both.append(calls.tried(name, lane, lambda problem, ask=ask: again(ask, problem), guesses))
            unusable += both[-1] is None
            used += 1
        if all(both):
            red, blue = both[::-1] if swap else both
            stored = calls.note("three-guesses-stored", {"first": both[0], "second": both[1]})
            for t in trip.tests:
                trip.guess(t.test_id, red[t.test_id], blue[t.test_id], datetime.fromisoformat(stored["stored_at"]))

    read = asked = 0
    while not trip.held and (t := trip.next()) is not None:
        what = tests[int(t.test_id[1:]) - 1]
        record = places[t.place]
        if "ask" in what and asked >= READINGS_MAX:
            break
        trip.open(t.test_id, datetime.fromisoformat(calls.note(f"three-open-{t.test_id}", {"place": t.place, "worth": rules.worth(trip.weight, t.red, t.blue)})["stored_at"]))
        read += 1
        if "rule" in what:
            e: Expected = parse_expected(what["rule"])
            trip.read(t.test_id, "unclear" if record["value"] is None else "yes" if e.holds(record["value"]) else "no")
            continue
        asked += 1
        used += 1

        def answer(text: str) -> str:
            got = _parsed(text)
            if got.get("answer") not in ("yes", "no", "unclear"):
                raise Unusable("answer is not yes, no or unclear")
            if got["answer"] != "unclear" and not rules.quoted(got.get("quote"), record["words"]):
                raise Unusable("the quote is not in the record")
            return got["answer"]

        said = calls.tried(f"three-read-{t.test_id}", reader, lambda problem: again("\n".join([READER % (record["words"], what["ask"]), ONE_OBJECT]), problem), answer,
                           READER_TOKENS)
        unusable += said is None
        trip.read(t.test_id, said or "unclear")

    yes_is_red = (one["answer"] == "yes") != swap
    final = trip.weight if yes_is_red else 1 - trip.weight
    even = rules.Trip(0.5, []).weight       # the same readings from an even start: a second look, with no more calls
    for t in trip.tests:
        if t.outcome:
            even = rules.update(even, t.red, t.blue, t.outcome)
    return {"p": held(final), "start": held(start), "even": held(even if yes_is_red else 1 - even), "calls": used, "ending": trip.ending(), "tests": len(tests),
            "opened": read, "graded": len(trip.graded), "unusable": unusable, "first_says": one["answer"], "first_lane": first,
            "outcomes": {t.test_id: t.outcome for t in trip.tests if t.outcome}}


# --- numbers --------------------------------------------------------------------------------------------------------------------------------------------


def coin(run_id: str, what: str) -> int:
    return hashlib.sha256(f"{SEED}:{run_id}:{what}".encode()).digest()[0] % 2


def held(p: float) -> float:
    return min(SCORE_MAX, max(SCORE_MIN, p))


def logit(p: float) -> float:
    p = held(p)
    return math.log(p / (1 - p))


def loss(p: float, hit: bool) -> float:
    return -math.log(p if hit else 1 - p)


def earlier_windows(records: list[dict[str, Any]], rule: str) -> float:
    """No model: how often the number kept the rule in the earlier windows, with one yes and one no added."""
    e = parse_expected(rule)
    said = [e.holds(r["value"]) for r in records if r["kind"] == "measure" and r["value"] is not None]
    return held((sum(said) + 1) / (len(said) + 2))


def base_rate(hits: list[bool]) -> list[float]:
    """For each bet, the share of the OTHER bets that came true."""
    return [held((sum(hits) - h) / (len(hits) - 1)) for h in hits]


def flip_test(diffs: list[float], clusters: list[int], *, flips: int = FLIPS, seed: str = SEED) -> float:
    """Two-sided paired permutation test. The sign of a whole cluster is turned at once, because bets in one cluster can come out alike."""
    sums: dict[int, float] = {}
    for d, c in zip(diffs, clusters, strict=True):
        sums[c] = sums.get(c, 0.0) + d
    got, rng = list(sums.values()), random.Random(seed)
    seen, n = abs(sum(got)), len(got)
    hits = 0
    for _ in range(flips):
        bits = rng.getrandbits(n)
        hits += abs(sum(x if bits >> i & 1 else -x for i, x in enumerate(got))) >= seen - 1e-12
    return (hits + 1) / (flips + 1)


def clusters_of(bets: list[dict[str, Any]]) -> list[int]:
    """Bets that can come out alike for one reason: the same query (times and numbers aside), a shared belief link, or a shared table with overlapping windows."""
    parent = list(range(len(bets)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    def bones(sql: str) -> str:
        import re
        return re.sub(r"\d+", "0", " ".join(sql.lower().replace("public.", "").split()))

    for i, a in enumerate(bets):
        for j, b in enumerate(bets[:i]):
            table = set(lib.tables_in(a["observable"])) & set(lib.tables_in(b["observable"]))
            if (bones(a["observable"]) == bones(b["observable"]) or set(a["prior_ids"] or ()) & set(b["prior_ids"] or ())
                    or (table and a["placed_at"] <= b["deadline"] and b["placed_at"] <= a["deadline"])):
                parent[root(i)] = root(j)
    names = {r: n for n, r in enumerate(dict.fromkeys(root(i) for i in range(len(bets))), 1)}
    return [names[root(i)] for i in range(len(bets))]


# --- the commands ---------------------------------------------------------------------------------------------------------------------------------------

BETS_SQL = """SELECT b.run_id, b.placed_at, b.deadline, b.observable, b.expected_op, b.expected_a, b.expected_b, b.why, b.prior_ids, b.stated_p, g.status,
g.settled_at FROM curiosity_finding_bet b LEFT JOIN prediction_turn_self_bet g ON g.bet_id = 'curiosity.finding:' || b.run_id
WHERE b.status = 'placed' ORDER BY b.placed_at, b.run_id"""
DESIGN_COUNT = "2026-12-25T23:59:00+00:00"      # what was graded when the design was written


def all_bets() -> list[dict[str, Any]]:
    bets = lib.read_sql(BETS_SQL)
    for b in bets:
        b["placed_at"], b["deadline"] = lib._parse(b["placed_at"]), lib._parse(b["deadline"])
    return bets


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits = [r["hit"] for r in rows]
    n, true = len(hits), sum(hits)
    constant = true / n
    return {"bets": n, "true": true, "not": n - true, "clusters": len({r["cluster"] for r in rows}),
            "clusters_with_a_miss": len({r["cluster"] for r in rows if not r["hit"]}), "stated": round(sum(loss(r["stated_p"], r["hit"]) for r in rows) / n, 4),
            "constant_sees_itself": round(sum(loss(constant, h) for h in hits) / n, 4),
            "constant_leave_one_out": round(sum(loss(p, h) for p, h in zip(base_rate(hits), hits)) / n, 4)}


def freeze() -> dict[str, Any]:
    if FREEZE.exists():
        raise SystemExit("the list is frozen already")
    at, bets = datetime.now(UTC), all_bets()
    clear = [b for b in bets if b["status"] in ("happened", "not_happened")]
    rows = [{"run_id": b["run_id"], "hit": b["status"] == "happened", "stated_p": b["stated_p"], "cluster": c,
             "design_77": lib._parse(b["settled_at"]) <= lib._parse(DESIGN_COUNT)} for b, c in zip(clear, clusters_of(clear), strict=True)]
    got = {"frozen_at": at.isoformat(), "all": summary(rows), "design_77": summary([r for r in rows if r["design_77"]]),
           "void": sorted(b["run_id"] for b in bets if b["status"] == "void"), "not_graded": sorted(b["run_id"] for b in bets if b["status"] is None),
           "bets": rows, "library": {}}
    FREEZE.write_text(json.dumps(got, indent=1) + "\n")
    return {k: got[k] for k in ("frozen_at", "all", "design_77")}


def build_library(only: list[str]) -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text())
    scored = {r["run_id"] for r in frozen["bets"]}
    counts, reasons, bad, sizes = Counter(), Counter(), {}, {}
    if changed := lib.check_never_changed():
        raise SystemExit(f"these tables were changed: {changed}")
    for b in all_bets():
        if b["run_id"] not in (set(only) or scored):
            continue
        path = HOME / "library" / f"{b['run_id']}.json"
        if not path.exists():
            records, missing = lib.records_for(b)
            if found := lib.leaks(b, records):
                bad[b["run_id"]] = found
                records = [r for n, r in enumerate(records, 1) if not any(x.startswith(f"R{n} ") for x in found)]
            save(path, {"run_id": b["run_id"], "sql": b["observable"], "rule": Expected(b["expected_op"], b["expected_a"], b["expected_b"]).text(),
                        "placed": lib._when(b["placed_at"]), "deadline": lib._when(b["deadline"]), "records": [lib.as_dict(r) for r in records]})
            save(HOME / "library-missing" / f"{b['run_id']}.json", missing)
        got = json.loads(path.read_text())
        sizes[b["run_id"]] = Counter(r["kind"] for r in got["records"])
        counts.update(sizes[b["run_id"]])
        reasons.update(m.split(": ", 1)[1][:70] for m in json.loads((HOME / "library-missing" / f"{b['run_id']}.json").read_text()))
        if b["run_id"] in scored:
            frozen["library"][b["run_id"]] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **sizes[b["run_id"]]}
    FREEZE.write_text(json.dumps(frozen, indent=1) + "\n")
    return {"bets": len(sizes), "records": dict(counts), "bets_by_measures": dict(sorted(Counter(s["measure"] for s in sizes.values()).items())),
            "bets_with_no_record": sum(not s for s in sizes.values()), "left_out": dict(reasons.most_common()), "leaks_removed": bad}


def run(ids: list[str], lanes: tuple[str, str], where: Path, send: Callable[..., tuple[str, str]]) -> dict[str, Any]:
    """Way 3 first, because its calls are way 2's budget. Neither sees anything of the other."""
    out = {}
    for run_id in ids:
        path = where / "results" / f"{run_id}.json"
        if not path.exists():
            began, calls, q = time.monotonic(), Calls(where / "calls" / run_id, send), Question.load(run_id)
            three = way_three(q, lanes, calls)
            two = way_two(q, lanes, calls, three["calls"])
            save(path, {"run_id": run_id, "two": two, "three": three, "sent": calls.made, "seconds": round(time.monotonic() - began, 1),
                        "waited": round(getattr(send, "waited", 0.0), 1)})
        out[run_id] = json.loads(path.read_text())
        print(json.dumps({"run_id": run_id, "calls": [out[run_id]["two"]["calls"], out[run_id]["three"]["calls"]], "ending": out[run_id]["three"]["ending"]}), flush=True)
    return out


def verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clusters = [r["cluster"] for r in rows]
    base = base_rate([r["hit"] for r in rows])
    ways = {"stated": [r["stated_p"] for r in rows], "base_rate": base, "one_checker": [r["two"]["p"] for r in rows], "rivals": [r["three"]["p"] for r in rows],
            "one_checker_first_only": [r["two"]["first"] for r in rows], "rivals_before_opening": [r["three"]["start"] for r in rows],
            "rivals_from_even": [r["three"]["even"] for r in rows], "earlier_windows_no_model": [r["earlier"] for r in rows]}
    losses = {k: [loss(p, r["hit"]) for p, r in zip(ps, rows)] for k, ps in ways.items()}

    def against(a: str, b: str) -> dict[str, Any]:
        d = [x - y for x, y in zip(losses[a], losses[b])]
        mean, p = sum(d) / len(d), flip_test(d, clusters)
        return {"nats_a_bet": round(mean, 4), "p": round(p, 5), "beats": mean < 0 and p < 0.05}

    pairs = {"rivals_vs_one_checker": against("rivals", "one_checker"), "rivals_vs_stated": against("rivals", "stated"),
             "one_checker_vs_stated": against("one_checker", "stated"), "stated_vs_base_rate": against("stated", "base_rate")}
    return {"bets": len(rows), "clusters": len(set(clusters)), "loss": {k: round(sum(v) / len(v), 4) for k, v in losses.items()}, "tests": pairs,
            "rivals_earn_their_place": pairs["rivals_vs_one_checker"]["beats"],
            "stop_and_ask_juniper": not (pairs["rivals_vs_stated"]["beats"] or pairs["one_checker_vs_stated"]["beats"]),
            "endings": dict(Counter(r["three"]["ending"] for r in rows)), "unusable": [sum(r[w]["unusable"] for r in rows) for w in ("two", "three")],
            "calls": [sum(r[w]["calls"] for r in rows) for w in ("two", "three")]}


def score(where: Path) -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text())
    rows = []
    for b in frozen["bets"]:
        path = where / "results" / f"{b['run_id']}.json"
        if not path.exists():
            raise SystemExit(f"{b['run_id']} is not done: nothing is scored before every bet is")
        q = Question.load(b["run_id"])
        rows.append({**b, **json.loads(path.read_text()), "earlier": earlier_windows(q.records, q.rule), "has_records": bool(q.records)})
    return {"all": verdict(rows), "design_77": verdict([r for r in rows if r["design_77"]]), "with_records": verdict([r for r in rows if r["has_records"]]),
            "bets": [{"run_id": r["run_id"], "two": round(r["two"]["p"], 4), "three": round(r["three"]["p"], 4), "ending": r["three"]["ending"]} for r in rows]}


def power(tries: int = 300, flips: int = 999) -> dict[str, Any]:
    """How often the test would see a real gain, by simulation. The one checker is taken to be as good as Orion's stated chances. The rivals say the same number moved
    toward the truth by ``shift`` in log odds, with noise of their own of size ``noise``."""
    rows = json.loads(FREEZE.read_text())["bets"]
    out, rng = [], random.Random(SEED + ":power")
    for noise in (0.5, 1.0, 2.0):
        for shift in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
            seen, gain = 0, 0.0
            for _ in range(tries):
                d = []
                for r in rows:
                    x = logit(r["stated_p"])
                    y = x + (shift if r["hit"] else -shift) + rng.gauss(0, noise)
                    d.append(loss(held(1 / (1 + math.exp(-y))), r["hit"]) - loss(r["stated_p"], r["hit"]))
                gain += sum(d) / len(d)
                seen += sum(d) < 0 and flip_test(d, [r["cluster"] for r in rows], flips=flips, seed=str(rng.random())) < 0.05
            out.append({"noise": noise, "shift": shift, "mean_gain_nats": round(gain / tries, 3), "seen": round(seen / tries, 2)})
    return {"rows": out}


def committed(path: Path) -> bool:
    import subprocess

    done = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return bool(done) and not dirty


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=("freeze", "library", "run", "score", "power"))
    ap.add_argument("--dry", nargs="+", metavar="RUN_ID", help="bets that are void or not graded, at most 3")
    ap.add_argument("--scored", action="store_true")
    ap.add_argument("--only", nargs="+", default=[], help="library: these bets and not the frozen ones")
    ap.add_argument("--lanes", nargs=2, default=("fast", "agent-deep"), choices=Pool.LANES, help="two lanes with two different models")
    ap.add_argument("--pool", default="http://127.0.0.1:8127")
    ap.add_argument("--give-up-sec", type=float, default=3 * 3600.0)
    a = ap.parse_args(argv)
    if a.do == "freeze":
        got = freeze()
    elif a.do == "library":
        got = build_library(a.only)
    elif a.do == "power":
        got = power()
    elif a.do == "score":
        got = score(HOME / "scored")
    else:
        if bool(a.dry) == a.scored:
            ap.error("say --dry <ids> or --scored")
        if len(set(a.lanes)) == 1 and a.scored:
            ap.error("the rivals need two different cards")
        frozen = json.loads(FREEZE.read_text())
        where = HOME / ("scored" if a.scored else "dry")
        ids = [r["run_id"] for r in frozen["bets"]] if a.scored else a.dry
        if a.dry and (len(a.dry) > 3 or set(a.dry) & {r["run_id"] for r in frozen["bets"]}):
            ap.error("a dry run takes at most 3 bets, and none that will be scored")
        if a.scored:
            protocol = ROOT / "docs/superpowers/specs/2026-12-29-explorer-expeditions-paper-trial-protocol.md"
            if os.environ.get("EXPEDITIONS_SCORED_RUN") != "yes" or not all(map(committed, (protocol, FREEZE, Path(__file__), Path(lib.__file__)))):
                ap.error("the scored run needs EXPEDITIONS_SCORED_RUN=yes, and the protocol, the frozen list and the code committed")
            for run_id, known in frozen["library"].items():
                if hashlib.sha256((HOME / "library" / f"{run_id}.json").read_bytes()).hexdigest() != known["sha256"]:
                    ap.error(f"the records of {run_id} are not the frozen ones")
        setup = where / "setup.json"
        if not setup.exists():
            save(setup, {"lanes": list(a.lanes), "at": datetime.now(UTC).isoformat()})
        if json.loads(setup.read_text())["lanes"] != list(a.lanes):
            ap.error("this run began on other lanes")
        try:
            run(ids, tuple(a.lanes), where, Pool(a.pool, give_up_sec=a.give_up_sec))
        except Stop as exc:
            print(f"stopped: {exc}", file=sys.stderr)
            return 3
        got = {"done": len(ids)}
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
