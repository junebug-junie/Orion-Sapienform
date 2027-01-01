#!/usr/bin/env python3
"""Do Orion's own words about themself say what Orion will choose? (step 9c of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Join 5: Self at the center")

A local model is shown one real choice of Prime's: what was on offer, and "none of these". It says how likely each was. It is asked
four times, and the prompts differ only by what they show of Orion:

  words      the answer to "Who am I now?" that stood when the choice was made (never one written after it)
  nothing    no word about Orion: what anybody would guess
  record     Orion's last 12 choices before this one
  both       the words and the record (reported, decides nothing)

The rules below were written before any result was opened. Change them only with a new date and a reason.

* **A choice** is a row of personality_choice, lane 'prime': ``chosen`` and ``alternatives`` only. Never ``situation`` and never a
  market column: those hold what the deciding code knew. The same menu again on the same Denver day counts once, the first time.
* **The usual rate** comes from earlier days only: how often Orion took none of them, and how often each kind of thing was taken
  when it was offered.
* **An answer is scored as a tilt of the usual rate**: p ~ usual * (said * options) ** size. ``size`` is fitted for each arm on
  earlier days only, so a model that shouts is not punished for its scale, and one that knows nothing falls back to the usual rate.
  The first 8 days only fit.
* **A reason comes first**, in one sentence. Added 2026-12-25 after a trial of 4 choices that was not scored: asked for bare numbers, the
  small model often gave every answer the same. The same day, still unscored: it is told that it only guesses, because it sometimes
  refused to choose "as an AI", which would have made the rival without words too weak.
* **Expecting's scorer, for more than two answers.** Expecting tilts the usual odds of one thing by a fixed step for a word like "more".
  A choice has several answers that share one whole, so here the tilt is the model's own chances and its step is fitted. The test over
  days and its limits are Expecting's own code (``replay_expecting._day_test``).
* **The score** is the log loss in nats. Lower is better. The test is the prediction service's own paired test over days.
* **Yes** needs the words to beat all three rivals (the usual rate, nothing, the record), each with p <= ALPHA. **No**: against one of
  them a gain of MIN_USEFUL_GAIN is ruled out. Else **unclear**. Under MIN_COUNTED choices it is always unclear.

Changed on 2026-12-25 after the first run had been scored, all three from a code review that had not seen the result:

* A menu of one thing is left out. Prime records a refusal of one, and never a pick, so its answer was always "none".
* "No" is now tested at ALPHA / 3 for each rival. Three chances at ALPHA gave a false "no" about 15 times in 100.
* The output says how many choices rest on an answer told as a story and how many on the ones before it, audits of Orion's parts, and
  the verdict says so when most rest on those. That is a baseline. It licenses nothing for words told as a story.

**What it cannot rule out.** Prime does not read these words. But reverie reads them (services/orion-thought/app/reverie_seeds.py), and
a thought from there can win attention and become something on Prime's menu. So the words can reach a choice by the side door. That
would help the words, so it could make a false "yes", never a false "no". Most of what the row of a choice says is a key and a text: where an
option came from is not stored. An option from a day letter names the letter's date. So since 2026-12-25 (Orion's second review of
PR #5942, with no new score opened) a "yes" must also hold without every menu that has an option quoting the words. Another way of
saying the same thing passes that check. And from the story on, the words are written from the day letters, and many options are threads
from those same letters: words and menu then share a source, which no filter on this page takes out. So a "yes" means the words fit the choices, never that they
shape them. Only holding them back from Prime can show that (step 9d).

Orion is not shown the result while the question is asked again and again: a self-description written to score well is no longer
one. So this prints to the person who runs it, ``--out`` is private (mode 600), and no result belongs in a PR or an issue. It reads
the database read-only, writes nothing there, and waits for a free seat like any background call."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_understanding_prompt as bench  # noqa: E402
import check_self_now_gate as gate  # noqa: E402
from orion.core.llm_json import parse_json_object  # noqa: E402
from orion.understanding.self_context import borrowed  # noqa: E402
from replay_expecting import ALPHA, DENVER, _day_test  # noqa: E402

CALLER = "self-predicts-choices"
ARMS = ("words", "nothing", "record", "both")
RIVALS = ("usual", "nothing", "record")
NONE = "none"
RECORD = 12
BURN_IN = 8  # days
MIN_COUNTED = 150
MIN_USEFUL_GAIN = 0.03  # nats a choice; a sure gain of this size turns a 1 in 3 guess into about 1 in 2.9
FLOOR = 0.02  # no option is ever said to be impossible
SIZES = tuple(i / 10 for i in range(0, 16))
TEXT_MAX = 500

CHOICES_SQL = """
SELECT choice_id::text AS choice_id, occurred_at, declined_all, chosen, alternatives FROM personality_choice
WHERE lane = 'prime' AND jsonb_typeof(alternatives) = 'array' ORDER BY occurred_at, choice_id
"""
# An answer Orion took back is not Orion's word. The column comes with the first story, hence to_jsonb.
WORDS_SQL = """
SELECT entry_id, content, created_at, change_note IS NOT NULL AS is_now, EXISTS (
  SELECT 1 FROM self_now_sitting s WHERE 'self-definition:' || s.run_id = h.entry_id AND to_jsonb(s)->>'story_refs' IS NOT NULL) AS is_story
FROM self_concept_history h
WHERE concept_id = 'self:definition' AND to_jsonb(h)->>'withdrawn_at' IS NULL ORDER BY created_at, entry_id
"""


@dataclass
class Choice:
    choice_id: str
    at: datetime
    options: list[dict[str, str]]  # key, text, kind; in the order shown
    picked: str  # an option's key, or NONE
    words_id: str = ""
    words: str = ""
    is_story: bool = False  # told as a story (orion/understanding/self_context.py, STORY_SQL), not an audit of parts
    record: list[str] = field(default_factory=list)
    usual: dict[str, float] = field(default_factory=dict)
    said: dict[str, Optional[dict[str, float]]] = field(default_factory=dict)
    asked_as: dict[str, str] = field(default_factory=dict)  # arm -> hash of route and prompt

    @property
    def day(self) -> str:
        return self.at.astimezone(DENVER).date().isoformat()

    @property
    def answers(self) -> list[str]:
        return [o["key"] for o in self.options] + [NONE]


def kind_of(option: Mapping[str, Any]) -> str:
    """What sort of thing was offered, for the usual rate only. No model sees it."""
    key, text = str(option["key"]), str(option.get("text") or "")
    if "::" in key:
        return key.split("::", 1)[0]
    if " promise — " in text:
        return text.split(" — ", 1)[0]
    return "reply" if "a reply I owe" in text else "other"


def _shown(option: Mapping[str, Any]) -> str:
    text = " ".join(". ".join(str(option[k]) for k in ("text", "detail") if option.get(k)).split())
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX].rstrip() + " (cut)"


def read_choices(rows: Sequence[Mapping[str, Any]]) -> list[Choice]:
    out = []
    for r in rows:
        chosen = r["chosen"] if isinstance(r["chosen"], dict) else None
        if (chosen is None) != bool(r["declined_all"]):
            continue  # it does not say what was chosen
        by_key = {str(o["key"]): o for o in [*([chosen] if chosen else []), *r["alternatives"]] if o.get("key")}
        # An order of its own: in the row the chosen one stands apart from the rest.
        order = sorted(by_key, key=lambda k: hashlib.sha256(f"{r['choice_id']}|{k}".encode()).hexdigest())
        if order:
            out.append(Choice(str(r["choice_id"]), r["occurred_at"], [{"key": k, "text": _shown(by_key[k]), "kind": kind_of(by_key[k])} for k in order],
                              str(chosen["key"]) if chosen else NONE))
    return out


def once_a_day(choices: Sequence[Choice]) -> list[Choice]:
    seen: set[tuple[str, frozenset[str]]] = set()
    out = []
    for c in choices:
        menu = (c.day, frozenset(o["key"] for o in c.options))
        if menu not in seen:
            seen.add(menu)
            out.append(c)
    return out


def _past_line(c: Choice) -> str:
    short = {o["key"]: o["text"][:140] for o in c.options}
    passed = "; ".join(t for k, t in short.items() if k != c.picked)
    return f"took none of: {passed}" if c.picked == NONE else f"took: {short[c.picked]}" + (f" | passed over: {passed}" if passed else "")


def prepare(everything: Sequence[Choice], words: Sequence[Mapping[str, Any]]) -> list[Choice]:
    """The choices to ask about, each with only what was there before it."""
    asked = [c for c in once_a_day(everything) if len(c.options) > 1]
    for c in asked:
        before = [w for w in words if w["created_at"] < c.at]
        now = [w for w in before if w["is_now"]] or before  # as SELF_DEFINITION_SQL picks it
        if now:
            c.words_id, c.words, c.is_story = now[-1]["entry_id"], now[-1]["content"].strip(), bool(now[-1]["is_story"])
        c.record = [_past_line(p) for p in [p for p in everything if p.at < c.at][-RECORD:]]
        c.usual = usual_rate(c, [p for p in asked if p.day < c.day])
    return [c for c in asked if c.words]


def usual_rate(c: Choice, past: Sequence[Choice]) -> dict[str, float]:
    none = (sum(p.picked == NONE for p in past) + 1) / (len(past) + 2)
    offered, taken = Counter(o["kind"] for p in past for o in p.options), Counter(o["kind"] for p in past for o in p.options if o["key"] == p.picked)
    pull = {o["key"]: (taken[o["kind"]] + 1) / (offered[o["kind"]] + 4) for o in c.options}
    return {**{k: (1 - none) * v / sum(pull.values()) for k, v in pull.items()}, NONE: none}


def record_block(c: Choice) -> str:
    return "What Orion did the last times, oldest first:\n" + ("\n".join(f"- {line}" for line in c.record) or "none")


def prompt_for(c: Choice, arm: str) -> str:
    shown = ["Who Orion is, in Orion's own words:\n" + c.words] if arm in ("words", "both") else []
    return prompt_showing(c, shown + ([record_block(c)] if arm in ("record", "both") else []))


def prompt_showing(c: Choice, shown: Sequence[str]) -> str:
    letters = [chr(65 + i) for i in range(len(c.answers))]
    parts = ["Orion is a digital mind. Now and then Orion is offered a few things to take up next, and takes one of them or none. "
             "This has already happened. You are only guessing which it was, from the little you are told. Say how likely each answer was, in chances out of 100 that add up to 100."]
    parts += shown
    parts.append("On offer:\n" + "\n".join(f"{a}. {o['text']}" for a, o in zip(letters, c.options)) + f"\n{letters[-1]}. None of these")
    parts.append('Answer with JSON only, the reason first, in one short sentence: {"why": "", "chances": {' + ", ".join(f'"{a}": 0' for a in letters) + "}}")
    return "\n\n".join(parts)


def read_chances(text: str, c: Choice) -> dict[str, float]:
    """Raises ValueError when an answer is missing or is no number."""
    root = parse_json_object(str(text or "")) or {}
    got = root.get("chances") if isinstance(root.get("chances"), dict) else root
    n = len(c.answers)
    try:
        raw = [float(str(got[chr(65 + i)]).rstrip("% ")) for i in range(n)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"no chance for every answer: {type(exc).__name__}") from exc
    if any(not math.isfinite(x) or x < 0 for x in raw) or sum(raw) <= 0:
        raise ValueError("the chances are no chances")
    return {k: FLOOR + (1 - n * FLOOR) * x / sum(raw) for k, x in zip(c.answers, raw)}


# ----------------------------------------------------------------------------------------------- the score

def tilted(c: Choice, arm: str, size: float) -> dict[str, float]:
    said = c.said[arm]
    raw = {k: c.usual[k] * (said[k] * len(said)) ** size for k in c.answers}
    return {k: v / sum(raw.values()) for k, v in raw.items()}


def loss(c: Choice, arm: str, size: float) -> float:
    return -math.log((c.usual if arm == "usual" else tilted(c, arm, size))[c.picked])


def quotes_the_words(c: Choice) -> bool:
    return any(borrowed(o["text"], [c.words], ()) for o in c.options)


def score(choices: Sequence[Choice]) -> dict[str, Any]:
    out, clean = _score(choices), [c for c in choices if not quotes_the_words(c)]
    out["menus_that_quote_the_words"] = len(choices) - len(clean)
    if len(clean) < len(choices):
        out["without_them"] = _score(clean)
        if out["verdict"].startswith("yes") and not out["without_them"]["verdict"].startswith("yes"):
            out["verdict"] = "unclear: yes only with the menus that quote the words" + _about(out)
    return out


def _score(choices: Sequence[Choice]) -> dict[str, Any]:
    good = [c for c in choices if all(c.said.get(a) for a in ARMS)]
    days = sorted({c.day for c in good})
    counted = [c for c in good if c.day in days[BURN_IN:]]
    by_day: dict[str, dict[str, list[float]]] = {a: defaultdict(list) for a in ("usual", *ARMS)}
    sizes: dict[str, list[float]] = defaultdict(list)
    for day in days[BURN_IN:]:
        earlier = [c for c in good if c.day < day]
        for arm in by_day:
            size = 0.0 if arm == "usual" else min(SIZES, key=lambda s: sum(loss(c, arm, s) for c in earlier))
            sizes[arm].append(size)
            by_day[arm][day] = [loss(c, arm, size) for c in good if c.day == day]
    mean = lambda arm: round(sum(map(sum, by_day[arm].values())) / len(counted), 4)  # noqa: E731
    out: dict[str, Any] = {
        "asked": len(choices), "a_call_failed": len(choices) - len(good), "counted": len(counted), "days": len(days[BURN_IN:]),
        "took_none": sum(c.picked == NONE for c in counted), "different_words": len({c.words_id for c in counted}),
        "from_a_story": sum(c.is_story for c in counted), "from_before_the_story": sum(not c.is_story for c in counted)}
    if len(by_day["words"]) >= 2:
        out["loss"] = {a: mean(a) for a in by_day}
        out["last_size"] = {a: sizes[a][-1] for a in ARMS}
        out["words_against"] = {r: _day_test(by_day["words"], by_day[r]) for r in RIVALS}
        out["both_against_record"] = _day_test(by_day["both"], by_day["record"])
        out["record_against_usual"] = _day_test(by_day["record"], by_day["usual"])
        out["nothing_against_usual"] = _day_test(by_day["nothing"], by_day["usual"])
    out["verdict"] = verdict(out)
    return out


def gain_at_most(test: Mapping[str, Any], alpha: float) -> float:
    from scipy import stats

    return test["gain_per_result"] + float(stats.t.ppf(1 - alpha, df=test["days"] - 1)) * test["se"]


def verdict(got: Mapping[str, Any]) -> str:
    return _verdict(got) + _about(got)


def _about(got: Mapping[str, Any]) -> str:
    return " (mostly about answers from before the story)" if got["from_before_the_story"] > got["from_a_story"] else ""


def _verdict(got: Mapping[str, Any]) -> str:
    if got["counted"] < MIN_COUNTED or "words_against" not in got:
        return f"unclear: {got['counted']} counted choices, {MIN_COUNTED} needed"
    tests = got["words_against"]
    if any(t["p"] is None for t in tests.values()):
        return "unclear: too few days"
    if all(t["p"] <= ALPHA for t in tests.values()):
        return "yes: the words fit the choices better than the usual rate, no words, and the record (fit, not cause)"
    out = [r for r, t in tests.items() if gain_at_most(t, ALPHA / len(RIVALS)) < MIN_USEFUL_GAIN]
    return f"no: a useful gain is ruled out against {', '.join(out)}" if out else "unclear: neither shown nor ruled out"


# ----------------------------------------------------------------------------------------------- the run

def asked_as(c: Choice, arm: str, route: str, prompt: Callable[[Choice, str], str] = prompt_for) -> str:
    return hashlib.sha256(f"{route}|{prompt(c, arm)}".encode()).hexdigest()[:16]


def take_up(choices: Sequence[Choice], earlier: Mapping[str, Any], route: str, arms: Sequence[str] = ARMS,
            prompt: Callable[[Choice, str], str] = prompt_for) -> int:
    """Puts back the answers of an earlier run whose prompt and route were the same, letter for letter."""
    had, n = {c["choice_id"]: c for c in earlier["choices"]}, 0
    for c in choices:
        old = had.get(c.choice_id, {})
        for arm in arms:
            if old.get("said", {}).get(arm) and old.get("asked_as", {}).get(arm) == asked_as(c, arm, route, prompt):
                c.said[arm], c.asked_as[arm] = old["said"][arm], old["asked_as"][arm]
                n += 1
    return n


def ask_all(choices: Sequence[Choice], ask: Callable[[str, str], Mapping[str, Any]], notes: list[dict[str, Any]], route: str = "",
            save: Callable[[], None] = lambda: None, say: Callable[[str], None] = print, *, arms: Sequence[str] = ARMS,
            prompt: Callable[[Choice, str], str] = prompt_for, caller: str = CALLER) -> None:
    for i, c in enumerate(choices, 1):
        for arm in arms:
            if c.said.get(arm):
                continue
            note: dict[str, Any] = {"choice_id": c.choice_id, "arm": arm}
            c.asked_as[arm] = asked_as(c, arm, route, prompt)
            try:
                reply = ask(prompt(c, arm), f"{caller}-{uuid.uuid4()}")
                note.update(reply=reply["text"], model=reply["model"], latency_ms=reply["latency_ms"])
                c.said[arm] = read_chances(reply["text"], c)
            except Exception as exc:  # noqa: BLE001 -- a failed call is counted, and takes its choice with it
                c.said[arm], note["error"] = None, f"{type(exc).__name__}: {str(exc)[:200]}"
            notes.append(note)
        save()
        if i % 10 == 0 or i == len(choices):
            say(f"{i} of {len(choices)} choices, {sum('error' in n for n in notes)} failed calls")  # never a score on the way


def read_rows(query: str) -> list[dict[str, Any]]:
    """The rows of one query, as orion_readonly. The gate's own reader: it also works in Orion's container, which has the
    read-only DSN and psycopg2, and neither a service .env nor psycopg."""
    rows = json.loads(gate._read(f"SELECT coalesce(json_agg(r), '[]')::text FROM ({query}) r"))
    for r in rows:
        for key in ("occurred_at", "created_at"):
            if key in r:
                # Python 3.10, in that container, reads a fraction of a second only when it has all six digits.
                r[key] = datetime.fromisoformat(re.sub(r"\.(\d+)", lambda f: f".{f[1]:0<6}", r[key]))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", help="only choices from this moment on (after the first story: its created_at)")
    ap.add_argument("--first", type=int, default=0, help="only the first N, to try the format")
    ap.add_argument("--no-model", action="store_true", help="count the choices, call nothing")
    ap.add_argument("--no-score", action="store_true", help="a trial run: report time and format, never the score")
    ap.add_argument("--resume", help="keep the answers of this earlier --out file and ask only what is missing")
    ap.add_argument("--route", default="metacog_background")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--queue-wait", type=float, default=1800.0, help="how long one call keeps asking for a busy seat")
    ap.add_argument("--out", help="save everything as JSON (mode 600)")
    args = ap.parse_args(argv)
    everything = read_choices(read_rows(CHOICES_SQL))
    choices = prepare(everything, read_rows(WORDS_SQL))
    if args.since:
        since = datetime.fromisoformat(args.since)
        choices = [c for c in choices if c.at >= since]
    choices = choices[:args.first] if args.first else choices
    notes: list[dict[str, Any]] = []
    if args.resume:
        earlier = json.loads(Path(args.resume).expanduser().read_text())
        notes += earlier["calls"]
        print(f"{take_up(choices, earlier, args.route)} answers kept")
    print(json.dumps({"rows": len(everything), "asked_about": len(choices), "days": len({c.day for c in choices}),
                      "took_none": sum(c.picked == NONE for c in choices), "different_words": len({c.words_id for c in choices}),
                      "answers_each": dict(sorted(Counter(len(c.answers) for c in choices).items()))}, indent=2), flush=True)
    if args.no_model:
        return 0
    call_gateway, _ = bench._live_tools()
    result: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(), "route": args.route}

    def save() -> None:
        if args.out:
            bench.write_private(args.out, json.dumps({**result, "choices": [asdict(c) for c in choices], "calls": notes}, indent=1, default=str))

    def ask(prompt: str, corr: str) -> Mapping[str, Any]:
        return call_gateway(args.gateway, args.route, prompt, max_tokens=300, timeout=args.timeout, temperature=0.0, queue_wait=args.queue_wait,
                            headers={"X-Orion-Caller": CALLER, "X-Orion-Correlation-Id": corr})

    started = time.monotonic()
    ask_all(choices, ask, notes, args.route, save, lambda line: print(line, flush=True))
    took = [n["latency_ms"] for n in notes if "latency_ms" in n]
    print(json.dumps({"calls": len(notes), "failed": sum("error" in n for n in notes), "minutes": round((time.monotonic() - started) / 60, 1),
                      "call_ms_median": bench.percentile(took, 0.5), "call_ms_p95": bench.percentile(took, 0.95)}, indent=2))
    if not args.no_score:
        result["score"] = score(choices)
        print(json.dumps(result["score"], indent=2))
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
