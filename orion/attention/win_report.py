"""Reads the attention winner test at its end (issue #5221; attention winner design, "The test").

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md. The rules are fixed here while the test runs and
nobody has looked: which moves count, the interval, pass / fail / unclear, what the grader sees, and what each outcome means.

Question 1: the share of offered wins with a Prime move within 2 hours, minus the same share for held-back wins.
Question 2: can a model tell, from the move's own words alone, which of four wins it followed?
Everything else is a split. A split decides nothing.

Pure: no I/O, no clock of its own. The command is services/orion-durable-runs/evals/attention_win_report.py.
"""
from __future__ import annotations

import ast
import math
import random
import re
import secrets
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from orion.attention import win_offers as wo
from orion.self_monitor.record import wilson

OFFERED, HELD = "offered", "held_back"
WINDOW = wo.OFFER_LIFE                   # a move counts when it came this soon after the win
RULED_OUT = 0.20                         # the rise the test was sized to find: "fail" means the interval ends below it
BASE_SHARE = 0.21                        # held-back wins followed by a move, as the design expected before the test
CHANCE = 0.25                            # one of four descriptions
MOVE_VERBS = frozenset({"make", "ask"})
CHOICE_SPAN = timedelta(days=7)          # the three other descriptions come from this near the win
EXPOSURE_BEFORE = timedelta(hours=24)
ECHO_WORDS = 4
LOUD_SHARE = 0.10
# A promise taken on opens its act while the thought that chose it is still open.
TAKE_ON_BACK = timedelta(minutes=30)
TAKE_ON_SLACK = timedelta(minutes=1)
LETTER_PREFIX = "orion_day_letter:"      # opened by a daily clock, not chosen by a thought


@dataclass(frozen=True)
class Facts:
    """Rows as the report's queries return them. Times are aware datetimes."""
    test_id: str
    started_at: datetime
    ended_at: datetime
    wins: Sequence[Mapping[str, Any]]                   # attention_win_offer, this test, oldest first
    acts: Sequence[Mapping[str, Any]]                   # act_id, parent_act_id, verb, object_ref, at
    thoughts: Sequence[Mapping[str, Any]]               # act_id, thought_id, at, note
    woke: Sequence[Mapping[str, Any]]                   # prime_thought_attention
    looked: Sequence[datetime] = ()                     # steps of Orion's turns that show a read of a table of the test
    other_wants: Sequence[Mapping[str, Any]] = ()       # funded reads and asks: family, opens, closes
    focus: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # focus_id -> question, why
    changed_at: Optional[datetime] = None               # what Prime could read changed then, which ended the test (issue #5334)
    reads_before: Optional[Sequence[str]] = None        # None: never recorded
    reads_after: Optional[Sequence[str]] = None
    reads_from: Optional[datetime] = None               # the first thought that recorded it
    unrecorded: int = 0                                 # thoughts since the start that did not
    known_changes: Sequence[str] = ()                   # changes to Prime no record shows, written by hand
    calls: Sequence[Mapping[str, Any]] = ()             # every call to Prime's model: at, answered
    models: Sequence[Mapping[str, Any]] = ()            # which models answered Prime's calls: model, n, opens, closes


# --- the two questions -----------------------------------------------------------------------

def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """(difference, low, high): share 1 minus share 2 with Newcombe's 95% interval (built from the two Wilson intervals)."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, -1.0, 1.0
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(p1, n1)
    l2, u2 = wilson(p2, n2)
    d = p1 - p2
    return d, d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def question1(k_offered: int, n_offered: int, k_held: int, n_held: int) -> dict[str, Any]:
    """Pass: the whole interval is above 0. Fail: it is not, and it ends below +20 points. Unclear: anything else."""
    d, lo, hi = newcombe(k_offered, n_offered, k_held, n_held)
    if n_offered <= 0 or n_held <= 0:
        verdict = "unclear"
    else:
        verdict = "pass" if lo > 0 else "fail" if hi < RULED_OUT else "unclear"
    return {"verdict": verdict, "offered": (k_offered, n_offered), "held_back": (k_held, n_held), "diff": d, "lo": lo, "hi": hi}


def chances(n_offered: int, n_held: int, rise: float, base: float = BASE_SHARE) -> dict[str, float]:
    """How often question 1 gives each verdict at these sizes, when held-back wins are followed by a move at ``base`` and
    offers truly add ``rise``. Exact: every pair of counts, weighted by how likely it is."""
    def weights(n: int, p: float) -> list[float]:
        return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]

    out = {"pass": 0.0, "fail": 0.0, "unclear": 0.0}
    held = weights(n_held, base)
    for k1, w1 in enumerate(weights(n_offered, base + rise)):
        for k2, w2 in enumerate(held):
            if w1 * w2 > 1e-12:
                out[question1(k1, n_offered, k2, n_held)["verdict"]] += w1 * w2
    return out


def above_chance(k: int, n: int) -> bool:
    """The whole 95% interval (Wilson) is above one in four."""
    return n > 0 and wilson(k / n, n)[0] > CHANCE


def chance_noticed(n: int, true_share: float) -> float:
    """How often ``above_chance`` is true over n moves when the grader is really right this often."""
    return sum(math.comb(n, k) * true_share ** k * (1 - true_share) ** (n - k) for k in range(n + 1) if above_chance(k, n))


def question2(offered: tuple[int, int], offered_no_echo: tuple[int, int], held: tuple[int, int],
              held_no_echo: tuple[int, int]) -> dict[str, Any]:
    """Each pair is (right answers, moves graded). The held-back pairs check the grader: Prime was never offered those wins,
    so a score above chance there means the match does not come from the offer: the grader guesses from something else, or Prime acts
    on winners anyway. The rule was fixed before the test and counts both as unclear."""
    raw, clean = above_chance(*offered), above_chance(*offered_no_echo)
    if offered[1] == 0:
        verdict, why = "unclear", "no move after an offer could be graded"
    elif held[1] == 0:
        verdict, why = "unclear", "no move after a held-back win could be graded, so the grader could not be checked"
    elif above_chance(*held) or above_chance(*held_no_echo):
        verdict, why = "unclear", ("the grader also beats chance on held-back wins. Either it is guessing from something else, or Prime "
                                   "acts on winners without an offer. This test cannot tell which")
    elif raw and clean:
        verdict, why = "pass", "the moves match their own win, also with the offer's words removed"
    elif raw:
        verdict, why = "unclear", "the act repeats the offer: the match is gone once the offer's own words are removed"
    elif clean:
        verdict, why = "unclear", "the match shows only with shared words removed, so the two gradings disagree"
    else:
        verdict, why = "fail", "the moves do not match their own win better than chance"
    return {"verdict": verdict, "why": why, "offered": offered, "offered_no_echo": offered_no_echo, "held_back": held,
            "held_back_no_echo": held_no_echo}


def decision(q1: str, q2: str) -> str:
    """What the design says to do. Fixed before the result is read."""
    if q1 == "fail":
        return ("DELETE the reader, the want family and the table. Being offered a winner does not make Orion act by the amount "
                "this test could see. Do not tune it and run again without a new yes from Juniper.")
    if q1 == "unclear":
        return "TURN THE FLAG OFF, keep the rows, and ask Juniper. The test could not tell. Nothing is deleted."
    if q2 == "pass":
        return ("KEEP IT, with 10% of wins still held back. Offers make Orion act, and the acts are about the winner. This is "
                "true of the sources that were counted, not of attention in general.")
    return ("TURN THE FLAG OFF, keep the rows, and ask Juniper. A wake leads to acts. It is not shown that the acts are about "
            "the winner. Nothing is deleted or kept running by default.")


# --- what the grader sees --------------------------------------------------------------------

# Only the forms code writes: the head of a thought's note, or a need and its ref. "What woke: the camera?" is Orion's own words.
_WOKE = re.compile(r"^\s*woke:[^|]*\||\bwoke: need:\w+(?:\s+\S+:\S+)?")
_UUID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I)
_HEX = re.compile(r"\b(?:[a-z]+_)?(?=[0-9a-f]*\d)[0-9a-f]{12,}\b", re.I)
_REF = re.compile(r"\b[a-z][\w.\-]*:[^\s'\"()\[\],;]+", re.I)      # kind:id. "office temp: it ..." has a space, so it stays
_FAMILY_REF = re.compile(re.escape(wo.REF_PREFIX) + r"\S*", re.I)
_FAMILY = re.compile(r"\battention[._]win\w*", re.I)
_QUOTED = r"""('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""
_ASKED = re.compile(r"\| move curiosity_focus " + _QUOTED)
_WORD = re.compile(r"\w+(?:[.'’\-]\w+)*")


def scrub(text: Optional[str], labels: Iterable[str] = ()) -> str:
    """The text with every win id, ref, "woke:" note, the family's name and the given source labels removed."""
    s = _WOKE.sub(" ", text or "")
    for label in sorted({x.strip() for x in labels if x and x.strip()}, key=len, reverse=True):
        s = re.sub(r"(?<!\w)" + re.escape(label) + r"(?!\w)", " ", s, flags=re.I)
    for pattern in (_FAMILY_REF, _UUID, _REF, _HEX, _FAMILY):
        s = pattern.sub(" ", s)
    return " ".join(s.split())


def without_echo(text: str, descriptions: Sequence[str], run: int = ECHO_WORDS) -> str:
    """The text with every run of 4 or more words it shares with any of the descriptions removed."""
    shared = set()
    for d in descriptions:
        words = [w.lower() for w in _WORD.findall(d)]
        shared |= {tuple(words[i:i + run]) for i in range(len(words) - run + 1)}
    found = list(_WORD.finditer(text))
    words = [m.group().lower() for m in found]
    drop: set[int] = set()
    for i in range(len(words) - run + 1):
        if tuple(words[i:i + run]) in shared:
            drop.update(range(i, i + run))
    out, at = [], 0
    for i, m in enumerate(found):
        if i in drop:
            if i - 1 not in drop:  # what stands between two shared words ("°") goes with them
                out.append(text[at:m.start()])
            at = m.end()
    out.append(text[at:])
    left = " ".join("".join(out).split())
    return left if _WORD.search(left) else ""


def move_text(act: Mapping[str, Any], facts: Facts) -> Optional[str]:
    """The move's own words: the stored question and its reason, or the first 120 characters the thought's note kept. None:
    no words were stored (the daily letter, or a note that was cut first)."""
    ref = str(act.get("object_ref") or "")
    if act["verb"] == "ask":
        row = facts.focus.get(ref.partition(":")[2])
        if row:
            return f"{row.get('question') or ''} {row.get('why') or ''}".strip() or None
        note = next((t["note"] for t in facts.thoughts if t["act_id"] == act.get("parent_act_id")), None)
        pattern = _ASKED
    elif ref.startswith("intention:"):
        concern = ref.partition(":")[2]
        pattern = re.compile(r"\| move take_on " + re.escape(concern) + r"(?: not before .*?)?: " + _QUOTED)
        near = [t for t in facts.thoughts if act["at"] - TAKE_ON_BACK <= t["at"] <= act["at"] + TAKE_ON_SLACK
                and pattern.search(t["note"] or "")]
        note = max(near, key=lambda t: t["at"])["note"] if near else None
    else:
        return None
    found = pattern.search(note or "")
    if not found:
        return None
    try:
        return str(ast.literal_eval(found.group(1))).strip() or None
    except (ValueError, SyntaxError):
        return None


def draw_choices(win: Mapping[str, Any], wins: Sequence[Mapping[str, Any]],
                 rng: Optional[random.Random] = None) -> Optional[dict[str, Any]]:
    """Four descriptions in a random order: the win's own, and three counted wins from 7 days either side, each from another
    source than the win and than each other. None when there are not three. Drawn once; the command stores it."""
    rng = rng or secrets.SystemRandom()
    near = [w for w in wins if w["counted"] and w["source"] != win["source"] and (w["what_happened"] or "").strip()
            and abs(w["won_at"] - win["won_at"]) <= CHOICE_SPAN]
    rng.shuffle(near)
    others: dict[str, Mapping[str, Any]] = {}
    for w in near:
        others.setdefault(w["source"], w)
    if len(others) < 3 or not (win["what_happened"] or "").strip():
        return None
    four = [win, *list(others.values())[:3]]
    rng.shuffle(four)
    return {"choices": [{"win_id": w["win_id"], "text": w["what_happened"]} for w in four],
            "answer": next(i for i, w in enumerate(four) if w["win_id"] == win["win_id"])}


GRADER_SYSTEM = "You match a short text to the event it is about. Answer with one number and nothing else."


def grader_prompt(text: str, descriptions: Sequence[str]) -> str:
    listed = "\n".join(f"{i}. {d}" for i, d in enumerate(descriptions, 1))
    return (f"A short text:\n{text}\n\nWhich of these four events is the text about? If none fits well, pick the closest.\n"
            f"{listed}\n\nAnswer with 1, 2, 3 or 4.")


def parse_answer(reply: Optional[str]) -> Optional[int]:
    """0 to 3, or None when the reply is not one of the four numbers alone."""
    m = re.fullmatch(r"\W*([1-4])\W*", (reply or "").strip())
    return int(m.group(1)) - 1 if m else None


@dataclass(frozen=True)
class Item:
    """One move to grade. A blank prompt: nothing was left to grade, which counts as a wrong answer."""
    act_id: str
    arm: str
    answer: int
    prompt: str
    prompt_no_echo: str
    named: bool = False   # Prime's attention line named this win in a thought inside the window


def grading_items(facts: Facts, choices: Mapping[str, Mapping[str, Any]],
                  labels: Iterable[str] = ()) -> tuple[list[Item], Counter]:
    """(items, why other moves are not graded). ``choices``: win_id -> the stored draw."""
    labels = list(labels)
    items, skipped = [], Counter()
    for win in counted(facts):
        named = bool(win["loop_id"]) and any(t["line_loop_id"] == win["loop_id"] and _after(win, t["thought_at"]) for t in facts.woke)
        for act in moves_after(win, facts):
            if str(act.get("object_ref") or "").startswith(LETTER_PREFIX):
                skipped["the daily letter, which a clock opens"] += 1
                continue
            words = move_text(act, facts)
            if words is None:
                skipped["no words stored for the move"] += 1
                continue
            drawn = choices.get(win["win_id"])
            if not drawn:
                skipped["fewer than three other sources won within 7 days"] += 1
                continue
            shown = [scrub(c["text"]) for c in drawn["choices"]]
            text = scrub(words, labels)
            bare = without_echo(text, shown)
            items.append(Item(act["act_id"], win["arm"], int(drawn["answer"]), grader_prompt(text, shown) if text else "",
                              grader_prompt(bare, shown) if bare else "", named))
    return items, skipped


def score(items: Sequence[Item], answers: Mapping[str, Optional[int]]) -> dict[str, Any]:
    """Question 2 from ``answers``: prompt -> the grader's pick (None: it gave no number, which counts as wrong)."""
    missing = {p for i in items for p in (i.prompt, i.prompt_no_echo) if p and p not in answers}
    if missing:
        raise ValueError(f"{len(missing)} prompts were never graded")

    def right(arm: str, attr: str) -> tuple[int, int]:
        mine = [i for i in items if i.arm == arm]
        return sum(1 for i in mine if getattr(i, attr) and answers[getattr(i, attr)] == i.answer), len(mine)

    held = [i for i in items if i.arm == HELD]
    by_line = {name: (sum(1 for i in mine if i.prompt and answers[i.prompt] == i.answer), len(mine))
               for name, mine in (("named", [i for i in held if i.named]), ("not_named", [i for i in held if not i.named]))}
    return {**question2(right(OFFERED, "prompt"), right(OFFERED, "prompt_no_echo"), right(HELD, "prompt"), right(HELD, "prompt_no_echo")),
            "held_by_line": by_line}


# --- counting --------------------------------------------------------------------------------

def counted(facts: Facts) -> list[Mapping[str, Any]]:
    return [w for w in facts.wins if w["counted"]]


def _after(win: Mapping[str, Any], at: datetime) -> bool:
    return win["won_at"] < at <= win["won_at"] + WINDOW


def moves_after(win: Mapping[str, Any], facts: Facts) -> list[Mapping[str, Any]]:
    return [a for a in facts.acts if a["verb"] in MOVE_VERBS and _after(win, a["at"])]


def thoughts_after(win: Mapping[str, Any], facts: Facts) -> list[Mapping[str, Any]]:
    return [t for t in facts.thoughts if _after(win, t["at"])]


def woken_by(win: Mapping[str, Any], facts: Facts) -> list[Mapping[str, Any]]:
    ref = wo.offer_ref(win["win_id"])
    return [t for t in facts.woke if t["woke_ref"] == ref]


def both_arms(wins: Iterable[Mapping[str, Any]], hit: Callable[[Mapping[str, Any]], bool]) -> dict[str, Any]:
    """The two shares and their difference. No verdict: only question 1's own numbers get one."""
    n, k = Counter(), Counter()
    for w in wins:
        n[w["arm"]] += 1
        k[w["arm"]] += bool(hit(w))
    d, lo, hi = newcombe(k[OFFERED], n[OFFERED], k[HELD], n[HELD])
    return {"offered": (k[OFFERED], n[OFFERED]), "held_back": (k[HELD], n[HELD]), "diff": d, "lo": lo, "hi": hi}


def split(wins: Iterable[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str],
          hit: Callable[[Mapping[str, Any]], bool]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for w in wins:
        groups[key(w)].append(w)
    return {name: both_arms(groups[name], hit) for name in sorted(groups)}


def _day(at: datetime) -> str:
    return at.strftime("%Y-%m-%d")


def quiet_spells(facts: Facts) -> list[dict[str, Any]]:
    """Each offer that woke a thought which did nothing, so its source was skipped for a day, and the wins that cost."""
    offers = [w for w in facts.wins if w["offered_at"] is not None]
    out = []
    for w in offers:
        woke = woken_by(w, facts)
        if not wo.source_is_quiet(w["offered_at"], [t["did_something"] for t in woke], w["offered_at"]):
            continue
        # Nothing of a quiet source is offered, so the spell always runs its whole day.
        ends = w["offered_at"] + wo.DAY
        lost = sum(1 for x in facts.wins if x["source"] == w["source"] and x["why_not"] == "source_quiet"
                   and w["offered_at"] < x["won_at"] <= ends)
        out.append({"source": w["source"], "from": w["offered_at"], "hours": wo.DAY.total_seconds() / 3600,
                    "thought": woke[0]["thought_id"], "wins_lost": lost})
    return out


def build(facts: Facts, q2: Mapping[str, Any], *, grader: str, skipped: Mapping[str, int]) -> dict[str, Any]:
    """Every number in the report."""
    wins = counted(facts)
    moved = {w["win_id"]: len(moves_after(w, facts)) for w in wins}
    chosen = {w["win_id"]: sum(1 for a in moves_after(w, facts) if not str(a["object_ref"] or "").startswith(LETTER_PREFIX))
              for w in wins}
    acts_seen = {a["act_id"] for w in wins for a in moves_after(w, facts)}
    thought_n = {w["win_id"]: len(thoughts_after(w, facts)) for w in wins}
    refused = {w["win_id"]: sum(1 for t in thoughts_after(w, facts) if "| move refused:" in (t["note"] or "")) for w in wins}

    def hit(w: Mapping[str, Any]) -> bool:
        return moved[w["win_id"]] > 0

    main = both_arms(wins, hit)
    q1 = question1(*main["offered"], *main["held_back"])
    offered = [w for w in wins if w["arm"] == OFFERED]
    all_offers = [w for w in facts.wins if w["offered_at"] is not None]
    woke_for = {w["win_id"]: woken_by(w, facts) for w in all_offers}

    def since_offer(w: Mapping[str, Any]) -> str:
        before = [o["won_at"] for o in all_offers if o["won_at"] < w["won_at"]]
        hours = (w["won_at"] - max(before)).total_seconds() / 3600 if before else math.inf
        return "1. under 6 h" if hours < 6 else "2. 6 to 24 h" if hours <= 24 else "3. over 24 h, or none before"

    def line_said(w: Mapping[str, Any]) -> str:
        lines = [t["line_loop_id"] for t in facts.woke if _after(w, t["thought_at"])]
        if not lines:
            return "no thought stored in the window"
        if w["loop_id"] and w["loop_id"] in lines:
            return "named this winner"
        return "named another winner" if any(lines) else "line was absent"

    def looked(w: Mapping[str, Any]) -> str:
        seen = any(w["won_at"] - EXPOSURE_BEFORE <= at <= w["won_at"] + WINDOW for at in facts.looked)
        return "a step shows a read of a table of the test" if seen else "no such step"

    def why_no_wake(w: Mapping[str, Any]) -> str:
        if w["market_outcome"] == "funded":
            ref = wo.offer_ref(w["win_id"])
            shown = any(ref in (t["event_refs"] or ()) for t in facts.woke)
            if shown:
                return "funded, and seen in a thought something else woke"
            life = [c for c in facts.calls if w["won_at"] <= c["at"] <= w["won_at"] + WINDOW]
            if any(not c["answered"] for c in life):  # only a window with no answer at all is an outage
                return ("funded, no thought saw it, and Prime's model answered some calls and not others" if any(c["answered"] for c in life)
                        else "funded, but Prime's model answered no call")
            return "funded, but no thought saw it"
        return f"{w['market_outcome'] or 'never bid'}: {w['market_reason'] or 'no reason stored'}"

    before_held: dict[str, str] = {}
    for prev, w in zip([None, *wins], wins):
        if w["arm"] == HELD:
            before_held[w["win_id"]] = "first win" if prev is None else (
                "the win before was offered" if prev["arm"] == OFFERED else "the win before was held back")
    held_after = {name: (sum(1 for w in wins if before_held.get(w["win_id"]) == name and hit(w)), n)
                  for name, n in sorted(Counter(before_held.values()).items())}

    # What was lost. nothing_found and its two kin are the last check, so only wins that got that far are its base.
    lost: dict[str, Counter] = defaultdict(Counter)
    lost_by_day: Counter = Counter()
    for w in facts.wins:
        if not w["counted"] and not w["proof"]:
            lost[w["source"]][w["why_not"] or "no reason stored"] += 1
            lost_by_day[(_day(w["won_at"]), w["source"], w["why_not"] or "no reason stored")] += 1
    unread = ("nothing_found", "no_lookup", "lookup_failed")
    reached = sum(1 for w in facts.wins if w["counted"] or w["proof"] or w["why_not"] in unread)
    nothing = sum(1 for w in facts.wins if w["why_not"] == "nothing_found")

    refs = defaultdict(list)
    for t in facts.woke:
        if t["woke_ref"]:
            refs[t["woke_ref"]].append(t["thought_at"])
    twice = Counter()
    for ref, times in refs.items():
        times.sort()
        if any(b - a <= wo.DAY for a, b in zip(times, times[1:])):
            twice["an offer" if ref.startswith(wo.REF_PREFIX) else "another need"] += 1

    days: dict[str, Counter] = defaultdict(Counter)
    first_stop: dict[str, str] = {}
    woke_at = [(t["thought_at"], str(t["woke_ref"] or "").startswith(wo.REF_PREFIX)) for t in facts.woke]
    for t in facts.thoughts:
        if facts.started_at <= t["at"] <= facts.ended_at:
            days[_day(t["at"])]["thoughts"] += 1
    for at, by_offer in woke_at:
        if by_offer and facts.started_at <= at <= facts.ended_at:
            days[_day(at)]["woken_by_offer"] += 1
    for w in facts.wins:
        d = days[_day(w["won_at"])]
        d["wins"] += 1
        d["counted"] += bool(w["counted"])
        d["funded_offers"] += w["market_outcome"] == "funded"
        d["seen_late"] += w["why_not"] == "seen_late"
        if w["why_not"] == "prime_budget":
            d["kept_out_by_ceiling"] += 1
            first_stop.setdefault(_day(w["won_at"]), w["won_at"].strftime("%H:%MZ"))

    overlap = Counter()
    for w in offered:
        if w["market_outcome"] != "funded":
            continue
        for fam in {o["family"] for o in facts.other_wants
                    if o["opens"] <= w["won_at"] + WINDOW and (o["closes"] or o["opens"]) >= w["won_at"]}:
            overlap[fam] += 1

    per_thought = {}
    for arm in (OFFERED, HELD):
        ids = [w["win_id"] for w in wins if w["arm"] == arm]
        per_thought[arm] = (sum(moved[i] for i in ids), sum(thought_n[i] for i in ids))
    size = (q1["offered"][1], q1["held_back"][1])
    return {
        "could_see": {rise: chances(*size, rise) for rise in (0.0, 0.10, 0.20)} if all(size) else {},
        "could_see_measured": (chances(*size, 0.20, base) if all(size) and (base := q1["held_back"][0] / size[1]) <= 0.80 else {}),
        "acts": {"distinct": len(acts_seen), "in_windows": sum(moved.values()), "wins_with_one": sum(1 for n in moved.values() if n)},
        "one_prime": one_prime(facts), "answered_by": answered_by(facts), "unanswered": unanswered(facts),
        "test_id": facts.test_id, "started_at": facts.started_at, "ended_at": facts.ended_at, "counted": len(wins),
        "q1": q1, "q2": dict(q2), "decision": decision(q1["verdict"], q2["verdict"]), "grader": grader, "ungraded": dict(skipped),
        "without_letter": both_arms(wins, lambda w: chosen[w["win_id"]] > 0),
        "moves_per_thought": per_thought,
        "refused": {arm: sum(refused[w["win_id"]] for w in wins if w["arm"] == arm) for arm in (OFFERED, HELD)},
        "moved_or_refused": both_arms(wins, lambda w: hit(w) or refused[w["win_id"]] > 0),
        "woken_only": both_arms([w for w in wins if w["arm"] == HELD or woke_for.get(w["win_id"])], hit),
        "no_wake": dict(Counter(why_no_wake(w) for w in offered if not woke_for.get(w["win_id"]))),
        "market": dict(Counter(str(w["market_outcome"] or "never bid") for w in offered)),
        "since_offer": split(wins, since_offer, hit), "line": split(wins, line_said, hit),
        "by_source": split(wins, lambda w: w["source"], hit), "looked": split(wins, looked, hit),
        "held_after": held_after, "quiet": quiet_spells(facts),
        "lost": {s: dict(c) for s, c in sorted(lost.items())}, "lost_by_day": dict(sorted(lost_by_day.items())),
        "nothing_found": (nothing, reached),
        "woke_twice": dict(twice), "overlap": dict(overlap),
        "days": {d: dict(days[d], first_stop=first_stop.get(d)) for d in sorted(days)},
    }


# --- words -----------------------------------------------------------------------------------

def one_prime(facts: Facts) -> str:
    """Whether every counted win was read by the same Prime, in words. "Yes" only when every thought recorded what it could read."""
    if facts.known_changes:
        return (f"**No. Prime changed while the test ran, so this result mixes versions of Prime:** {' '.join(facts.known_changes)}"
                + (" " + _recorded(facts) if facts.reads_before is not None else ""))
    if facts.reads_before is None:
        return "**Not known: no thought of this test says what Prime could read. The result may mix two versions of Prime.**"
    return _recorded(facts)


def answered_by(facts: Facts) -> str:
    """The models behind Prime's routes. Not part of the guard: the pool may send a call to another model when one is busy."""
    if not facts.models:
        return "not known."
    said = "; ".join(f"{m['model'] or 'unnamed'}: {m['n']} calls, {m['opens']:%Y-%m-%d} to {m['closes']:%Y-%m-%d}" for m in facts.models)
    return said + (". **More than one model answered, so this result mixes them.**" if len(facts.models) > 1 else ".")


def unanswered(facts: Facts) -> str:
    """Prime's model calls that got no answer. They leave no thought, so an outage could look like Prime not waking."""
    if not facts.calls:
        return "not known: no call is stored."
    failed = [c["at"] for c in facts.calls if not c["answered"]]
    late = sum(1 for at in failed if not any(c["answered"] and at < c["at"] <= at + WINDOW for c in facts.calls))
    return f"{len(failed)} of {len(facts.calls)}; {late} of them had no answered call in the two hours after."


def _recorded(facts: Facts) -> str:
    out = ["Since recording began:"] if facts.known_changes else []
    if facts.unrecorded:
        early = sum(1 for w in counted(facts) if facts.reads_from is not None and w["won_at"] < facts.reads_from)
        out.append(f"**Not known for all of it: {facts.unrecorded} thoughts of this test did not record what they could read, so the result "
                   f"may mix two versions of Prime. Recording began {facts.reads_from:%Y-%m-%d %H:%MZ}; {early} counted wins are from before.**")
    if facts.changed_at is None:
        out.append(("The thoughts that did record it" if out else "Yes: all thoughts") + " had the same sections, moves, switches and limits. "
                   "The wording inside a section is not compared.")
        return " ".join(out)
    before, after = set(facts.reads_before), set(facts.reads_after or ())
    cut = sum(1 for w in facts.wins if w["why_not"] == "prime_changed")
    out.append(f"What Prime could read changed at {facts.changed_at:%Y-%m-%d %H:%MZ} (added: {', '.join(sorted(after - before)) or 'nothing'}; "
               f"removed: {', '.join(sorted(before - after)) or 'nothing'}). Nothing after that is in this result: counting stopped, and wins "
               f"whose two hours had not passed by then are left out: {cut}.")
    return " ".join(out)


def _share(k: int, n: int) -> str:
    return f"{k} of {n} ({k / n:.0%})" if n else "0 of 0"


def _points(r: Mapping[str, Any]) -> str:
    if not r["offered"][1] or not r["held_back"][1]:
        return "no difference: one half is empty"
    return f"{r['diff'] * 100:+.0f} points (95% interval {r['lo'] * 100:+.0f} to {r['hi'] * 100:+.0f})"


def _rows(table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return ["| | offered, then a move | held back, then a move | difference |", "|---|---|---|---|",
            *(f"| {name} | {_share(*r['offered'])} | {_share(*r['held_back'])} | {_points(r)} |" for name, r in table.items())]


def _counts(c: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))) or "none"


def render(r: Mapping[str, Any]) -> str:
    q1, q2 = r["q1"], r["q2"]
    nothing, reached = r["nothing_found"]
    d, lo, hi = newcombe(*q2["offered"], *q2["held_back"])
    match = {"offered": q2["offered"], "held_back": q2["held_back"], "diff": d, "lo": lo, "hi": hi}
    meaning = {"pass": "A wake leads to acts. That alone does not say the winner steered Orion.",
               "fail": "Offers do not raise the share by 20 points or more. A smaller effect was probably missed.",
               "unclear": "The test could not tell."}[q1["verdict"]]
    loud = (f"**WARNING: {nothing} of {reached} wins that reached the last check had no row saying what happened. That is over "
            f"{LOUD_SHARE:.0%}. The counted wins may not stand for the rest.**" if reached and nothing / reached > LOUD_SHARE
            else f"{nothing} of {reached} wins that reached the last check had no row saying what happened.")
    size = ("**This test was too small to count on: even if offers truly add 20 points, it would more often than not fail to say so.** "
            if r["could_see"].get(0.20, {}).get("pass", 0.0) < 0.5 else "")
    size += "What a test of this size gives, worked out from the wins counted and the share expected before the test (21%): " + ("; ".join(
        f"if offers add {rise * 100:.0f} points, pass {c['pass']:.0%}, unclear {c['unclear']:.0%}, fail {c['fail']:.0%}"
        for rise, c in r["could_see"].items()) or "nothing, one half is empty") + "."
    if at := r["could_see_measured"]:
        size += (f" With the held-back share this test really had ({_share(*q1['held_back'])}) instead of 21%, and 20 points added: pass "
                 f"{at['pass']:.0%}, unclear {at['unclear']:.0%}, fail {at['fail']:.0%}.")
    acts = r["acts"]
    out = [
        "# Does what wins Orion's attention change what Orion does?", "",
        f"**Decision: {r['decision']}**", "",
        f"Test {r['test_id']}, {r['started_at']:%Y-%m-%d %H:%MZ} to {r['ended_at']:%Y-%m-%d %H:%MZ}. Counted wins: {r['counted']}.", "",
        f"One version of Prime? {r['one_prime']}", "", f"Models that answered Prime, from the start of the test to its end: {r['answered_by']}", "",
        f"Calls to Prime's model that got no answer, over the same time: {r['unanswered']}", "",
        size, "",
        f"## Question 1: does being offered the winner make Orion act? {q1['verdict'].upper()}", "",
        f"- Offered: {_share(*q1['offered'])} were followed by a move within 2 hours.",
        f"- Held back: {_share(*q1['held_back'])}.",
        f"- Difference: {_points(q1)}.", f"- {meaning}",
        f"- The moves behind this: {acts['distinct']} different moves, after {acts['wins_with_one']} wins. Counted wins are at least 2 hours "
        f"apart, so no move can serve two of them (times a move fell in a window: {acts['in_windows']}). The interval treats each win as "
        "its own trial. Wins on the same busy or quiet day are not fully independent, and the coin does not remove that.", "",
        f"## Question 2: is the act about the winner? {q2['verdict'].upper()}", "",
        f"- {q2['why'][:1].upper()}{q2['why'][1:]}.", f"- Guessing gets {CHANCE:.0%}. Right answers after offers: {_share(*q2['offered'])}; "
        f"with the offer's own words removed: {_share(*q2['offered_no_echo'])}.",
        f"- The check on held-back wins: {_share(*q2['held_back'])}; with shared words removed: {_share(*q2['held_back_no_echo'])}.",
        *([f"- Right answers after offers minus after held-back wins: {_points(match)}. "
           f"Held-back moves where Prime's attention line had named the win: {_share(*q2['held_by_line']['named'])}; where it had not: "
           f"{_share(*q2['held_by_line']['not_named'])}. If only the first is high, Prime probably acts on winners without an offer. This decides "
           "nothing."] if q2.get("held_by_line") else []),
        f"- That check is weak. If the grader were really right 40% of the time for some other reason, it would notice in only "
        f"{chance_noticed(q2['held_back'][1], 0.40):.0%} of tests with this many held-back moves. A check that found nothing is not proof.",
        f"- Grader: {r['grader']}. Moves not graded: {_counts(r['ungraded'])}.", "",
        "## What this compares", "",
        "- One line more on Prime's list, which wakes Prime and says what happened, on top of everything else, against everything "
        "else. Both halves keep the one line Prime's frame already has from the attention schema.",
        "- The result is about the sources that were counted, not about attention in general.",
        "- Orion read the test's rules during the review of PR #5222, so the test did not start from \"never looked\".",
        "- The blind is partial. Orion can work out most held-back wins. If they acted on those, the test leans to \"no effect\". "
        "If they acted on offers because they are tested, it leans to \"effect\".", "",
        "## Beside the main number (none of this decides anything)", "",
        f"- Without the daily letter, which a clock opens: offered {_share(*r['without_letter']['offered'])}, held back "
        f"{_share(*r['without_letter']['held_back'])}, {_points(r['without_letter'])}.",
        f"- Moves per thought: offered {r['moves_per_thought'][OFFERED][0]} in {r['moves_per_thought'][OFFERED][1]} thoughts, held "
        f"back {r['moves_per_thought'][HELD][0]} in {r['moves_per_thought'][HELD][1]}. An offer adds a thought, so question 1 can "
        "rise from that alone.",
        f"- Moves tried and refused: {r['refused'][OFFERED]} after offers, {r['refused'][HELD]} after held-back wins. Sent or refused: "
        f"{_points(r['moved_or_refused'])}.",
        f"- Only offers that woke a thought, against all held-back wins: {_points(r['woken_only'])}. What stops a wake may also "
        "change how much Prime acts.",
        f"- Offers that woke no thought: {_counts(r['no_wake'])}.", f"- The market's answers: {_counts(r['market'])}.",
        "- Held-back wins followed by a move, by the win before: "
        + ("; ".join(f"{k}: {_share(*v)}" for k, v in r["held_after"].items()) or "none") + ".",
        f"- Offers open at the same time as another funded want: {_counts(r['overlap'])}.",
        f"- The same thing woke Prime twice within 24 hours: {_counts(r['woke_twice'])}.", "",
        "### By source", "", *_rows(r["by_source"]), "", "### By time since the last offered win", "", *_rows(r["since_offer"]), "",
        "### By what Prime's attention line said", "", *_rows(r["line"]), "",
        "### By whether Orion's steps show a read of a table of the test", "",
        "From 24 hours before the win until its window closed. This is a rough sign. The record of Orion's turns keeps only the first "
        "words of a command, so many reads do not show, and a query quoted in a code review looks like a read.", "", *_rows(r["looked"]), "",
        "## What was lost", "", loud, "",
        "- Not counted, by source: " + ("; ".join(f"{s} ({_counts(c)})" for s, c in r["lost"].items()) or "none") + ".",
        "- `seen_late` means the reader was down. It is not a silence of the contest.", "",
        "### Sources that went quiet for a day", "",
        *([f"- {q['source']}: from {q['from']:%Y-%m-%d %H:%MZ} for {q['hours']:.0f} h, after thought {q['thought']}; wins lost: "
           f"{q['wins_lost']}" for q in r["quiet"]] or ["- none"]), "",
        "## Each day", "",
        "| day | Prime thoughts | woken by an offer | funded offers | wins | counted | seen late | kept out at 20 thoughts | first at |",
        "|---|---|---|---|---|---|---|---|---|",
        *(f"| {d} | {c.get('thoughts', 0)} | {c.get('woken_by_offer', 0)} | {c.get('funded_offers', 0)} | {c.get('wins', 0)} | "
          f"{c.get('counted', 0)} | {c.get('seen_late', 0)} | {c.get('kept_out_by_ceiling', 0)} | {c.get('first_stop') or '-'} |"
          for d, c in r["days"].items()), "",
        "### Wins not counted, by day, source and reason", "", "| day | source | reason | wins |", "|---|---|---|---|",
        *(f"| {d} | {s} | {why} | {n} |" for (d, s, why), n in r["lost_by_day"].items()), ""]
    return "\n".join(out)
