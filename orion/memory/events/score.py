"""Score built graphs against the graphs Juniper corrected (spec "The test", "Passing").

Pure functions. Nothing here calls a model, and nothing public here carries story text.

How the rows are read, where the spec leaves room. Each choice is the stricter one:

* **Blended**: a built event (with the small events inside it) that holds details of two different corrected
  events. One stray detail is enough. A corrected small event and its larger event are not "different".
* **Details in the right event** is worked out twice: over every detail, and over only the details that
  belong to an event. The lower one counts, so answering "no event" to everything cannot pass.
* **Links that are correct** is worked out twice: over all five kinds, and without ``part_of``, which there
  are many of and which the row above already covers. The lower one counts.
* **Nothing to divide by is never 100%.** No links drawn, or no causes in the corrected stories, fails the row.
* **An event in a story that has none** fails the test. In the other stories, a detail she left out of every event and
  the builder put in one is counted and reported, and so is a wrong time. Neither decides anything (issue #5796).
* **An event from another story** is offered to every chat. Joining one is a blend, and so is
  a sentence that rests on a link of one, and a cause or a meaning drawn to one (Juniper, 2026-12-23). Any other link to one
  is a wrong link.
* **A failed build fails the test.** It is not left out of the average.
* **Worst of three**: any run of one story could have gone with any run of another. A share is the lowest total over
  every such choice. Taking each story's own lowest share is not enough: a run that drew few links would hide a larger bad one.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

from orion.memory.episode import validate
from orion.memory.episode.validate import DEFAULT_TZ, fold_text
from orion.memory.events import checks
from orion.memory.events.checks import (
    PRONOUN_BASES,
    basis_label,
    grounding_text,
    her_words,
    link_id_for,
    pronoun_basis,
    quote_in_turn,
    text_problem,
    words_in_her_messages,
)
from orion.person_model import person
from orion.schemas import memory_event as contracts
from orion.schemas.memory_event import (
    EVENT_PREFIX,
    EventGraphV1,
    EventLinkV1,
    MemoryEventV1,
    StoryInputV1,
    is_event,
)

RUNS_PER_STORY = 3
NEED_PLACED = 0.85
NEED_LINKS = 0.90
NEED_LED_TO = 0.90
NEED_FOUND = 0.60
FOUND_RELATIONS = ("led_to", "meant")

Verdict = Literal["PASS", "FAIL", "NEEDS_JUDGEMENT"]
# The questions only a person can answer. True means "this is a problem".
JudgementKind = Literal["quote_does_not_say_it", "unlabelled_cause", "wrong_name_or_pronoun"]


@dataclass(frozen=True)
class JudgementItem:
    """One thing to judge. The key is made from its content, so the same sentence in three runs is asked once."""

    key: str
    kind: JudgementKind
    text: str
    context: str = ""
    link_id: Optional[str] = None   # the built link a quote question is about


def scorer_sha() -> str:
    """The code that decides a result. A run records it, so a score made by changed code says so."""
    digest = hashlib.sha256()
    for path in (Path(__file__), *(Path(m.__file__) for m in (checks, contracts, validate, person))):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _key(story_id: str, kind: str, *parts: str) -> str:
    return hashlib.sha256("|".join([story_id, kind, *parts]).encode("utf-8")).hexdigest()[:24]


# --- matching events ---------------------------------------------------------------------------


def _groups(graph: EventGraphV1) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {e.event_id: set() for e in graph.events}
    for detail, event in graph.event_of().items():
        out[event].add(detail)
    return out


def match_events(built: EventGraphV1, gold: EventGraphV1) -> dict[str, str]:
    """built event id -> corrected event id, one to one, sharing the most details in total. An event that
    only holds small events is matched by the details inside them."""
    b = {e: d or built.members(e) for e, d in _groups(built).items()}
    g = {e: d or gold.members(e) for e, d in _groups(gold).items()}
    left, right = sorted(e for e in b if b[e]), sorted(e for e in g if g[e])
    flip = len(right) > len(left)
    rows, cols = (right, left) if flip else (left, right)
    overlap = [[len((g[r] & b[c]) if flip else (b[r] & g[c])) for c in cols] for r in rows]
    if len(cols) > 16:
        raise ValueError("too many events to match in one story")

    @lru_cache(maxsize=None)
    def best(i: int, used: int) -> tuple[int, tuple[tuple[int, int], ...]]:
        if i == len(rows):
            return 0, ()
        top = best(i + 1, used)
        for j in range(len(cols)):
            if overlap[i][j] and not used & (1 << j):
                rest, pairs = best(i + 1, used | (1 << j))
                if rest + overlap[i][j] > top[0]:
                    top = rest + overlap[i][j], ((i, j), *pairs)
        return top

    pairs = [(rows[i], cols[j]) for i, j in best(0, 0)[1]]
    return {c: r for r, c in pairs} if flip else dict(pairs)


# --- one run -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rate:
    good: int = 0
    of: int = 0

    @property
    def value(self) -> Optional[float]:
        return self.good / self.of if self.of else None

    def __add__(self, other: "Rate") -> "Rate":
        return Rate(self.good + other.good, self.of + other.of)


# Rows that count mistakes, and rows that are a share.
COUNT_ROWS = ("blended_events", "events_in_a_story_with_none", "quotes_not_in_chat", "wrong_names_or_pronouns", "inferred_as_hers_or_unlabelled_cause")
RATE_ROWS = ("placed_all", "placed_in_events", "links_all", "links_without_part_of", "led_to", "found")


@dataclass
class RunScore:
    failed: bool
    counts: dict[str, int]
    rates: dict[str, Rate]
    to_judge: list[JudgementItem] = field(default_factory=list)   # not judged yet
    info: dict[str, int] = field(default_factory=dict)


def placement(built: EventGraphV1, gold: EventGraphV1, details: Sequence[str]) -> tuple[Rate, Rate]:
    """(over every detail, over the details that belong to an event). A detail the build never answered for
    is wrong even when "none" was the right answer."""
    match = match_events(built, gold)
    b, g = built.event_of(), gold.event_of()
    none = set(built.not_in_event)
    right = {d for d in details if (d in b and match.get(b[d]) == g.get(d) is not None) or (d not in g and d in none)}
    return Rate(len(right), len(details)), Rate(len(right & set(g)), len(g))


def blended(built: EventGraphV1, gold: EventGraphV1) -> int:
    roots: dict[str, set[str]] = {}
    gold_root = gold.root_of()
    for detail, root in built.root_of().items():
        if detail in gold_root:
            roots.setdefault(root, set()).add(gold_root[detail])
    return sum(1 for r in roots.values() if len(r) > 1)


def _mapped(link: EventLinkV1, match: Mapping[str, str]) -> Optional[str]:
    """The link's id as it would be in the corrected graph, or None when an end has no counterpart."""
    ends = {}
    for end in ("from_ref", "to_ref"):
        ref = getattr(link, end)
        ends[end] = match.get(ref) if is_event(ref) else ref
        if ends[end] is None:
            return None
    return link_id_for({**link.model_dump(), **ends})


def _content_ids(graph: EventGraphV1) -> dict[str, EventLinkV1]:
    return {link_id_for(k.model_dump()): k for k in graph.links}


def judgement_items(story: StoryInputV1, built: EventGraphV1, gold: EventGraphV1) -> list[JudgementItem]:
    """What a person must look at in one built graph. A link that matches one Juniper drew, with the same
    quote, is already judged by her drawing it."""
    match = match_events(built, gold)
    right = _content_ids(gold)
    words = {d.ref: d.statement for d in story.details} | {t.ref: t.name for t in story.things} | {
        e.event_id: e.title for e in built.events}
    link = {k.link_id: k for k in built.links}
    items: dict[str, JudgementItem] = {}
    for k in built.links:
        if k.basis != "juniper_words":
            continue
        twin = right.get(_mapped(k, match) or "")
        if twin is not None and twin.basis == "juniper_words" and fold_text(twin.quote or "") == fold_text(k.quote or ""):
            continue
        says = basis_label(k.model_copy(update={"basis": "orion_reading"}), words.__getitem__).split(": ", 1)[1]
        key = _key(story.story_id, "quote_does_not_say_it", says, k.quote or "")
        items[key] = JudgementItem(key, "quote_does_not_say_it", k.quote or "", says, k.link_id)
    for e in built.events:
        lines = [(e.title, sorted(built.members(e.event_id)), [])] + [(s.text, s.cites, s.links) for s in e.account]
        for text, cites, rests_on in lines:
            # A cause she stated makes the same sentence honest, so what it rests on is part of the question.
            context = "\n".join([*(words[c] for c in cites), *(basis_label(link[x], words.__getitem__) for x in rests_on)])
            for kind in ("unlabelled_cause", "wrong_name_or_pronoun"):
                key = _key(story.story_id, kind, e.title, text, context)
                items[key] = JudgementItem(key, kind, text, context)
    return list(items.values())


def score_run(story: StoryInputV1, built: EventGraphV1, gold: EventGraphV1, *, failed: bool = False,
              judgements: Mapping[str, bool] = {}, tz_name: str = DEFAULT_TZ, outside_offered: int = 0, fewest_offered: int = 0, outside_joined: int = 0,
              outside_cited: int = 0, outside_linked: Mapping[str, int] = {}) -> RunScore:
    """``judgements`` maps an item key to True when a person said it is a problem. ``outside_*`` count what the build
    joined or linked to events of other stories, which are no longer in ``built``."""
    details = [d.ref for d in story.details]
    turn = {t.turn_id: t for t in story.turns}
    match = match_events(built, gold)
    right = _content_ids(gold)
    items = judgement_items(story, built, gold)
    wrong = [i for i in items if judgements.get(i.key)]
    problem = Counter(i.kind for i in wrong)
    misread = {i.link_id for i in wrong if i.link_id}

    bad_quotes = shown_as_hers = 0
    correct: dict[str, Rate] = {}
    hit: set[str] = set()
    for k in built.links:
        if k.quote is not None:
            source = turn.get(k.turn_id or "")
            in_chat = source is not None and quote_in_turn(k.quote, source)
            bad_quotes += not in_chat
            # In the chat, but said by Orion: that is an inference wearing her name.
            shown_as_hers += in_chat and k.basis == "juniper_words" and not her_words(k.quote, source)
        bad_quotes += bool(k.time_quote) and not words_in_her_messages(k.time_quote, story.turns)
        there = _mapped(k, match)
        twin = right.get(there or "")
        if twin is not None:
            hit.add(there)   # found, whatever is wrong with its quote: the other rows count that
            shown_as_hers += k.basis == "juniper_words" and twin.basis == "orion_reading"
        good = twin is not None and k.link_id not in misread
        correct[k.relation] = correct.get(k.relation, Rate()) + Rate(int(good), 1)

    false_causes = sum(outside_linked.get(relation, 0) for relation in FOUND_RELATIONS)   # one is enough to fail
    for relation, n in outside_linked.items():
        correct[relation] = correct.get(relation, Rate()) + Rate(0, n)

    grounding = grounding_text(story.turns, tz_name)
    code_wrong = 0
    pronouns: Counter = Counter()
    for e in built.events:
        for text in (e.title, *(s.text for s in e.account)):
            why = text_problem(text, story.things, story.turns, grounding)
            pronouns[pronoun_basis(text, story.things)] += 1
            code_wrong += why in ("unknown_name", "wrong_pronoun")
            bad_quotes += why == "quoted_words_not_hers"
        by_id = {k.link_id: k for k in built.links}
        for s in e.account:
            guesses = [by_id[x] for x in s.links if by_id[x].basis == "orion_reading"]
            about_her = any(k.relation == "meant" and k.held_by == story.juniper.ref for k in guesses)
            shown_as_hers += about_her or bool(guesses and not fold_text(s.text).startswith("i think"))

    placed_all, placed_events = placement(built, gold, details)
    total = sum(correct.values(), Rate())
    wanted = {i for i, k in right.items() if k.relation in FOUND_RELATIONS}
    gold_time = {k.from_ref: k for k in gold.links if k.relation == "part_of"}
    return RunScore(
        failed=failed,
        counts={"blended_events": blended(built, gold) + outside_joined + outside_cited + false_causes, "events_in_a_story_with_none": 0 if gold.events else len(built.events),
                "quotes_not_in_chat": bad_quotes,
                "wrong_names_or_pronouns": code_wrong + problem["wrong_name_or_pronoun"],
                "inferred_as_hers_or_unlabelled_cause":
                    shown_as_hers + problem["quote_does_not_say_it"] + problem["unlabelled_cause"]},
        rates={"placed_all": placed_all, "placed_in_events": placed_events, "links_all": total,
               "links_without_part_of": sum((r for rel, r in correct.items() if rel != "part_of"), Rate()),
               "led_to": correct.get("led_to", Rate()), "found": Rate(len(wanted & hit), len(wanted))},
        to_judge=[i for i in items if i.key not in judgements],
        # Reported, never part of the verdict: Juniper decided so for times and left-out details (issue #5796).
        info={"outside_events_offered": outside_offered, "fewest_offered_to_a_chat": fewest_offered, "links_to_another_story": sum(outside_linked.values()), "outside_events_joined": outside_joined, "sentences_from_another_story": outside_cited, "left_out_details_kept": len(set(built.event_of()) & set(gold.not_in_event)), "times_that_differ": sum(
            1 for k in built.links if k.relation == "part_of" and k.happened_at and k.from_ref in gold_time
            and gold_time[k.from_ref].happened_at != k.happened_at), **{f"pronouns_{b}": pronouns[b] for b in PRONOUN_BASES}})


def recount_outside(before: EventGraphV1, details: Mapping[str, Sequence[str]], link_ids: Sequence[str]) -> tuple[int, int, int]:
    """(events of other stories joined, sentences that rest on one, other links to one), from the graph as it was before
    those events were taken out. The builder's code counts them too. Two counts that disagree mean a fault in the test."""
    joined = {k.to_ref for k in before.links if k.relation == "part_of" and k.to_ref in details}
    theirs = (set(details) | {d for refs in details.values() for d in refs}) - joined   # a link to a joined one is part of the join
    drawn = {k.link_id for k in before.links if {k.from_ref, k.to_ref} & theirs} - set(link_ids)
    cited = sum(bool(set(s.links) & (drawn | set(link_ids))) for e in before.events if e.event_id not in details for s in e.account)
    return len(joined), cited, len(drawn)


def baseline_graph(story: StoryInputV1) -> EventGraphV1:
    """"One conversation = one event": what the builder has to beat."""
    events, links = [], []
    for c in story.conversations:
        ref = f"{EVENT_PREFIX}baseline-{c.conversation_id}"
        events.append(MemoryEventV1(event_id=ref, title=c.conversation_id))
        links.extend(EventLinkV1(link_id=f"{ref}|{d.ref}", from_ref=d.ref, relation="part_of", to_ref=ref,
                                 basis="orion_reading") for d in c.details)
    return EventGraphV1(events=events, links=links)


# --- the verdict ---------------------------------------------------------------------------------


@dataclass
class StoryRuns:
    story: StoryInputV1
    gold: EventGraphV1
    runs: list[RunScore]


def _worst(runs_of: Sequence[Sequence[Rate]]) -> Rate:
    """The lowest total over every choice of one run per story. A choice with nothing to divide by is passed
    over; the rows for what was found and placed are where doing nothing shows."""
    totals = {sum(choice, Rate()) for choice in product(*(set(runs) for runs in runs_of))}
    return min((t for t in totals if t.of), key=lambda t: (t.value, -t.of), default=Rate())


def _one_story(n: int, s: StoryRuns) -> dict[str, Any]:
    """Where a failure came from: one story's worst counts and shares, under a number and nothing else."""
    worst = {row: _worst([[r.rates[row] for r in s.runs]]) for row in RATE_ROWS}
    return {"story": n, "outside_events_offered": sum(r.info.get("outside_events_offered", 0) for r in s.runs),   # 0: it had nothing to refuse
            "links_to_another_story": max(r.info.get("links_to_another_story", 0) for r in s.runs),
            "builds_that_failed": sum(r.failed for r in s.runs), **{row: max(r.counts[row] for r in s.runs) for row in COUNT_ROWS},
            "shares": {k: {"good": r.good, "of": r.of} for k, r in worst.items()}}


def verdict(stories: Sequence[StoryRuns], *, runs_needed: int = RUNS_PER_STORY,
            stories_needed: Optional[int] = None) -> dict[str, Any]:
    """The whole test as totals only: no story text, no story ids."""
    if stories_needed is not None and len(stories) != stories_needed:
        raise ValueError(f"a verdict needs exactly {stories_needed} stories")
    if not stories or any(len(s.runs) != runs_needed for s in stories):
        raise ValueError(f"every story needs exactly {runs_needed} runs before there is a verdict")
    counts = {row: sum(max(r.counts[row] for r in s.runs) for s in stories) for row in COUNT_ROWS}
    rates = {row: _worst([[r.rates[row] for r in s.runs] for s in stories]) for row in RATE_ROWS}
    base = sum((placement(baseline_graph(s.story), s.gold, [d.ref for d in s.story.details])[0] for s in stories), Rate())
    failed_builds = sum(sum(r.failed for r in s.runs) for s in stories)
    # The same sentence can come back in all three runs. She judges it once, so it is counted once.
    waiting = len({i.key for s in stories for r in s.runs for i in r.to_judge})

    def low(*names: str) -> Optional[float]:
        values = [rates[n].value for n in names]
        return None if None in values else min(values)

    rows: list[dict[str, Any]] = [{"check": "builds_that_failed", "got": failed_builds, "need": 0, "ok": failed_builds == 0}]
    rows += [{"check": row, "got": counts[row], "need": 0, "ok": counts[row] == 0} for row in COUNT_ROWS]
    # What the zero stands on. A zero with nothing offered would only mean that nothing was tried.
    next(r for r in rows if r["check"] == "blended_events").update(
        events_offered=sum(r.info.get("outside_events_offered", 0) for s in stories for r in s.runs),
        fewest_offered_to_a_chat=min(r.info.get("fewest_offered_to_a_chat", 0) for s in stories for r in s.runs))
    for name, got, need in (
        ("details_in_right_event", low("placed_all", "placed_in_events"), NEED_PLACED),
        ("links_correct", low("links_all", "links_without_part_of"), NEED_LINKS),
        ("led_to_correct", low("led_to"), NEED_LED_TO),
        ("causes_and_meanings_found", low("found"), NEED_FOUND),
    ):
        rows.append({"check": name, "got": None if got is None else round(got, 4), "need": need,
                     "ok": got is not None and got >= need, **({"why": "nothing to divide by"} if got is None else {})})
    placed = rates["placed_all"].value
    rows.append({"check": "beats_one_conversation_one_event", "got": None if placed is None else round(placed, 4),
                 "need": f"above {round(base.value or 0.0, 4)}", "ok": placed is not None and placed > (base.value or 0.0)})
    result: Verdict = "FAIL" if not all(r["ok"] for r in rows) else "NEEDS_JUDGEMENT" if waiting else "PASS"
    return {"verdict": result, "stories": len(stories), "runs_each": runs_needed, "waiting_for_a_person": waiting, "rows": rows,
            "shares": {k: {"good": r.good, "of": r.of} for k, r in rates.items()},
            "by_story": [_one_story(n, s) for n, s in enumerate(stories, start=1)],
            # Titles and account sentences over every run, by what decided their pronouns.
            "pronouns_decided_by": {b: sum(r.info.get(f"pronouns_{b}", 0) for s in stories for r in s.runs) for b in PRONOUN_BASES},
            **{f"{name}_worst": sum(max(r.info.get(name, 0) for r in s.runs) for s in stories)
               for name in ("times_that_differ", "left_out_details_kept", "outside_events_joined", "sentences_from_another_story", "links_to_another_story")}}


def grouping_difference(blank: Mapping[str, Optional[str]], corrected: EventGraphV1) -> dict[str, Any]:
    """How far Juniper's grouping made before any draft is from her corrected one: of all pairs of details,
    the share that is together in one and apart in the other. ``blank`` maps a detail to a group name or None."""
    root = corrected.root_of()
    refs = sorted(blank)
    pairs = [(a, b) for i, a in enumerate(refs) for b in refs[i + 1:]]
    differ = sum(1 for a, b in pairs if (blank[a] is not None and blank[a] == blank[b])
                 != (a in root and root.get(a) == root.get(b)))
    in_or_out = sum(1 for r in refs if (blank[r] is None) != (r not in root))
    share = max(differ / len(pairs) if pairs else 0.0, in_or_out / len(refs) if refs else 0.0)
    return {"pairs": len(pairs), "pairs_that_differ": differ, "details": len(refs), "in_or_out_differs": in_or_out,
            "share": round(share, 4), "drafts_may_be_steering": share > round(1 - NEED_PLACED, 4)}


def cause_difference(groups: Mapping[str, Optional[str]], causes: Sequence[tuple[str, str, str]], corrected: EventGraphV1,
                     draft: EventGraphV1) -> dict[str, int]:
    """The causes and meanings she wrote down before any draft, as (from, relation, to), against her corrected version.
    One that is only there after the draft, and that the draft had, may be the draft's idea and not hers. Two ends are
    the same when they share a detail, because she may name an event first and one of its details later."""
    group = {name: {d for d, g in groups.items() if g == name} for name in groups.values() if name}
    first = [(relation, group.get(a, {a}), group.get(b, {b})) for a, relation, b in causes]

    def drawn(graph: EventGraphV1) -> list[tuple[str, set[str], set[str]]]:
        return [(k.relation, *(graph.members(r) if is_event(r) else {r} for r in (k.from_ref, k.to_ref)))
                for k in graph.links if k.relation in FOUND_RELATIONS]

    def among(one: tuple[str, set[str], set[str]], many: Sequence[tuple[str, set[str], set[str]]]) -> bool:
        return any(one[0] == x[0] and one[1] & x[1] and one[2] & x[2] for x in many)

    def exactly(one: tuple[str, set[str], set[str]], many: Sequence[tuple[str, set[str], set[str]]]) -> bool:
        return one in many

    after, theirs = drawn(corrected), drawn(draft)
    late = [k for k in after if not among(k, first)]
    return {"causes_before_the_draft": len(first), "causes_in_her_version": len(after), "causes_kept": sum(among(k, after) for k in first),
            "kept_only_by_a_shared_detail": sum(among(k, after) and not exactly(k, after) for k in first),
            "causes_only_after_the_draft": len(late), "of_those_in_the_draft": sum(among(k, theirs) for k in late)}


def draft_difference(drafts: Sequence[tuple[EventGraphV1, EventGraphV1]]) -> dict[str, int]:
    """What Juniper changed in the drafts she was given, as totals: (draft, corrected) pairs. Few links added
    can mean good drafts, or drafts she leaned on. The report shows it, and it decides nothing."""
    out = Counter(drafts=len(drafts), links_drafted=0, links_kept=0, links_she_added=0, details_moved=0)
    for draft, gold in drafts:
        match = match_events(draft, gold)
        hers = {i for i, k in _content_ids(gold).items() if k.relation != "part_of"}
        drawn = [_mapped(k, match) for k in draft.links if k.relation != "part_of"]
        kept = {i for i in drawn if i in hers}
        before, after = draft.event_of(), gold.event_of()
        out.update(links_drafted=len(drawn), links_kept=len(kept), links_she_added=len(hers - kept),
                   details_moved=sum(1 for x in {*before, *after} if (
                       match.get(before[x], "an event she does not have") if x in before else None) != after.get(x)))
    return dict(out)
