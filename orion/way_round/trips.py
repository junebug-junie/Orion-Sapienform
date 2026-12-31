"""The trips of The way round (Join 6): what came back to Orion, where it went, what they answered, what changed, and where it stopped.

Pure: rows in, trips out. ``dig round`` and Hub's card "What came back" (services/orion-hub/scripts/way_round_routes.py) both use this file, so
Orion and Juniper read the same page. Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, "Shown".

Each caller reads twice: ``first_reads()`` gives ``trips()`` the trips to tell, and ``second_reads()`` asks only for what those need. A read that
failed is named in ``unread``, and nothing that rests on it is claimed.

What is left out on purpose:

* No score and no totals. A trip that stopped is not a failure: "keep" and "not sure" are whole answers.
* "Was it worth doing" (``act:``): Orion keeps those answers off every page. Such a trip says only that it was asked. The answer, the reason, how
  often it was asked and which act it was are not even selected.
* Which half of a comparison anything was in. A seat names its reader and the time, never the run. No arm, no shuffle mark and no
  ``with_picture`` is selected.
* The words of an article: Orion's own login does not open them, so this page does not have them either."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.curiosity.finding_bet import FACULTY
from orion.curiosity.mind_change import CHANGE_KINDS, change_text
from orion.curiosity.returned_bets import MIN_STATED_P
from orion.expecting.misses import expected
from orion.expecting.score import THIN_USUAL_N
from orion.mind_answer import from_miss_answer, together
from orion.schemas.mind_answer import SHOWN_MAX
from orion.schemas.orion_pursuit import LIVE_STATES

WINDOW = timedelta(days=30)
TRIPS_MAX = 20
READ_DAYS = 45  # an answer comes up to two weeks after the thing it is about
ROWS_MAX = 500
DENVER = ZoneInfo("America/Denver")

GUESS, BET, ARTICLE, ACT = "mind_expectation", "curiosity_finding_bet", "reading_resonance", "act"
CLAIM = "understanding_claim"
_SINCE = f"now() - interval '{READ_DAYS} days'"


def _sql(select: str) -> str:
    """Each row as one JSON text, so psql and asyncpg give the same values."""
    return f"SELECT to_jsonb(q)::text AS row FROM ({select.strip()}) q"


# The guesses that count and did worse than the usual rate, as orion/expecting/misses.py brings them back.
GUESSES_SQL = _sql(f"""
SELECT e.expectation_id, e.root_claim_ids, e.item_text, e.word, e.why, r.result, r.settled_at
FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id)
WHERE e.with_picture AND r.weight < 0 AND e.usual_n >= {THIN_USUAL_N} AND r.settled_at > {_SINCE}
ORDER BY r.settled_at DESC LIMIT {ROWS_MAX}""")
# The lost bets that come back (orion/curiosity/returned_bets.py): one that Orion half expected to lose does not.
BETS_SQL = _sql(f"""
SELECT b.run_id, b.prior_ids, b.why, b.expected_op, b.expected_a, b.expected_b, s.observed, s.settled_at
FROM curiosity_finding_bet b JOIN prediction_turn_self_bet s ON s.bet_id = '{FACULTY}:' || b.run_id
WHERE s.status = 'not_happened' AND b.stated_p > {MIN_STATED_P} AND s.settled_at > {_SINCE}
ORDER BY s.settled_at DESC LIMIT {ROWS_MAX}""")
ARTICLES_SQL = _sql(f"""
SELECT r.result_json->>'resonance_id' AS resonance_id, r.result_json->'judgment'->>'strained_prior_id' AS prior_id, r.completed_at
FROM reading_resonance r
WHERE r.completed_at > {_SINCE} AND r.result_json->'check'->>'accepted' = 'true' AND r.result_json->'judgment'->>'bears_on_prior' = 'strains'
  AND r.result_json->'judgment'->>'decision' <> 'none' AND coalesce(r.result_json->'judgment'->>'strained_prior_id', '') <> ''
ORDER BY r.completed_at DESC LIMIT {ROWS_MAX}""")
# The same rows through the view Orion's login has. The run of a comparison is named after it: 'resonance-<id>'.
ARTICLES_FOR_ORION_SQL = _sql(f"""
SELECT substr(r.run_id, length('resonance-') + 1) AS resonance_id, r.strained_prior_id AS prior_id, r.completed_at
FROM orion_scope.reading_comparison r
WHERE r.completed_at > {_SINCE} AND r.accepted AND r.bears_on_prior = 'strains' AND r.decision <> 'none' AND coalesce(r.strained_prior_id, '') <> ''
ORDER BY r.completed_at DESC LIMIT {ROWS_MAX}""")
# Named kinds only: a kind that is added later stays out until somebody decides what may be shown of it.
ANSWERS_SQL = _sql(f"""
SELECT answer_id, source_ref, about_ref, run_id, shown_count, answer, reason, pursue, pursuit_id, pursue_refused, answered_at
FROM mind_answer
WHERE answered_at > {_SINCE} AND split_part(source_ref, ':', 1) IN ('{GUESS}', '{BET}', '{ARTICLE}')
ORDER BY answered_at DESC LIMIT {ROWS_MAX}""")
MISS_ANSWERS_SQL = _sql(f"""
SELECT expectation_id, root_claim_id, run_id, shown_count, answer, reason, new_claim_id, answered_at
FROM understanding_miss_answer WHERE answered_at > {_SINCE} ORDER BY answered_at DESC LIMIT {ROWS_MAX}""")
# The first asking of an act, and no sign that it was asked again: a second asking would say that the first got no answer.
ASKED_ACTS_SQL = _sql(f"""
SELECT source_ref, min(answered_at) AS asked_at
FROM mind_answer WHERE source_ref LIKE '{ACT}:%' GROUP BY source_ref HAVING min(answered_at) > {_SINCE} ORDER BY 2 DESC LIMIT {ROWS_MAX}""")

SOURCES = ("guesses", "bets", "articles", "asked_acts")
ANSWERS = ("answers", "miss_answers")
PARTS = {
    "guesses": "wrong guesses", "bets": "lost bets", "articles": "articles that went against a belief", "asked_acts": "questions about past acts",
    "answers": "answers", "miss_answers": "answers to wrong guesses", "beliefs": "the words of beliefs", "claims": "the words of claims",
    "changes": "changes of mind", "pursuits": "pursuits", "seats": "seats in the now",
}
READERS = {"understanding": "The standing picture", "prime": "Prime", "prime_catchup": "Prime's catch-up", "day_letter": "The daily letter"}
ANSWER_WORDS = {"keep": "Keep.", "change": "Change.", "let_go": "Let go.", "not_sure": "Not sure yet."}
STATE_WORDS = {"open": "going on", "waiting": "waiting", "paused": "resting", "starved": "resting", "finished": "finished", "let_go": "let go",
               "stopped": "stopped"}
NOT_READ = "This could not be read just now."

Rows = Mapping[str, Sequence[Mapping[str, Any]]]


def first_reads(*, for_orion: bool = False) -> dict[str, str]:
    return {"guesses": GUESSES_SQL, "bets": BETS_SQL, "articles": ARTICLES_FOR_ORION_SQL if for_orion else ARTICLES_SQL, "asked_acts": ASKED_ACTS_SQL,
            "answers": ANSWERS_SQL, "miss_answers": MISS_ANSWERS_SQL}


def parsed(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    # Not strict: psql's reader turns a rare line break inside Orion's words (U+2028) into a real one.
    return [json.loads(r["row"], strict=False) for r in rows]


@dataclass
class Trip:
    """One thing that came back, and one thing it is about. ``row``: None when only the answer to it was found."""

    source_ref: str
    about_ref: Optional[str]
    came_at: datetime
    row: Optional[Mapping[str, Any]] = None
    answers: list[dict[str, Any]] = field(default_factory=list)  # every showing, oldest first

    @property
    def kind(self) -> str:
        return self.source_ref.partition(":")[0]

    @property
    def at(self) -> datetime:
        return max([self.came_at, *(a["answered_at"] for a in self.answers)])

    @property
    def event_id(self) -> Optional[str]:
        """Its row in Orion's timeline. A comparison with an article has none that names it."""
        ref = self.source_ref.partition(":")[2]
        return {GUESS: f"expectation_result:{ref}", BET: f"finding_bet:{FACULTY}:{ref}"}.get(self.kind)

    @property
    def said(self) -> Optional[dict[str, Any]]:
        return next((a for a in reversed(self.answers) if a["answer"] != "not_answered"), None)


def _when(value: Any) -> datetime:
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def _all_answers(rows: Rows) -> list[dict[str, Any]]:
    """Both ledgers as one, each showing once. ``new_claim_id`` and ``left`` come from the picture's own ledger."""
    own = [{**r, "answered_at": _when(r["answered_at"])} for r in rows.get("answers", ())]
    native, more = [], {}
    for r in rows.get("miss_answers", ()):
        row = from_miss_answer({**r, "answered_at": _when(r["answered_at"])})
        native.append(row)
        more[row["answer_id"]] = {"new_claim_id": r.get("new_claim_id"), "left": r["answer"] == "dropped"}
    return [{**r, **more.get(r["answer_id"], {})} for r in together(own, native)]


def trips(rows: Rows, *, now: datetime) -> tuple[list[Trip], int]:
    """(the newest TRIPS_MAX, how many there are). Newest: what moved last."""
    found: dict[tuple[str, Optional[str]], Trip] = {}

    def add(source: str, about: Optional[str], at: Any, row: Optional[Mapping[str, Any]]) -> None:
        found.setdefault((source, about), Trip(source, about, _when(at), row))

    for r in rows.get("guesses", ()):
        for root in dict.fromkeys(r["root_claim_ids"] or ()):
            add(f"{GUESS}:{r['expectation_id']}", f"{CLAIM}:{root}", r["settled_at"], r)
    for r in rows.get("bets", ()):
        for about in [f"prior:{p}" for p in dict.fromkeys(r["prior_ids"] or ())] or [None]:
            add(f"{BET}:{r['run_id']}", about, r["settled_at"], r)
    for r in rows.get("articles", ()):
        add(f"{ARTICLE}:{r['resonance_id']}", f"prior:{r['prior_id']}", r["completed_at"], r)
    for r in rows.get("asked_acts", ()):
        add(r["source_ref"], None, r["asked_at"], r)
    for a in _all_answers(rows):
        add(a["source_ref"], a["about_ref"], a["answered_at"], None)
        found[(a["source_ref"], a["about_ref"])].answers.append(a)
    recent = sorted((t for t in found.values() if t.at > now - WINDOW), key=lambda t: (t.source_ref, t.about_ref or ""))
    recent.sort(key=lambda t: t.at, reverse=True)
    return recent[:TRIPS_MAX], len(recent)


def _in(values: Iterable[Any]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in sorted({str(v) for v in values if v}))


def second_reads(told: Sequence[Trip]) -> dict[str, str]:
    """What these trips still need. A read that would ask for nothing is not in it."""
    out: dict[str, str] = {}
    beliefs = _in(t.about_ref for t in told if (t.about_ref or "").startswith("prior:"))
    claims = _in([*(t.about_ref.partition(":")[2] for t in told if (t.about_ref or "").startswith(f"{CLAIM}:")),
                  *(a.get("new_claim_id") for t in told for a in t.answers)])
    runs = _in(a["run_id"] for t in told for a in t.answers if (t.about_ref or "").startswith("prior:"))
    pursuits, events = _in(a["pursuit_id"] for t in told for a in t.answers), _in(t.event_id for t in told)
    if beliefs:
        out["beliefs"] = _sql(f"SELECT node_key, words FROM worldview_last_words WHERE node_key IN ({beliefs})")
    if claims:
        out["claims"] = _sql(f"SELECT claim_id, claim_text FROM understanding_claim WHERE claim_id IN ({claims})")
    if beliefs and runs:
        # A reason that Orion added later is a row of its own.
        out["changes"] = _sql(f"""
SELECT c.change_id, c.node_key, c.kind, c.old_words, c.new_words, c.new_status, c.made_by, c.run_id, c.created_at, coalesce((
    SELECT w.reason FROM mind_change w WHERE w.node_key = c.node_key AND w.kind = 'reason_added' AND ('mind_change:' || c.change_id) = ANY(w.event_ids)
    ORDER BY w.created_at DESC LIMIT 1), c.reason) AS reason
FROM mind_change c WHERE c.kind IN ({_in(CHANGE_KINDS)}) AND c.node_key IN ({beliefs}) AND c.run_id IN ({runs})
ORDER BY c.created_at, c.change_id""")
    if pursuits:
        out["pursuits"] = _sql(f"SELECT pursuit_id, words, state FROM orion_pursuit WHERE pursuit_id IN ({pursuits})")
    if events:
        # Never curiosity's: whether a curiosity run got the feed is what a test on Orion's own mind draws, and a seat with its time would tell.
        out["seats"] = _sql(f"""
SELECT reader_organ, shown_at, about_seats FROM experience_shown
WHERE closed_at IS NOT NULL AND reader_organ <> 'curiosity' AND shown_at > {_SINCE} AND about_seats ?| ARRAY[{events}] ORDER BY shown_at LIMIT {ROWS_MAX}""")
    return out


# --- telling it ---------------------------------------------------------------------------------------------


def _flat(words: Any) -> str:
    return " ".join(str(words or "").split())


def _clock(at: Any) -> str:
    return _when(at).astimezone(DENVER).strftime("%Y-%m-%d %H:%M") + " in Denver"


def _times(n: int) -> str:
    return "once" if n == 1 else "twice"


def _number(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, (int, float)) else "not recorded"


def _bet_words(r: Mapping[str, Any]) -> str:
    op, a, b = r["expected_op"], _number(r["expected_a"]), _number(r["expected_b"])
    return {">": f"more than {a}", "<": f"less than {a}", "==": f"exactly {a}", "between": f"between {a} and {b}"}.get(op, "something that is not recorded")


class _Told:
    """What the second reads found, by id."""

    def __init__(self, rows: Rows, unread: Collection[str]) -> None:
        self.unread = set(unread)
        self.beliefs = {r["node_key"]: r["words"] for r in rows.get("beliefs", ())}
        self.claims = {r["claim_id"]: r["claim_text"] for r in rows.get("claims", ())}
        self.pursuits = {r["pursuit_id"]: r for r in rows.get("pursuits", ())}
        self.changes, self.seats = rows.get("changes", ()), rows.get("seats", ())


def _changes(trip: Trip, told: _Told) -> tuple[list[str], Optional[str]]:
    """(what changed in the runs that asked, the words of the belief before the first change)."""
    lines, before = [], None
    old = told.claims.get((trip.about_ref or "").partition(":")[2])
    for a in trip.answers:
        for c in told.changes:
            if c["run_id"] == a["run_id"] and c["node_key"] == trip.about_ref:
                before = before or c["old_words"]
                lines.append(change_text(c))
        if a.get("new_claim_id"):
            new = told.claims.get(a["new_claim_id"])
            lines.append(f'Changed a claim of the picture. Before: "{_flat(old)}" Now: "{_flat(new)}"' if old and new
                         else "Changed a claim of the picture. Its words could not be found.")
        elif a.get("left"):
            lines.append("Took the claim out of the picture." + (f' It said: "{_flat(old)}"' if old else ""))
    return list(dict.fromkeys(lines)), before


def _about(trip: Trip, told: _Told, before: Optional[str]) -> list[str]:
    ref = trip.about_ref or ""
    if ref.startswith("prior:"):
        name, part, words = "belief", "beliefs", before or told.beliefs.get(ref)
    elif ref.startswith(f"{CLAIM}:"):
        name, part, words = "claim", "claims", told.claims.get(ref.partition(":")[2])
    else:
        return []
    if _flat(words):
        return [f'The {name} it is about: "{_flat(words)}"']
    return [f"The {name} it is about: {ref} ({'its words could not be read just now' if part in told.unread else 'its words are not kept here'})"]


_NAMES = {GUESS: ("guesses", "A guess that went wrong"), BET: ("bets", "A bet that was lost"), ARTICLE: ("articles", "An article that went against a belief")}


def _happened(trip: Trip, told: _Told, before: Optional[str]) -> list[str]:
    r, about = trip.row, _about(trip, told, before)
    if r is None:
        part, name = _NAMES[trip.kind]
        return [f"{name}. {NOT_READ if part in told.unread else 'It is not on record any more, only what was said about it.'}", *about]
    if trip.kind == ARTICLE:
        return ["An article went against a belief. This page does not have the article's words.", *about]
    if trip.kind == GUESS:
        lines = [f"A guess went wrong. Expected {expected(_flat(r['item_text']), r['word'])}. {'It happened.' if r['result'] == 'happened' else 'It did not happen.'}"]
        why = "Why it was guessed"
    else:
        lines, why = [f"A bet was lost. It said the measurement would be {_bet_words(r)}. It was {_number(r['observed'])}."], "Why it was bet"
    if _flat(r["why"]):
        lines.append(f'{why}: "{_flat(r["why"])}"')
    return lines + about


def _seats(trip: Trip, told: _Told) -> list[str]:
    """One line for each reader that gave this very row a seat for the thing it is about."""
    first: dict[str, Any] = {}
    kind = (trip.about_ref or "").partition(":")[0] + ":"
    for s in told.seats:
        refs = (s["about_seats"] or {}).get(trip.event_id or "") or ()
        # A claim that is kept gets a new id, and the seat may name another one with the same words.
        if trip.about_ref in refs or (kind == f"{CLAIM}:" and any(str(r).startswith(kind) for r in refs)):
            first.setdefault(str(s["reader_organ"]), s["shown_at"])
    return [f"{READERS.get(organ) or organ.replace('_', ' ').capitalize()} gave it a seat, first on {_clock(at)}." for organ, at in first.items()]


def _went(trip: Trip, told: _Told) -> list[str]:
    lines = _seats(trip, told)
    if "seats" in told.unread and trip.event_id:
        lines.append("Seats in the now could not be read just now.")
    where = "a run of the standing picture" if trip.kind == GUESS else "a curiosity run"
    lines += [f"Asked about in {where}, {_clock(a['answered_at'])}." for a in trip.answers]
    if _answers_unread(trip, told):
        lines.append("If it was asked about could not be read just now.")
    # A row can also sit in a now in the ordinary way. That is not read here: it could tell which half of a comparison a reader was in.
    return lines or ["It was not asked about." + (" No stored link gave it a seat." if trip.event_id else "")]


def _answers_unread(trip: Trip, told: _Told) -> bool:
    """With no showing found, a ledger that was not read could still hold one."""
    return not trip.answers and ("answers" in told.unread or (trip.kind == GUESS and "miss_answers" in told.unread))


def _shown(trip: Trip) -> int:
    return min(SHOWN_MAX, max((int(a["shown_count"]) for a in trip.answers), default=0))


def _answer(trip: Trip, told: _Told) -> list[str]:
    said = trip.said
    if said is not None:
        return [ANSWER_WORDS[said["answer"]], f'Why: "{_flat(said["reason"])}"' if _flat(said["reason"]) else "No reason given."]
    if _answers_unread(trip, told):
        return [NOT_READ]
    if not trip.answers:
        return ["Not asked."]
    left = next((_flat(a["reason"]) for a in reversed(trip.answers) if _flat(a["reason"])), "")
    return [f"No answer, shown {_times(_shown(trip))}.", *([f'Kept beside it: "{left}"'] if left else [])]


def _pursued(trip: Trip, told: _Told) -> list[str]:
    asked = next((a for a in reversed(trip.answers) if a["pursue"]), None)
    if asked is None:
        return [NOT_READ if _answers_unread(trip, told) else "No pursuit was asked for." if trip.answers else "No pursuit: it was not asked about."]
    if asked["pursuit_id"] is None:
        return [f"A pursuit was asked for and not opened: {_flat(asked['pursue_refused']).rstrip('.')}."]
    pursuit = told.pursuits.get(asked["pursuit_id"])
    if pursuit is None:
        return [f"A pursuit was opened: {asked['pursuit_id']}. {NOT_READ if 'pursuits' in told.unread else 'It is not on record any more.'}"]
    return [f'A pursuit was opened, and it is {STATE_WORDS.get(pursuit["state"], pursuit["state"])}: "{_flat(pursuit["words"])}"']


def _stopped(trip: Trip, told: _Told, changed: bool) -> str:
    said = trip.said
    if changed:
        return ("It went the whole way round: it was answered, and what it came from changed." if said is not None
                else "What it came from changed in the run that asked, and no answer was written.")
    if said is not None:
        asked = next((a for a in reversed(trip.answers) if a["pursuit_id"]), None)
        pursuit = told.pursuits.get(asked["pursuit_id"]) if asked else None
        after = " A pursuit about it is still open." if pursuit and pursuit["state"] in LIVE_STATES else ""
        if "changes" in told.unread:
            return "It was answered. If anything changed could not be read just now." + after
        if said["answer"] == "keep":
            return "It ended at the answer: what it came from was kept as it is." + after
        if said["answer"] == "not_sure":
            return "It ended at the answer: not sure yet." + after
        return "It stopped after the answer: no change from that run is on record." + after
    if _answers_unread(trip, told):
        return "This cannot be said: the answers could not be read just now."
    if trip.answers:
        n = _shown(trip)
        return f"It stopped at the question: asked {_times(n)}, no answer." + (" It is not asked again." if n >= SHOWN_MAX else "")
    if _seats(trip, told):
        return "It was seen, and not asked about."
    if trip.about_ref is None:
        return "It was not asked about: the bet names no belief, so there is nothing to bring it back to."
    return "It was not asked about."


def _tell(trip: Trip, told: _Told) -> dict[str, Any]:
    head = {"id": f"{trip.source_ref}|{trip.about_ref or ''}", "when": _clock(trip.at)}
    if trip.kind == ACT:  # the act's own ref would open the act, so the id is a time
        return {**head, "id": f"asked|{trip.came_at.isoformat()}", "round": False,
                "parts": [{"title": "What happened", "lines": ["It was asked if a past act was worth doing. Nothing more about it is shown here."]}]}
    changed, before = _changes(trip, told)
    not_known = "changes" in told.unread or _answers_unread(trip, told)
    return {**head, "round": bool(changed and trip.said), "parts": [
        {"title": "What happened", "lines": _happened(trip, told, before)},
        {"title": "Where it went", "lines": _went(trip, told)},
        {"title": "The answer", "lines": _answer(trip, told)},
        {"title": "Going after it", "lines": _pursued(trip, told)},
        {"title": "What changed", "lines": changed or [NOT_READ if not_known else "Nothing is on record."]},
        {"title": "Where it stopped", "lines": [_stopped(trip, told, bool(changed))]},
    ]}


def page(told: Sequence[Trip], total: int, rows: Rows, unread: Collection[str]) -> dict[str, Any]:
    """The page both readers get. ``status`` says plainly when nothing has gone round, and never says it when that was not read."""
    seen = _Told(rows, unread)
    shown = [_tell(t, seen) for t in told]
    if not shown:
        status = ("What came back could not be read whole just now." if unread
                  else f"Nothing has come back in the last {WINDOW.days} days, so nothing has gone round yet.")
    elif any(t["round"] for t in shown):
        status = "Newest first."
    elif seen.unread & {*ANSWERS, "changes"}:
        status = "Newest first. If anything has gone the whole way round could not be read just now."
    elif total > len(shown):
        status = "None of these has gone the whole way round yet. Newest first."
    else:
        status = "Nothing has gone the whole way round yet. Newest first."
    if total > len(shown):
        status += f" These are the newest {len(shown)} of {total}."
    if unread:
        status += " Not read: " + ", ".join(PARTS[p] for p in PARTS if p in seen.unread) + "."
    return {"status": status, "trips": shown, "unread": sorted(seen.unread)}


def nothing_read(unread: Collection[str]) -> bool:
    """None of the things a trip starts from could be read: there is no page, and that is an error, not an empty page."""
    return set(SOURCES) <= set(unread)


__all__ = ["PARTS", "TRIPS_MAX", "Trip", "first_reads", "nothing_read", "page", "parsed", "second_reads", "trips"]
