"""How Expecting is doing: the ``expecting`` part of ``GET /understanding/health``. Everything is counted from stored rows on each read.

The figures are the design's own list, "How we will see what is wrong" (docs/superpowers/specs/2026-12-24-expecting-loop-design.md). None
of them holds anything back: ``bad_signs`` says what to fix first. No claim, no topic and no guess is named here.

A guess on a usual rate that rests on too few cases, or about something Orion can bring about, is left out of the scores."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence, get_args

from app.expecting_store import _all
from orion.expecting.misses import records, set_aside
from orion.expecting.score import RECORD_LOST, THIN_USUAL_N, WORD_ODDS
from orion.schemas.expecting import MissAnswer
from orion.schemas.understanding import UNDERSTANDING_RUN_PREFIX

ENOUGH_RESULTS = 30
USUAL_OFF_BY = 0.10
EXPECTS_MIN = 0.5
UNKNOWN_MAX = 0.10
SHRUGGED_MAX = 0.9  # "bad luck" and "not answered" together
ENOUGH_ANSWERS = 10
NO_WORD_MAX = 0.5
ENOUGH_ASKED = 40

GUESSES_SQL = """
SELECT e.expectation_id, e.run_id, e.item_key, e.family, e.with_picture, e.root_claim_ids, e.word, e.usual, e.usual_n, e.stated, e.orion_can_cause,
       e.placed_at, r.result, r.weight
FROM mind_expectation e LEFT JOIN mind_expectation_result r USING (expectation_id) WHERE e.placed_at > %(since)s
"""
# Every guess of the claims that have one, over all time: a record has no window.
RECORDS_SQL = """
SELECT e.expectation_id, e.root_claim_ids, e.family, e.usual_n, r.weight, r.settled_at FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id)
WHERE e.with_picture AND cardinality(e.root_claim_ids) > 0
"""
# Only pictures made since the first claim that said what it expects: older ones were not asked. When none ever did, all count, so that shows.
CLAIMS_SQL = """
WITH asked AS (SELECT COALESCE(min(f.created_at), '-infinity') AS since FROM understanding_claim e JOIN understanding_version f USING (version_id) WHERE e.expects IS NOT NULL)
SELECT count(*) FILTER (WHERE v.created_at >= asked.since) AS claims, count(c.expects) AS with_expects, count(*) FILTER (WHERE v.created_at < asked.since) AS older
FROM understanding_claim c JOIN understanding_version v USING (version_id) CROSS JOIN asked WHERE v.created_at > %(since)s AND v.elapsed_ms > 0
"""
STANDING_SQL = """
SELECT DISTINCT claim_text FROM understanding_claim
WHERE version_id = (SELECT version_id FROM understanding_version ORDER BY created_at DESC, version_id DESC LIMIT 1)
"""
OFF_SQL = "SELECT expectation_id, root_claim_id, answer FROM understanding_miss_answer WHERE answer IN ('wrong_link', 'disputed')"
TEXTS_SQL = "SELECT claim_id, claim_text FROM understanding_claim WHERE claim_id = ANY(%(ids)s)"
ANSWERED_SQL = """
SELECT answer, count(*) AS n, count(*) FILTER (WHERE answer = 'not_answered' AND shown_count = 2) AS closed_unanswered
FROM understanding_miss_answer WHERE answered_at > %(since)s GROUP BY 1
"""
# Every pair of a thing that came back and a thing it is about, in the newer table. Not the past acts: what became of those questions is nobody's to count.
ANSWERS_BACK_SQL = """
SELECT source, count(*) AS asked, count(*) FILTER (WHERE said) AS answered, count(*) FILTER (WHERE unsure) AS not_sure,
       count(*) FILTER (WHERE NOT said AND shown >= 2) AS closed_unanswered
FROM (SELECT split_part(source_ref, ':', 1) AS source, bool_or(answer <> 'not_answered') AS said, bool_or(answer = 'not_sure') AS unsure, max(shown_count) AS shown
      FROM mind_answer WHERE answered_at > %(since)s AND source_ref NOT LIKE 'act:%%' GROUP BY 1, source_ref, about_ref) p GROUP BY 1
"""
RUNS_SQL = """
SELECT payload->'detail' AS detail FROM durable_resource_events
WHERE event = 'run.completed' AND generated_at > %(since)s AND run_id LIKE %(like)s
"""


def _mean(values: Sequence[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def _share(part: int, whole: int) -> Optional[float]:
    return round(part / whole, 3) if whole else None


def _scores(rows: Iterable[Mapping[str, Any]], from_reason: Collection[str] = ()) -> dict[str, Any]:
    """Mean weight for each result: above 0 is better than the usual rate. ``rows``: settled guesses, both sides.

    ``from_reason``: ids of guesses whose word was read from their reason. A pair with one such side compares two ways of reading as well
    as two prompts, so it is shown by itself and decides nothing."""
    read_so: dict[tuple[str, str], set[bool]] = defaultdict(set)
    by_thing: dict[tuple[str, str], dict[bool, float]] = defaultdict(dict)
    for r in rows:
        by_thing[(r["run_id"], r["item_key"])][bool(r["with_picture"])] = float(r["weight"])
        read_so[(r["run_id"], r["item_key"])].add(r["expectation_id"] in from_reason)
    with_picture = [t[True] for t in by_thing.values() if True in t]
    pairs, mixed = ([t[True] - t[False] for k, t in by_thing.items() if len(t) == 2 and (len(read_so[k]) == 2) is odd] for odd in (False, True))
    return {"results": len(with_picture), "against_usual": _mean(with_picture), "better_than_usual": sum(w > 0 for w in with_picture),
            "pairs": len(pairs), "against_no_picture": _mean(pairs),
            "one_word_from_a_reason": {"pairs": len(mixed), "against_no_picture": _mean(mixed)}}


def _side(word: str) -> str:
    return "more" if WORD_ODDS[word] > 1 else "less" if WORD_ODDS[word] < 1 else "as usual"


def summarize(*, guesses: Sequence[Mapping[str, Any]], claims: Mapping[str, Any], answers: Sequence[Mapping[str, Any]],
              runs: Sequence[Mapping[str, Any]], totals: Mapping[str, float], ended: Iterable[str]) -> dict[str, Any]:
    """``totals``: root claim id -> its record. ``ended``: the roots whose words are not in the picture any more."""
    shown = [g for g in guesses if g["with_picture"]]
    known = [g for g in guesses if g["weight"] is not None]
    fair = [g for g in known if g["usual_n"] >= THIN_USUAL_N]
    usual: dict[str, dict[str, Any]] = {}
    for kind in sorted({g["family"].split(":", 1)[0] for g in shown}):
        rows = [g for g in shown if g["family"].split(":", 1)[0] == kind and g["weight"] is not None]
        said, was = _mean([float(g["usual"]) for g in rows]), _mean([float(g["result"] == "happened") for g in rows])
        usual[kind] = {"results": len(rows), "usual": said, "happened": was, "off_by": None if said is None else round(was - said, 3)}
    settled = [g for g in shown if g["result"] is not None]
    unknown = {side: {"unknown": sum(g["result"] == "unknown" for g in rows), "of": len(rows),
                      "share": _share(sum(g["result"] == "unknown" for g in rows), len(rows))}
               for side in ("more", "less") for rows in [[g for g in settled if _side(g["word"]) == side]]}
    details = [d for r in runs if (d := (r["detail"] or {}).get("expecting"))]
    total = Counter()
    for d in details:
        total.update({k: int(d.get(k) or 0) for k in ("asked", "as_usual", "unread", "word_from_reason", "plain_asked", "plain_unread", "plain_word_from_reason",
                                                "contradicted", "contradicted_left", "placed", "compared")})
    from_reason = {i for d in details for i in d.get("word_from_reason_ids") or ()}
    answered = {str(a["answer"]): int(a["n"]) for a in answers}
    ended_totals = [totals[r] for r in ended if r in totals]
    lines = [float(w) for r in runs if (w := (r["detail"] or {}).get("wake_line")) is not None]
    out = {
        "placed": len(shown), "open": len(shown) - len(settled), "settled": len(settled),
        "runs": {"outcomes": dict(Counter(str(d.get("outcome")) for d in details)),
                 "why_no_guess": dict(Counter(str(d["why"])[:80] for d in details if d.get("why") and d.get("outcome") != "placed").most_common(5)),
                 **total},
        "usual_rate_by_kind": usual,
        "claims_that_expect": {"with_expects": int(claims["with_expects"]), "of": int(claims["claims"]),
                               "share": _share(int(claims["with_expects"]), int(claims["claims"])), "older_not_counted": int(claims["older"])},
        "score": _scores((g for g in fair if not g["orion_can_cause"]), from_reason),
        "score_orion_can_cause": _scores((g for g in fair if g["orion_can_cause"]), from_reason),
        "word_left_out": {side: {"read_from_reason": total[f"{at}word_from_reason"], "unread": total[f"{at}unread"], "of": total[f"{at}asked"],
                                 "share": _share(total[f"{at}word_from_reason"] + total[f"{at}unread"], total[f"{at}asked"])}
                          for side, at in (("with_picture", ""), ("without", "plain_"))},
        "left_out_thin": sum(g["with_picture"] for g in known) - sum(g["with_picture"] for g in fair),
        "word_against_its_reason": {"first_time": total["contradicted"], "after_asking_again": total["contradicted_left"],
                                    "could_not_be_checked": total["word_from_reason"] + total["plain_word_from_reason"]},  # their word was read from that same reason
        "misses": {"answers": {str(k): answered.get(str(k), 0) for k in get_args(MissAnswer)},
                   "closed_unanswered": sum(int(a["closed_unanswered"]) for a in answers),
                   "runs_started_by_a_miss": sum((r["detail"] or {}).get("trigger_kind") == "expectation_miss" for r in runs)},
        "unknown": {**unknown, "all": _share(sum(g["result"] == "unknown" for g in settled), len(settled))},
        "claims_ended": {"with_a_record": len(ended_totals), "below_zero": sum(t < 0 for t in ended_totals), "record_lost": sum(t <= RECORD_LOST for t in ended_totals)},
        "wake_line": {"lowest": min(lines, default=None), "highest": max(lines, default=None)},
    }
    out["bad_signs"] = bad_signs(out)
    return out


def bad_signs(got: Mapping[str, Any]) -> list[str]:
    """What the design says to fix first, in its own order."""
    out = [f"{kind}: the usual rate is off by {100 * u['off_by']:+.0f} points over {u['results']} results. Fix the usual rate."
           for kind, u in got["usual_rate_by_kind"].items() if u["results"] >= ENOUGH_RESULTS and abs(u["off_by"]) > USUAL_OFF_BY]
    expects, score, answers = got["claims_that_expect"]["share"], got["score"], got["misses"]["answers"]
    if expects is not None and expects < EXPECTS_MIN:
        out.append("Under half of the claims say what they expect. Fix the picture prompt.")
    if score["pairs"] >= ENOUGH_RESULTS and score["against_no_picture"] <= 0:
        out.append("Guesses with the picture are not better than the same guesses without it. Look at what the claims say.")
    if score["results"] >= ENOUGH_RESULTS and score["against_usual"] < 0:
        out.append("Guesses do worse than the usual rate. Look at how the guess is asked, then at the four numbers.")
    if got["word_against_its_reason"]["after_asking_again"]:
        out.append("Some words still say the opposite of their reason after asking again. Look at how the guess is asked, then at the model.")
    for side, words in (("with_picture", "with the picture"), ("without", "without it")):
        left = got["word_left_out"][side]
        if left["of"] >= ENOUGH_ASKED and left["share"] > NO_WORD_MAX:
            out.append(f"Over half of the answers {words} had no word that could be read. Look at how the guess is asked: a pair with one such side is not scored.")
    n = sum(answers.values())
    if n >= ENOUGH_ANSWERS and (answers["bad_luck"] + answers["not_answered"]) / n >= SHRUGGED_MAX:
        out.append("Nearly all misses end as bad luck or not answered. Fix the miss text.")
    if answers["disputed"]:
        out.append(f"Orion says {answers['disputed']} results are not right. Read their reasons (understanding_miss_answer), then the settler.")
    if got["settled"] >= ENOUGH_RESULTS and got["unknown"]["all"] > UNKNOWN_MAX:
        out.append("Over 1 in 10 results are unknown. Fix the settler.")
    return out


def answers_back(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """How the questions about what came back do, by what came back. A silence is counted as a question that did not work, never as an answer."""
    by: dict[str, dict[str, Any]] = {str(r["source"]): {k: int(r[k]) for k in ("asked", "answered", "not_sure", "closed_unanswered")} for r in rows}
    signs = []
    for source, n in by.items():
        n["ended"] = ended = n["answered"] + n["closed_unanswered"]
        silent = ended >= ENOUGH_ANSWERS and n["closed_unanswered"] / ended >= SHRUGGED_MAX
        n["verdict"] = f"not enough yet: {ended} of {ENOUGH_ANSWERS} ended" if ended < ENOUGH_ANSWERS else "asked badly" if silent else "asked well enough"
        if silent:
            signs.append(f"{source}: nearly every question ends with no answer after two showings. Look at how it is asked, then at how often.")
    return {"by_source": by, "bad_signs": signs}


async def _answers_back(pool: Any, since: Mapping[str, Any]) -> dict[str, Any]:
    """By itself: when this table cannot be read, the rest of the report stands."""
    try:
        async with pool.connection() as conn:
            return answers_back(await _all(conn, ANSWERS_BACK_SQL, since))
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


async def expecting_report(pool: Any, *, days: int, now: datetime, on: bool) -> dict[str, Any]:
    """Never raises: the picture's own health is shown without it, and the reason stands here."""
    try:
        since = {"since": now - timedelta(days=days)}
        async with pool.connection() as conn:
            guesses = await _all(conn, GUESSES_SQL, since)
            [claims] = await _all(conn, CLAIMS_SQL, since)
            answers = await _all(conn, ANSWERED_SQL, since)
            runs = await _all(conn, RUNS_SQL, {**since, "like": UNDERSTANDING_RUN_PREFIX + "%"})
            results = await _all(conn, RECORDS_SQL)
            totals = records(results, set_aside(results, await _all(conn, OFF_SQL)))
            standing = {r["claim_text"] for r in await _all(conn, STANDING_SQL)}
            ended = [r["claim_id"] for r in await _all(conn, TEXTS_SQL, {"ids": sorted(totals)}) if r["claim_text"] not in standing]
        return {"on": on, "days": days, "answers_back": await _answers_back(pool, since), **summarize(guesses=guesses, claims=claims, answers=answers, runs=runs, totals=totals, ended=ended)}
    except Exception as exc:  # noqa: BLE001
        return {"on": on, "days": days, "error": f"{type(exc).__name__}: {exc}"[:300]}
