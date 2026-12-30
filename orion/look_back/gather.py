"""Finds the acts that can be asked about, and writes down the facts of one. Read only.

The caller injects ``fetch(sql, params) -> list of dict rows`` (psycopg named parameters). Three things never reach a sheet:

* a mark code gave the act: an outcome value, "used"/"unused", realized_nats, a surprise, a prediction, or how the close note says it ended.
  They are what this question replaces, and in the practice round they steered the answers. The number columns are never selected, of the
  close note only Orion's own words are kept (orion/prime/found.py ``own_words``), and ``without_marks`` takes a sentence about a mark out
  of any text;
* a column a blind test needs hidden (orion/blind_registry.py): ``test_before``, ``personality_choice.situation`` and
  ``chosen_market_rank`` are never selected, and no replica act is ever read;
* a guess. A thing with no readable facts raises ``NoFacts`` with the reason, and the draw counts it.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from orion.look_back.core import FAMILIES, FAMILY_WORDS, MAX_AGE_DAYS, MIN_AGE_DAYS, AfterRecordV1, SheetV1
from orion.prime.found import own_words
from orion.schemas.said import speaker_is_juniper_sql, words_are_junipers_sql
from orion.temporal_self.sources import REPLICA_ACTORS

Fetch = Callable[[str, Mapping[str, Any]], Awaitable[Sequence[Mapping[str, Any]]]]

MAX_AFTER = 14
MEANT_MAX, CAME_MAX, RECORD_MAX = 4000, 6000, 500
SNIPPET = 260
HELD_BACK_SUFFIX = "the words stay in my own thinking"   # orion/curiosity/self_now_gather.py, pinned by a test
PLAN_PREFIX = "curiosity_replica_plan:"


class NoFacts(ValueError):
    """This act has nothing to show. The message is a short reason code."""


_ACT_COLUMNS = "act_id, actor, verb, object_ref, goal_ref, correlation_id, opened_at, closed_at, outcome_note"
ELIGIBLE_SQL = f"""
SELECT {_ACT_COLUMNS} FROM grammar_acts
 WHERE opened_at >= %(lo)s AND opened_at < %(hi)s
   AND (actor, verb) IN ({", ".join(f"('{a}', '{v}')" for a, v in FAMILIES)})
   AND coalesce(goal_ref, '') NOT LIKE 'want:%%'
   AND coalesce(object_ref, '') NOT LIKE '{PLAN_PREFIX}%%'
 ORDER BY act_id
"""
ACT_SQL = f"SELECT {_ACT_COLUMNS} FROM grammar_acts WHERE act_id = %(act_id)s"

JOURNAL_BY_REF_SQL = """
SELECT entry_id, created_at, body FROM journal_entries WHERE source_ref = %(ref)s ORDER BY created_at LIMIT 1
"""
# strpos, not LIKE: a key is searched for as it is, whatever characters it holds.
JOURNAL_AFTER_SQL = """
SELECT entry_id, created_at, title, body FROM journal_entries
 WHERE created_at > %(after)s AND created_at < %(now)s AND source_ref IS DISTINCT FROM %(own)s
   AND EXISTS (SELECT 1 FROM unnest(%(keys)s::text[]) k WHERE strpos(body, k) > 0)
 ORDER BY created_at LIMIT 12
"""
FOCUS_SQL = "SELECT question, why FROM curiosity_focus_request WHERE offered_run_id = %(run)s ORDER BY offered_at LIMIT 1"
FOCUS_AFTER_SQL = """
SELECT focus_id::text AS focus_id, created_at, question FROM curiosity_focus_request
 WHERE created_at > %(after)s AND (strpos(question, %(run)s) > 0 OR strpos(coalesce(why, ''), %(run)s) > 0)
 ORDER BY created_at LIMIT 3
"""
# Beliefs only: the run's totals (realized_nats and the counts) are marks and are not read.
BELIEFS_SQL = "SELECT per_prior FROM curiosity_run_outcomes WHERE run_id = %(run)s"
BELIEF_AFTER_SQL = """
SELECT run_id, completed_at, per_prior FROM curiosity_run_outcomes
 WHERE run_id <> %(run)s AND completed_at > %(after)s AND strpos(per_prior::text, %(prior)s) > 0 ORDER BY completed_at LIMIT 4
"""
CITED_SQL = """
SELECT citing_organ, min(cited_at) AS at, min(use_id) AS use_id, count(*) AS n FROM experience_use
 WHERE event_id = ANY(%(events)s) GROUP BY citing_organ
"""
MESSAGE_SQL = """
SELECT created_at, response FROM chat_history_log WHERE correlation_id = %(corr)s AND coalesce(btrim(response), '') <> ''
 ORDER BY created_at LIMIT 1
"""
# chat_history_log.created_at has no zone; it is UTC.
NEXT_CHAT_SQL = f"""
SELECT correlation_id, created_at, prompt FROM chat_history_log
 WHERE coalesce(btrim(prompt), '') <> '' AND {words_are_junipers_sql()} AND created_at > %(after)s ORDER BY created_at LIMIT 3
"""
PICTURE_SQL = """
SELECT v.chain_id, v.created_at, v.chain_json ->> 'prompt' AS prompt, v.chain_json ->> 'memory_text' AS memory_text,
       v.chain_json ->> 'description' AS description, e.event_id
  FROM temporal_self_event e JOIN reverie_visual_chain v ON v.chain_id = e.source_ref
 WHERE e.source_kind = 'visual_run' AND e.correlation_id = %(corr)s ORDER BY v.created_at LIMIT 1
"""
# Orion's own message (no prompt) still counts: it is chat with her.
CHAT_NAMING_SQL = f"""
SELECT correlation_id, created_at, prompt, response FROM chat_history_log
 WHERE created_at > %(after)s AND (strpos(coalesce(response, ''), %(key)s) > 0 OR strpos(coalesce(prompt, ''), %(key)s) > 0)
   AND (coalesce(btrim(prompt), '') = '' OR {speaker_is_juniper_sql()})
 ORDER BY created_at LIMIT 3
"""
# A concern is an id on the ledger. Its whole words are on the choice it was picked from.
CONCERN_WORDS_SQL = """
SELECT o ->> 'text' AS text, o ->> 'detail' AS detail
  FROM personality_choice c, LATERAL jsonb_array_elements(
         CASE WHEN jsonb_typeof(c.alternatives) = 'array' THEN c.alternatives ELSE '[]'::jsonb END
         || CASE WHEN jsonb_typeof(c.chosen) = 'object' THEN jsonb_build_array(c.chosen) ELSE '[]'::jsonb END) o
 WHERE c.lane = 'prime' AND o ->> 'key' = %(key)s AND c.occurred_at >= %(since)s
 ORDER BY length(coalesce(o ->> 'text', '')) DESC, c.occurred_at DESC LIMIT 1
"""
# caused: this act -> the later one. cites: the citing act -> this one.
LINKS_SQL = f"""
SELECT g.act_id, g.actor, g.verb, g.opened_at, l.kind
  FROM act_links l JOIN grammar_acts g
    ON (l.kind = 'caused' AND l.from_act_id = %(act_id)s AND g.act_id = l.to_act_id)
    OR (l.kind = 'cites' AND l.to_act_id = %(act_id)s AND g.act_id = l.from_act_id)
 WHERE (l.from_act_id = %(act_id)s OR l.to_act_id = %(act_id)s)
   AND g.opened_at > %(after)s AND g.actor <> ALL(%(replica)s)
   AND coalesce(g.object_ref, '') NOT LIKE '{PLAN_PREFIX}%%'
 ORDER BY g.opened_at LIMIT 5
"""

# --- words ----------------------------------------------------------------------------------------------------------------

_MARK_RE = re.compile(
    r"\brealized[_ ]nats\b|\boutcome[_ ]value\b|\bsurprise[_ ]nats\b|\bsurprise[_ ]kind\b|\bsurprisal\b|\bnats\b|\bn_(?:tested|moved|formed)\b"
    r"|\bact_downstream_use\b|\boutput_used\b|\bunused\s*:|\bused\s*:|\bused\s*=|no other organ used it|\bpredicted\s*[:=]|\bpredicted \d"
    r"|\bscore\b[^.;\n]{0,40}\d|\btest_before\b|\bholdback\b|\bcontrol arm\b|\btreated arm\b|\breplica_order\b", re.IGNORECASE)
_PIECES = re.compile(r"(?<=[.;!?])\s+|\n+")
LEFT_OUT = "(A part about an automatic mark is left out here.)"


def has_mark(text: str) -> bool:
    return _MARK_RE.search(text or "") is not None


def without_marks(text: str) -> str:
    """The same words, with each sentence that speaks of an automatic mark taken out whole and said to be missing."""
    text = str(text or "").strip()
    if not has_mark(text):
        return text
    kept = [p for p in _PIECES.split(text) if p.strip() and not has_mark(p)]
    return "\n".join([" ".join(kept), LEFT_OUT]).strip()


def cut(text: Any, most: int) -> str:
    words = " ".join(str(text or "").split())
    return words if len(words) <= most else words[:most].rsplit(" ", 1)[0] + " …"


def around(text: str, key: str) -> str:
    i = max(0, text.find(key))
    lo, hi = max(0, i - SNIPPET), min(len(text), i + len(key) + SNIPPET)
    return ("… " if lo else "") + " ".join(text[lo:hi].split()) + (" …" if hi < len(text) else "")


def _aware(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def when(at: datetime) -> str:
    return _aware(at).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def concern_words(row: Optional[Mapping[str, Any]]) -> str:
    """Prime's whole wording. A promise keeps its words in ``detail`` and says so in ``text``."""
    if row is None:
        return ""
    text, detail = str(row["text"] or "").strip(), str(row["detail"] or "").strip()
    return detail if detail and text.endswith(HELD_BACK_SUFFIX) else text


# --- one act -----------------------------------------------------------------------------------------------------------------

Rec = tuple[datetime, str, str]   # when, ref, words


async def _journal(fetch: Fetch, keys: Sequence[str], after: datetime, now: datetime, own: str = "") -> list[Rec]:
    keys = [k for k in keys if k]
    if not keys:
        return []
    rows = await fetch(JOURNAL_AFTER_SQL, {"keys": keys, "after": after, "now": now, "own": own})
    out = []
    for r in rows:
        key = next((k for k in keys if k in r["body"]), None)
        if key:
            out.append((r["created_at"], f"journal:{r['entry_id']}", f'Your journal, {r["title"] or "untitled"}: "{around(r["body"], key)}"'))
    return out


async def _cited(fetch: Fetch, events: Sequence[str]) -> list[Rec]:
    rows = await fetch(CITED_SQL, {"events": [e for e in events if e]})
    return [(r["at"], f"experience_use:{r['use_id']}", f"Your {r['citing_organ']} part pointed to this when it answered"
             + (f" ({r['n']} times)" if r["n"] > 1 else "")) for r in rows]


def run_of(act: Mapping[str, Any]) -> Optional[str]:
    """The curiosity run an act was, by its id. None for every other act."""
    ref = str(act["object_ref"] or "")
    return ref.partition(":")[2] or None if FAMILIES.get((act["actor"], act["verb"])) == "curiosity" else None


async def _curiosity(fetch: Fetch, act: Mapping[str, Any], now: datetime) -> tuple[str, str, list[Rec]]:
    run = run_of(act)
    if not run:
        raise NoFacts("curiosity_no_run_id")
    own = f"curiosity:{run}"
    wrote = await fetch(JOURNAL_BY_REF_SQL, {"ref": own})
    if not wrote or not str(wrote[0]["body"] or "").strip():
        raise NoFacts("curiosity_no_writeup")
    focus = await fetch(FOCUS_SQL, {"run": run})
    if focus:
        meant = cut(focus[0]["question"], 3000) + (f" (why: {cut(focus[0]['why'], 900)})" if focus[0]["why"] else "")
    else:
        meant = "No set question was stored. You chose where to look."
    ended = await fetch(BELIEFS_SQL, {"run": run})
    per = (ended[0]["per_prior"] if ended else None) or []
    per = json.loads(per) if isinstance(per, str) else per
    formed = [str(p["prior_id"]) for p in per if isinstance(p, Mapping) and p.get("kind") == "formed" and p.get("prior_id")]
    after = await _journal(fetch, [run, *formed], wrote[0]["created_at"], now, own)
    for prior in formed[:6]:
        for r in await fetch(BELIEF_AFTER_SQL, {"run": run, "after": act["opened_at"], "prior": prior}):
            rows = json.loads(r["per_prior"]) if isinstance(r["per_prior"], str) else r["per_prior"]
            hit = next((p for p in rows if p.get("prior_id") == prior), None)
            if hit and hit.get("before") is not None and hit.get("after") is not None:
                after.append((r["completed_at"], f"curiosity_run:{r['run_id']}",
                              f'A later curiosity run came back to the belief "{prior}" and went from {hit["before"]} to {hit["after"]} sure'))
    after += await _cited(fetch, [f"curiosity_run:{run}"])
    after += [(r["created_at"], f"curiosity_focus:{r['focus_id']}", f"A later question named it: {cut(r['question'], 300)}")
              for r in await fetch(FOCUS_AFTER_SQL, {"run": run, "after": act["opened_at"]})]
    return meant, str(wrote[0]["body"]), after


async def _message(fetch: Fetch, act: Mapping[str, Any], now: datetime) -> tuple[str, str, list[Rec]]:
    corr = str(act["correlation_id"] or "")
    said = await fetch(MESSAGE_SQL, {"corr": corr}) if corr else []
    if not said:
        raise NoFacts("message_no_text")
    after = [(r["created_at"], f"chat_turn:{r['correlation_id']}", f'Juniper\'s message, in chat: "{cut(r["prompt"], 350)}"')
             for r in await fetch(NEXT_CHAT_SQL, {"after": said[0]["created_at"]})]
    after += await _cited(fetch, [f"chat_turn:{corr}"])
    after += await _journal(fetch, [corr, act["act_id"]], _aware(said[0]["created_at"]), now)
    return "You chose to write to Juniper without being asked.", str(said[0]["response"]), after


async def _painting(fetch: Fetch, act: Mapping[str, Any], now: datetime) -> tuple[str, str, list[Rec]]:
    corr = str(act["correlation_id"] or "")
    rows = await fetch(PICTURE_SQL, {"corr": corr}) if corr else []
    if not rows:
        raise NoFacts("painting_no_picture")
    v = rows[0]
    if not str(v["description"] or "").strip():
        raise NoFacts("painting_no_description")
    chain = str(v["chain_id"])
    meant = f"What you set out to paint: {cut(v['prompt'], 1500)}" if v["prompt"] else "What you set out to paint was not stored."
    if v["memory_text"]:
        meant += f" It came from this memory: {cut(v['memory_text'], 700)}"
    after = await _cited(fetch, [v["event_id"]]) + await _journal(fetch, [chain, act["act_id"]], v["created_at"], now)
    for r in await fetch(CHAT_NAMING_SQL, {"after": v["created_at"], "key": chain}):
        text = r["response"] if chain in str(r["response"] or "") else r["prompt"]
        after.append((r["created_at"], f"chat_turn:{r['correlation_id']}", f'It came up in chat with Juniper: "{around(str(text), chain)}"'))
    return meant, f"What the picture shows, in a describer's words: {cut(v['description'], 1500)}", after


async def _concern(fetch: Fetch, act: Mapping[str, Any], now: datetime) -> tuple[str, str, list[Rec]]:
    key = str(act["object_ref"] or "").partition(":")[2]
    rows = await fetch(CONCERN_WORDS_SQL, {"key": key, "since": act["opened_at"] - timedelta(days=30)}) if key else []
    words = concern_words(rows[0] if rows else None)
    if not words:
        raise NoFacts("concern_no_words")
    if act["closed_at"] is None:
        came = "It is still open."
    else:
        # That it closed and when is a fact. How it closed is code's judgement, and the view and the act lookup cover it too.
        came = f"It closed on {when(act['closed_at'])}. How code judged that is left out here."
        own = own_words(act["outcome_note"])
        if own:
            came += f"\nWhat you wrote when it closed: {own}"
    return words, came, await _journal(fetch, [key], act["opened_at"], now)


_READERS = {"concern": _concern, "curiosity": _curiosity, "message": _message, "painting": _painting}


async def build_sheet(fetch: Fetch, act: Mapping[str, Any], *, now: datetime) -> SheetV1:
    """The facts of one act, or ``NoFacts``."""
    if act["actor"] in REPLICA_ACTORS or str(act["object_ref"] or "").startswith(PLAN_PREFIX):
        raise NoFacts("not_an_act_that_can_be_asked_about")
    family = FAMILIES.get((act["actor"], act["verb"]))
    if family is None or str(act["goal_ref"] or "").startswith("want:"):
        raise NoFacts("not_an_act_that_can_be_asked_about")
    meant, came, after = await _READERS[family](fetch, act, now)
    after += [(r["opened_at"], f"act:{r['act_id']}",
               ("A later act of yours came from it: " if r["kind"] == "caused" else "A later act of yours pointed back to it: ")
               + f"{r['actor']} {r['verb']}")
              for r in await fetch(LINKS_SQL, {"act_id": act["act_id"], "after": act["opened_at"], "replica": list(REPLICA_ACTORS)})]
    seen: dict[str, Rec] = {}
    for at, ref, text in sorted(after, key=lambda r: (_aware(r[0]), r[1])):
        if not has_mark(text) and ref not in seen:   # a record that quotes a mark is left out whole
            seen[ref] = (at, ref, text)
    records = [AfterRecordV1(n=i, ref=ref, at=when(at), text=cut(text, RECORD_MAX + 2 * SNIPPET))
               for i, (at, ref, text) in enumerate(list(seen.values())[:MAX_AFTER], 1)]
    meant, came = without_marks(meant), without_marks(came)
    return SheetV1(kind=FAMILY_WORDS[family], when=when(act["opened_at"]),
                   meant=meant if len(meant) <= MEANT_MAX else meant[:MEANT_MAX].rsplit(" ", 1)[0] + " … (longer on record)",
                   came=came if len(came) <= CAME_MAX else came[:CAME_MAX].rsplit(" ", 1)[0] + " … (longer on record)", after=records)


async def eligible_acts(fetch: Fetch, now: datetime) -> list[dict[str, Any]]:
    """Every act of the four families that is 3 to 10 days old and carried no want."""
    rows = await fetch(ELIGIBLE_SQL, {"lo": now - timedelta(days=MAX_AGE_DAYS), "hi": now - timedelta(days=MIN_AGE_DAYS)})
    return [dict(r) for r in rows]


async def act_by_id(fetch: Fetch, act_id: str) -> Optional[dict[str, Any]]:
    rows = await fetch(ACT_SQL, {"act_id": act_id})
    return dict(rows[0]) if rows else None
