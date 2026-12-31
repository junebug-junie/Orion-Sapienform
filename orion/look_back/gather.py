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
from orion.memory.episode.name_aliases import JUNIPER_CHAT_SOURCES
from orion.prime.found import NO_LINE, NO_REASON, found_line, own_words
from orion.prime.project_concerns import project_half
from orion.schemas.intention import intention_run_id
from orion.schemas.said import words_are_junipers_sql
from orion.temporal_self.sources import REPLICA_ACTORS

Fetch = Callable[[str, Mapping[str, Any]], Awaitable[Sequence[Mapping[str, Any]]]]

MAX_AFTER = 14
MEANT_MAX, CAME_MAX, RECORD_MAX = 4000, 6000, 500
SNIPPET = 260
HELD_BACK_SUFFIX = "the words stay in my own thinking"   # orion/curiosity/self_now_gather.py, pinned by a test
PLAN_PREFIX = "curiosity_replica_plan:"
REPLY_MAX = 900
#: What code looked for that came after. An empty page says it, so it names only what the reader below really reads.
SEARCHED = {
    "concern": "a run you started for it and what that run left (a reply, a pull request, a commit), later commits in the same project, journal "
               "entries and daily letters that name it, and later acts of yours that point back to it",
    "curiosity": "journal entries that name it, later curiosity runs and questions that came back to it, other parts of you that pointed to it, "
                 "and later acts of yours that point back to it",
    "message": "later messages from Juniper in chat, journal entries that name it, other parts of you that pointed to it, and later acts of "
               "yours that point back to it",
    "painting": "the picture in the chat with Juniper, a next picture or a daydream question that started from it, journal entries that name "
                "it, other parts of you that pointed to it, and later acts of yours that point back to it",
}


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
# chat_history_log.created_at has no zone; it is UTC. Only a message Juniper typed is called hers. A prompt from
# any other source is not: a rest note is Hub's own text, sent when she presses a button, and one without a source comes from a program.
# Nor is a prompt whose speaker is somebody else, or not known to be her (orion/schemas/said.py).
_HERS = (f"source IN ({', '.join(repr(s) for s in JUNIPER_CHAT_SOURCES)}) AND coalesce(client_meta ->> 'room_claude', '') = '' "
         f"AND {words_are_junipers_sql()}")
# A turn that may be called chat with Juniper: Orion wrote first, or nobody else is known to have asked.
_WITH_HER = f"(coalesce(btrim(prompt), '') = '' OR {words_are_junipers_sql()})"
NEXT_CHAT_SQL = f"""
SELECT correlation_id, created_at, prompt FROM chat_history_log
 WHERE {_HERS} AND coalesce(btrim(prompt), '') <> '' AND created_at > %(after)s ORDER BY created_at LIMIT 3
"""
PICTURE_SQL = """
SELECT v.chain_id, v.created_at, v.chain_json ->> 'artifact_sha256' AS sha256, v.chain_json ->> 'prompt' AS prompt, v.chain_json ->> 'memory_text' AS memory_text,
       v.chain_json ->> 'description' AS description, e.event_id
  FROM temporal_self_event e JOIN reverie_visual_chain v ON v.chain_id = e.source_ref
 WHERE e.source_kind = 'visual_run' AND e.correlation_id = %(corr)s ORDER BY v.created_at LIMIT 1
"""
CHAT_NAMING_SQL = f"""
SELECT correlation_id, created_at, prompt, response FROM chat_history_log
 WHERE created_at > %(after)s AND (strpos(coalesce(response, ''), %(key)s) > 0 AND {_WITH_HER}
                                    OR strpos(coalesce(prompt, ''), %(key)s) > 0 AND {_HERS})
 ORDER BY created_at LIMIT 3
"""
# A picture is on a chat message by the hash of its file, or by the run that painted it. Only `attachments` was shown to Juniper: `attach` is
# what Orion was given to see.
SHOWN_SQL = f"""
SELECT correlation_id, created_at, response, client_meta ->> 'source' AS source FROM chat_history_log
 WHERE created_at > %(after)s AND (client_meta ->> 'run_id' = %(run)s AND client_meta ->> 'source' = 'orion_paint'
                                    OR strpos((client_meta -> 'attachments')::text, %(sha)s) > 0) AND {_WITH_HER}
 ORDER BY created_at LIMIT 3
"""
NEXT_PICTURE_SQL = """
SELECT chain_id, created_at, chain_json ->> 'prompt' AS prompt, chain_json ->> 'description' AS description
  FROM reverie_visual_chain WHERE created_at > %(after)s ORDER BY created_at LIMIT 1
"""
DAYDREAM_QUESTION_SQL = """
SELECT question_id, created_at, question FROM reverie_question
 WHERE %(ref)s = ANY(seed_refs) AND coalesce(btrim(question), '') <> '' ORDER BY created_at LIMIT 3
"""
# A concern is an id on the ledger. Its whole words are on the choice it was picked from: under the id alone, or behind the name of the
# place it came from ("a.source::<id>").
CONCERN_WORDS_SQL = """
SELECT o ->> 'text' AS text, o ->> 'detail' AS detail
  FROM personality_choice c, LATERAL jsonb_array_elements(
         CASE WHEN jsonb_typeof(c.alternatives) = 'array' THEN c.alternatives ELSE '[]'::jsonb END
         || CASE WHEN jsonb_typeof(c.chosen) = 'object' THEN jsonb_build_array(c.chosen) ELSE '[]'::jsonb END) o
 WHERE c.lane = 'prime' AND (o ->> 'key' = %(key)s OR o ->> 'key' LIKE '%%::' || %(key)s) AND c.occurred_at >= %(since)s
 ORDER BY length(coalesce(o ->> 'text', '')) DESC, c.occurred_at DESC LIMIT 1
"""
# Prime names what woke it with the first words of the concern. Used only when no choice kept them.
CONCERN_QUOTED_SQL = """
SELECT outcome_note AS note FROM grammar_acts
 WHERE actor = 'prime' AND verb = 'infer' AND opened_at >= %(since)s AND opened_at < %(now)s AND strpos(outcome_note, %(key)s || ' ''') > 0
 ORDER BY opened_at LIMIT 1
"""
PROJECTS_SQL = "SELECT project_id, title, why FROM orion_project"
# The work on a concern is two acts of their own: Prime's take-on, and the run it started.
CARRIED_SQL = """
SELECT act_id, actor, correlation_id, closed_at, outcome_note FROM grammar_acts
 WHERE verb = 'make' AND opened_at >= %(after)s AND object_ref = ANY(%(refs)s::text[]) ORDER BY opened_at
"""
RUN_END_SQL = "SELECT terminal FROM durable_run_workflow WHERE run_id = %(run)s"
LETTER_REPLY_SQL = """
SELECT i.correlation_id, i.stored_at, i.reply_text, l.letter_date, l.created_at AS letter_at, l.emailed_at
  FROM orion_letter_input i LEFT JOIN orion_day_letter l ON l.letter_date = i.used_by_letter_date WHERE i.correlation_id = %(corr)s
"""
STEP_SQL = "SELECT step_id, project_id, closed_at, artifact, note FROM orion_project_step WHERE correlation_id = %(corr)s"
STEPS_AFTER_SQL = """
SELECT step_id, closed_at, note FROM orion_project_step
 WHERE project_id = %(project)s AND closed_at > %(after)s AND closed_at < %(now)s AND artifact IS NOT NULL ORDER BY closed_at LIMIT 2
"""
CHAT_REPLY_SQL = """
SELECT correlation_id, created_at, session_id, response FROM chat_history_log
 WHERE correlation_id = %(corr)s AND coalesce(btrim(response), '') <> '' ORDER BY created_at LIMIT 1
"""
NEXT_IN_CHAT_SQL = f"""
SELECT correlation_id, created_at, prompt FROM chat_history_log
 WHERE {_HERS} AND session_id = %(session)s AND created_at > %(after)s AND coalesce(btrim(prompt), '') <> '' ORDER BY created_at LIMIT 1
"""
MERGED_SQL = """
SELECT event_id, (payload_json ->> 'merged_at')::timestamptz AS at FROM temporal_self_event
 WHERE source_kind IN ('chore', 'letter_chore') AND payload_json ->> 'pr_url' = %(url)s AND payload_json ->> 'merged_at' <> ''
 ORDER BY occurred_at LIMIT 1
"""
# caused: this act -> the later one. cites: the citing act -> this one.
LINKS_SQL = f"""
SELECT g.act_id, g.actor, g.verb, g.opened_at, l.kind
  FROM act_links l JOIN grammar_acts g
    ON (l.kind = 'caused' AND l.from_act_id = ANY(%(acts)s::text[]) AND g.act_id = l.to_act_id)
    OR (l.kind = 'cites' AND l.to_act_id = ANY(%(acts)s::text[]) AND g.act_id = l.from_act_id)
 WHERE (l.from_act_id = ANY(%(acts)s::text[]) OR l.to_act_id = ANY(%(acts)s::text[]))
   AND g.act_id <> ALL(%(acts)s::text[]) AND g.opened_at > %(after)s AND g.actor <> ALL(%(replica)s)
   AND coalesce(g.object_ref, '') NOT LIKE '{PLAN_PREFIX}%%'
 ORDER BY g.opened_at LIMIT 5
"""

# --- words ----------------------------------------------------------------------------------------------------------------

_MARK_RE = re.compile(
    r"\brealized[_ ]nats\b|\boutcome[_ ]value\b|\bsurprise[_ ]nats\b|\bsurprise[_ ]kind\b|\bsurprisal\b|\bnats\b|\bn_(?:tested|moved|formed)\b"
    r"|\bact_downstream_use\b|\boutput_used\b|\bunused\s*:|\bused\s*:|\bused\s*=|no other organ used it|\bpredicted\s*[:=]|\bpredicted \d"
    r"|\bproduced\s*[=:]|\bproduced nothing\b|\bnot_produced\b|\bverdict\s*[=:]|\bcarried\s*:|\bnot carried\b|\d tool calls?\b|\btool calls\b[^.;\n]{0,20}:\s*\d"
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


async def _links(fetch: Fetch, acts: Sequence[str], after: datetime) -> list[Rec]:
    rows = await fetch(LINKS_SQL, {"acts": list(acts), "after": after, "replica": list(REPLICA_ACTORS)})
    return [(r["opened_at"], f"act:{r['act_id']}",
             ("A later act of yours came from it: " if r["kind"] == "caused" else "A later act of yours pointed back to it: ")
             + f"{r['actor']} {r['verb']}") for r in rows]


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
    shown = {"after": v["created_at"], "run": str(act["object_ref"] or "").partition(":")[2], "sha": v["sha256"] or None}
    for r in await fetch(SHOWN_SQL, shown):
        after.append((r["created_at"], f"chat_turn:{r['correlation_id']}", "The picture was put in the chat with Juniper."
                      if r["source"] == "orion_paint" else f'You showed it to Juniper in chat: "{cut(r["response"], 350)}"'))
        after += [(n["created_at"], f"chat_turn:{n['correlation_id']}", f'Juniper\'s next message in chat: "{cut(n["prompt"], 350)}"')
                  for n in (await fetch(NEXT_CHAT_SQL, {"after": r["created_at"]}))[:1]]
    # A picture starts from the last one's description, unless that was broken off. The words of the prompt say which.
    after += [(r["created_at"], f"picture:{r['chain_id']}", "Your next picture started from what this one shows."
               + (f" It came out as: {cut(r['description'], 300)}" if r["description"] else ""))
              for r in await fetch(NEXT_PICTURE_SQL, {"after": v["created_at"]}) if str(v["description"]).strip()[:80] in str(r["prompt"] or "")]
    after += [(r["created_at"], f"reverie_question:{r['question_id']}", f"A daydream question of yours started from it: {cut(r['question'], 300)}")
              for r in await fetch(DAYDREAM_QUESTION_SQL, {"ref": f"reverie_visual_chain:{chain}"})]
    for r in await fetch(CHAT_NAMING_SQL, {"after": v["created_at"], "key": chain}):
        text = r["response"] if chain in str(r["response"] or "") else r["prompt"]
        after.append((r["created_at"], f"chat_turn:{r['correlation_id']}", f'It came up in chat with Juniper: "{around(str(text), chain)}"'))
    return meant, f"What the picture shows, in a describer's words: {cut(v['description'], 1500)}", after


#: What the page says of two ends of a run. scripts/report_look_back.py splits the answers by them.
MERGED, BROKE_OFF = "was merged.", "ended before it finished."
_PULL = re.compile(r"^pull request (https://\S+/pull/(\d+))")
# A chore, a letter fix and its check end with a line of Orion's own. The close note keeps it behind the word code gave it.
# On a letter fix Hub can overrule that line, and then the words are Hub's (services/orion-hub/scripts/letter_verify_desk.py).
_OVERRULED = "it said fixed, but"
_LAST_LINE = re.compile(r"^(?:nothing to fix|blocked|verified fixed|still broken|not deployed \(attempt \d+\)): (.+)$", re.DOTALL)


def end_words(note: Optional[str]) -> str:
    """What Orion wrote at the end of a run, from the take-on's close note, without the word code put in front."""
    line = _LAST_LINE.match(note or "")
    said = (own_words(note) or (line.group(1) if line else "")).removeprefix(NO_LINE).strip()
    return "" if said == NO_REASON or said.startswith(_OVERRULED) else said


def _commit(note: Any) -> str:
    title = cut(str(note or "").removeprefix("commit: ").strip('"'), RECORD_MAX)
    return f'a commit, "{title}"' if title else "a commit"


async def _work(fetch: Fetch, act: Mapping[str, Any], key: str) -> Sequence[Mapping[str, Any]]:
    return await fetch(CARRIED_SQL, {"after": act["opened_at"], "refs": [f"intention:{key}", f"durable_run:{intention_run_id(key)}"]})


async def work_of(fetch: Fetch, act: Mapping[str, Any]) -> list[str]:
    """The acts that were the work on a concern. Code's marks on them are marks of the act Orion is asked about."""
    key = str(act["object_ref"] or "").partition(":")[2]
    return [a["act_id"] for a in await _work(fetch, act, key)] if key and (act["actor"], act["verb"]) == ("prime", "predict") else []


async def _carried(fetch: Fetch, act: Mapping[str, Any], key: str) -> tuple[list[Rec], list[str], str]:
    """(what the work on a concern left and what came of that, the ids it is named by, a line on the run when there is none or it still goes on).
    Facts and Orion's words only: whether code counted the run as carried or as having produced something is a mark."""
    run = intention_run_id(key)
    acts = await _work(fetch, act, key)
    if not acts:
        return [], [], "No run was started for it."
    took, ran = next((a for a in acts if a["actor"] == "prime"), None), next((a for a in acts if a["actor"] != "prime"), None)
    out = await _links(fetch, [a["act_id"] for a in acts], act["opened_at"])
    names = [run, *(a["act_id"] for a in acts)]
    if ran is None:
        return out, names, "You took it on, but no run was started for it."
    if ran["closed_at"] is None:
        return out, names, "The run you started for it has not ended yet."
    ended = ran["closed_at"]
    state = await fetch(RUN_END_SQL, {"run": run})
    if state and state[0]["terminal"] not in (None, "completed"):
        out.append((ended, f"durable_run:{run}", f"You took it on, and the run you started for it {BROKE_OFF}"))
    note, corr = str((took or {}).get("outcome_note") or ""), str(ran["correlation_id"] or "")
    said = end_words(note)

    pull = _PULL.match(note)
    if pull:
        url, number = pull.groups()
        names += [url, f"#{number}"]
        out.append((ended, f"pull_request:{number}", f"The run opened a pull request: {url}"))
        out += [(m["at"], str(m["event_id"]), f"Pull request {number} {MERGED}") for m in await fetch(MERGED_SQL, {"url": url})]
    if corr:
        names.append(corr)
        for r in await fetch(LETTER_REPLY_SQL, {"corr": corr}):
            said = said or found_line(r["reply_text"]) or r["reply_text"]
            out.append((r["stored_at"], f"letter_input:{r['correlation_id']}", "What the run wrote was kept for your next daily letter."))
            if r["letter_at"]:
                out.append((r["letter_at"], f"day_letter:{r['letter_date']}", f"Your daily letter for {r['letter_date']} was written with it at hand"
                            + (f", and mailed to Juniper on {when(r['emailed_at'])}." if r["emailed_at"] else ".")))
        for r in await fetch(STEP_SQL, {"corr": corr}):
            out.append((r["closed_at"], f"project_step:{r['step_id']}", f"The run left {_commit(r['note'])}, in a project of yours." if r["artifact"]
                        else "The run was a step in a project of yours. It left no commit."))
        for r in await fetch(CHAT_REPLY_SQL, {"corr": corr}):
            said = said or found_line(r["response"]) or r["response"]
            out.append((r["created_at"], f"chat_turn:{r['correlation_id']}", "What the run wrote was put in your chat with Juniper."))
            out += [(n["created_at"], f"chat_turn:{n['correlation_id']}", f'Juniper\'s next message in that chat: "{cut(n["prompt"], 350)}"')
                    for n in await fetch(NEXT_IN_CHAT_SQL, {"session": r["session_id"], "after": r["created_at"]})]
    if said and took:
        out.append((ended, f"act:{took['act_id']}", f'What you wrote at the end of the run: "{cut(without_marks(said), REPLY_MAX)}"'))
    return out, names, ""


async def _concern(fetch: Fetch, act: Mapping[str, Any], now: datetime) -> tuple[str, str, list[Rec]]:
    key = str(act["object_ref"] or "").partition(":")[2]
    if not key:
        raise NoFacts("concern_no_words")
    since = act["opened_at"] - timedelta(days=30)
    rows = await fetch(CONCERN_WORDS_SQL, {"key": key, "since": since})
    words = concern_words(rows[0] if rows else None)
    # A concern about a project has the project's half in its id (orion/prime/project_concerns.py).
    project = next((p for p in await fetch(PROJECTS_SQL, {}) if project_half(p["project_id"]) == key[:8]), None)
    if not words and project:
        words = ": ".join(x for x in (str(project["title"] or "").strip(), str(project["why"] or "").strip()) if x)
    if not words:
        for r in await fetch(CONCERN_QUOTED_SQL, {"key": key, "since": since, "now": now}):
            told = re.search(re.escape(key) + r" '(.+?)'(?= \||[,;]|$)", r["note"])
            words = f"{told.group(1)} … (only the start of the words was kept)" if told else ""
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
    after, names, line = await _carried(fetch, act, key)
    came = f"{came}\n{line}".strip()
    if project:
        after += [(r["closed_at"], f"project_step:{r['step_id']}", f"The same project went on: {_commit(r['note'])}.")
                  for r in await fetch(STEPS_AFTER_SQL, {"project": project["project_id"], "after": act["closed_at"] or act["opened_at"], "now": now})]
    return words, came, after + await _journal(fetch, [key, *names], act["opened_at"], now)


_READERS = {"concern": _concern, "curiosity": _curiosity, "message": _message, "painting": _painting}


async def build_sheet(fetch: Fetch, act: Mapping[str, Any], *, now: datetime) -> SheetV1:
    """The facts of one act, or ``NoFacts``."""
    if act["actor"] in REPLICA_ACTORS or str(act["object_ref"] or "").startswith(PLAN_PREFIX):
        raise NoFacts("not_an_act_that_can_be_asked_about")
    family = FAMILIES.get((act["actor"], act["verb"]))
    if family is None or str(act["goal_ref"] or "").startswith("want:"):
        raise NoFacts("not_an_act_that_can_be_asked_about")
    meant, came, after = await _READERS[family](fetch, act, now)
    after += await _links(fetch, [act["act_id"]], act["opened_at"])
    seen: dict[str, Rec] = {}
    for at, ref, text in sorted(after, key=lambda r: (_aware(r[0]), r[1])):
        if not has_mark(text) and ref not in seen:   # a record that quotes a mark is left out whole
            seen[ref] = (at, ref, text)
    records = [AfterRecordV1(n=i, ref=ref, at=when(at), text=cut(text, RECORD_MAX + 2 * SNIPPET))
               for i, (at, ref, text) in enumerate(list(seen.values())[:MAX_AFTER], 1)]
    meant, came = without_marks(meant), without_marks(came)
    return SheetV1(kind=FAMILY_WORDS[family], when=when(act["opened_at"]),
                   meant=meant if len(meant) <= MEANT_MAX else meant[:MEANT_MAX].rsplit(" ", 1)[0] + " … (longer on record)",
                   came=came if len(came) <= CAME_MAX else came[:CAME_MAX].rsplit(" ", 1)[0] + " … (longer on record)", after=records,
                    searched=SEARCHED[family])


async def eligible_acts(fetch: Fetch, now: datetime) -> list[dict[str, Any]]:
    """Every act of the four families that is 3 to 10 days old and carried no want."""
    rows = await fetch(ELIGIBLE_SQL, {"lo": now - timedelta(days=MAX_AGE_DAYS), "hi": now - timedelta(days=MIN_AGE_DAYS)})
    return [dict(r) for r in rows]


async def act_by_id(fetch: Fetch, act_id: str) -> Optional[dict[str, Any]]:
    rows = await fetch(ACT_SQL, {"act_id": act_id})
    return dict(rows[0]) if rows else None
