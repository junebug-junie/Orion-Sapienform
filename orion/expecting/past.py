"""What the menu is built from: the reads. The live service and the replay on past data run the same SQL.

``query(sql, params)`` returns rows as dicts. Nothing here writes."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from orion.expecting.menu import FINDING, MAX_WINDOW, STREAMS, STREET, Forecast, Past, street_words

Query = Callable[[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]]

MESSAGES_SQL = """
SELECT timestamp AS at FROM chat_message
WHERE role = 'user' AND coalesce(session_id, '') NOT LIKE 'orion\\_%%' AND timestamp >= %(since)s ORDER BY 1
"""
STREAM_SQL = """
SELECT source_kind, occurred_at AS at, ingested_at AS stored_at FROM temporal_self_event
WHERE source_kind = ANY(%(kinds)s) AND occurred_at >= %(since)s ORDER BY occurred_at
"""
STREAMS_BEGAN_SQL = "SELECT min(occurred_at) AS at FROM temporal_self_event WHERE occurred_at >= %(since)s"
TOPICS_SQL = """
SELECT r.referent_key AS key, m.occurred_at AS at, m.created_at AS stored_at
FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
WHERE r.referent_key NOT LIKE 'pr:%%' AND m.occurred_at >= %(since)s ORDER BY m.occurred_at
"""
ACTS_SQL = """
SELECT act_id, signal_id, actor, object_ref, test_before, opened_at, horizon_at, closed_at, outcome_value,
  outcome_source, outcome_note FROM grammar_acts
WHERE ((signal_id, actor) IN (('juniper_replied', 'hub.outreach'), ('juniper_answered', 'vision.ask'), ('promise_kept', 'hub.promise'))
   OR (signal_id = 'artifact_produced' AND actor = 'prime' AND verb = 'predict')) AND opened_at >= %(since)s
ORDER BY opened_at
"""
PROMISES_SQL = """
SELECT correlation_id AS corr, run_artifact->'reflection'->'promises_made' AS made FROM harness_turn_trace
WHERE correlation_id = ANY(%(corrs)s)
"""
ASKS_SQL = "SELECT 'orion_ask:' || ask_id AS ref, question FROM orion_ask WHERE 'orion_ask:' || ask_id = ANY(%(refs)s)"
FINDING_BETS_SQL = """
SELECT b.run_id, b.why, b.stated_p, b.deadline,
  (SELECT count(*) FROM prediction_turn_self_bet g WHERE g.faculty = 'curiosity.finding'
     AND g.status IN ('happened', 'not_happened')) AS graded
FROM curiosity_finding_bet b
WHERE b.status = 'placed' AND b.placed_at <= %(at)s AND b.deadline > %(at)s AND b.deadline <= %(until)s
"""
STREET_FORECASTS_SQL = """
SELECT expectation_id, subject_label, window_start, window_end, confidence, support_days FROM vision_percept_expectation
WHERE stream_id = 'walkway' AND status = 'open' AND window_start >= %(at)s AND window_end <= %(until)s
"""

_PROMISE_REF = re.compile(r"harness_turn_trace:([^#]+)#promises_made\[(\d+)\]")


def read_past(query: Query, state: Mapping[str, Any], *, since: datetime) -> Past:
    """``state``: Prime's saved state, for what a concern is about."""
    streams: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    for r in query(STREAM_SQL, {"kinds": [kind for _, kind, _ in STREAMS], "since": since}):
        streams[r["source_kind"]].append((r["at"], r["stored_at"]))
    topics: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    for r in query(TOPICS_SQL, {"since": since}):
        topics[r["key"]].append((r["at"], r["stored_at"]))
    acts = list(query(ACTS_SQL, {"since": since}))
    messages = [r["at"] for r in query(MESSAGES_SQL, {"since": since})]
    return Past(messages=messages, streams=dict(streams), streams_began=query(STREAMS_BEGAN_SQL, {"since": since})[0]["at"] or since,
                topics=dict(topics), acts=acts, act_words=_act_words(query, acts, state))


def _act_words(query: Query, acts: Sequence[Mapping[str, Any]], state: Mapping[str, Any]) -> dict[str, str]:
    refs = sorted({a["object_ref"] for a in acts if str(a["object_ref"] or "").startswith("orion_ask:")})
    words = {r["ref"]: str(r["question"] or "") for r in query(ASKS_SQL, {"refs": refs})} if refs else {}
    words |= {f"prime_concern:{c['concern_id']}": str(c["text"])
              for c in (*(state.get("concerns") or ()), *(state.get("concern_record") or ()))}
    promise = {a["act_id"]: _PROMISE_REF.fullmatch(str(a["test_before"] or "")) for a in acts}
    corrs = sorted({m[1] for m in promise.values() if m})
    made = {r["corr"]: r["made"] for r in query(PROMISES_SQL, {"corrs": corrs})} if corrs else {}
    about: dict[str, str] = {}
    for a in acts:
        text = words.get(a["object_ref"], "")
        if (m := promise[a["act_id"]]) and isinstance(made.get(m[1]), list) and int(m[2]) < len(made[m[1]]):
            item = made[m[1]][int(m[2])]
            text = str(item if isinstance(item, str) else next((item[k] for k in ("quote", "text", "promise") if item.get(k)), ""))
        about[a["act_id"]] = " ".join(text.split())[:240]
    return about


def read_forecasts(query: Query, at: datetime) -> list[Forecast]:
    """The yes/no chances the prediction service holds now, whose answer comes within 72 hours."""
    span = {"at": at, "until": at + MAX_WINDOW}
    out = []
    for r in query(FINDING_BETS_SQL, span):
        why = " ".join(str(r["why"] or "").split())
        if why:
            out.append(Forecast(f"{FINDING}{r['run_id']}", f"a bet I made in a curiosity run comes true: {why[:300]}",
                                round(float(r["stated_p"]), 6), int(r["graded"]), r["deadline"]))
    for r in query(STREET_FORECASTS_SQL, span):
        if words := street_words(r["subject_label"], r["window_start"], r["window_end"]):
            out.append(Forecast(f"{STREET}{r['expectation_id']}", words, round(float(r["confidence"]), 6),
                                int(r["support_days"] or 0), r["window_end"]))
    return out
