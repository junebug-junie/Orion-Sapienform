"""Expecting: the menu, the placed guesses and their settler (mind design step 3).

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md (PR #5885). UNDERSTANDING_EXPECTING_ENABLED, off by default: the
replay of 2026-12-24 said that guesses made with the picture do not beat the usual rate.

orion-durable-runs asks the model, after a run stored a picture: GET the menu here, ask twice (with the picture and without it), and place
the answers here. This module settles each guess after its deadline, from stored rows only. No model decides who was right.

* An open act is settled by the act ledger's own close (orion/grammar/act_ledger.py). "expired" and void say nothing: unknown.
* Everything else: a row in the window means it happened. A quiet stream means it did NOT happen. Unknown needs separate proof that the
  thing could not have been seen; the one proof stored today is the laptop camera's off switch.
* What nobody could settle in EXPIRY after its deadline closes as unknown, not as wrong.

Nothing is published and no other service's table is written, so nothing of this reaches Orion's now, Prime or attention."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from app.store import JUNIPER_MESSAGE_SQL
from orion.expecting.menu import STREAMS, Past, act_result, build_menu, wait_for
from orion.expecting.words import WORDS, stated_chance, surprise, weight
from orion.grammar.reply_base_rate import BASE_RATE_DAYS, BASE_RATE_TZ
from orion.schemas.expecting import (
    ExpectationMenuRequestV1, ExpectationMenuV1, ExpectationPairV1, ExpectationPlacedV1, ExpectationPlaceRequestV1,
)

logger = logging.getLogger("orion-prediction.mind_expectations")

TABLES = {
    "mind_expectation": ("expectation_id", "pair_id", "run_id", "version_id", "picture_shown", "item_key", "family", "item_text", "act_id",
                         "orion_can_cause", "usual", "usual_n", "word", "stated_p", "reason", "claims", "model_id", "placed_at", "deadline"),
    "mind_expectation_result": ("expectation_id", "result", "unknown_why", "seen_ref", "surprise", "weight", "settled_at"),
}
MAX_PER_RUN = 3  # guesses placed by one run; each has its comparison beside it
LOOK_BACK = timedelta(days=BASE_RATE_DAYS + 5)
EXPIRY = timedelta(days=7)
SETTLE_LIMIT = 100
SETTLE_SEC = 300.0
READ_TIMEOUT_MS = 10_000
CAMERA_OF = {"office_session": "carbon"}  # orion/vision/camera_switch.py: the only camera with an off switch
CAMERA_OFF_SHARE = 0.5  # off for at least this part of the window: an empty window proves nothing

# the score (the replay's rules, written before any score was read)
MIN_COUNTED, ALPHA, MIN_USEFUL_GAIN, TEST_LAG_DAYS = 100, 0.05, 0.02, 2

_LOCK = "SELECT pg_advisory_xact_lock(hashtext('mind_expectation'))"
_MESSAGES = f"SELECT timestamp AS at FROM chat_message WHERE {JUNIPER_MESSAGE_SQL} AND timestamp > %s ORDER BY 1"
_EVENTS = """SELECT source_kind, occurred_at AS at, ingested_at AS stored_at FROM temporal_self_event
WHERE source_kind = ANY(%s) AND occurred_at > %s ORDER BY occurred_at"""
_EVENTS_BEGAN = "SELECT min(occurred_at) AS at FROM temporal_self_event"
_KIND_BEGAN = "SELECT min(occurred_at) AS at FROM temporal_self_event WHERE source_kind = %s"
_TOPICS = """SELECT r.referent_key AS key, m.occurred_at AS at, m.created_at AS stored_at
FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
WHERE r.referent_key NOT LIKE 'pr:%%' AND m.occurred_at > %s ORDER BY m.occurred_at"""
_ACT_COLUMNS = "act_id, signal_id, actor, object_ref, test_before, opened_at, horizon_at, closed_at, outcome_value, outcome_source, outcome_note"
_ACTS = f"""SELECT {_ACT_COLUMNS} FROM grammar_acts
WHERE (signal_id, actor) IN (('juniper_replied', 'hub.outreach'), ('juniper_answered', 'vision.ask'), ('promise_kept', 'hub.promise'))
   AND horizon_at IS NOT NULL AND opened_at > %s
   OR signal_id = 'artifact_produced' AND actor = 'prime' AND verb = 'predict' AND horizon_at IS NOT NULL AND opened_at > %s
ORDER BY opened_at"""
_ASKS = "SELECT 'orion_ask:' || ask_id AS ref, question FROM orion_ask WHERE ask_id = ANY(%s)"
_PROMISES = """SELECT correlation_id AS corr, run_artifact->'reflection'->'promises_made' AS made FROM harness_turn_trace
WHERE correlation_id = ANY(%s)"""
_PROMISE_REF = re.compile(r"harness_turn_trace:([^#]+)#promises_made\[(\d+)\]")

_OPEN = """SELECT e.item_key, e.claims FROM mind_expectation e
WHERE e.picture_shown AND NOT EXISTS (SELECT 1 FROM mind_expectation_result r WHERE r.expectation_id = e.expectation_id)"""
_OF_RUN = "SELECT expectation_id FROM mind_expectation WHERE run_id = %s AND picture_shown ORDER BY expectation_id"
_INSERT = {t: f"INSERT INTO {t} ({', '.join(c)}) VALUES ({', '.join(['%s'] * len(c))}) ON CONFLICT (expectation_id) DO NOTHING"
           for t, c in TABLES.items()}
_DUE = """SELECT e.* FROM mind_expectation e
WHERE e.deadline < %s AND NOT EXISTS (SELECT 1 FROM mind_expectation_result r WHERE r.expectation_id = e.expectation_id)
ORDER BY e.deadline, e.pair_id LIMIT %s"""
_ACT = f"SELECT {_ACT_COLUMNS} FROM grammar_acts WHERE act_id = %s"
# Named by the chronicle's own event when it has one, so that a new claim can cite what settled the guess.
_SEEN_MESSAGE = f"""SELECT coalesce((SELECT e.event_id FROM temporal_self_event e WHERE e.source_kind = 'chat_turn'
    AND e.correlation_id = m.correlation_id ORDER BY e.occurred_at LIMIT 1), 'chat_message:' || m.id) AS ref
FROM (SELECT id, correlation_id, timestamp FROM chat_message
      WHERE {JUNIPER_MESSAGE_SQL} AND timestamp > %s AND timestamp <= %s ORDER BY timestamp LIMIT 1) m"""
_SEEN_EVENT = """SELECT event_id AS ref FROM temporal_self_event
WHERE source_kind = %s AND occurred_at > %s AND occurred_at <= %s AND ingested_at <= %s ORDER BY occurred_at LIMIT 1"""
_SEEN_TOPIC = """SELECT 'memory_episode:' || m.memory_id::text AS ref FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
WHERE r.referent_key = %s AND m.occurred_at > %s AND m.occurred_at <= %s AND m.created_at <= %s ORDER BY m.occurred_at LIMIT 1"""
_SWITCHES = """SELECT occurred_at AS at, payload_json->>'state' AS state FROM temporal_self_event
WHERE source_kind = 'camera_switch' AND payload_json->>'stream_id' = %s AND occurred_at <= %s ORDER BY occurred_at"""
_PAIRS = """SELECT e.*, r.result, r.weight, r.settled_at FROM mind_expectation e LEFT JOIN mind_expectation_result r USING (expectation_id)
WHERE e.placed_at > %s ORDER BY e.placed_at, e.pair_id"""
_ONE_VERSION = "SELECT e.*, r.result, r.unknown_why, r.seen_ref, r.surprise, r.weight, r.settled_at FROM mind_expectation e " \
               "LEFT JOIN mind_expectation_result r USING (expectation_id) WHERE e.version_id = %s ORDER BY e.pair_id, e.picture_shown DESC"


def _id(prefix: str, *parts: Any) -> str:
    return prefix + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def off_share(switches: Sequence[Mapping[str, Any]], lo: datetime, hi: datetime) -> float:
    """How much of (lo, hi] the camera was switched off, from its notes in time order."""
    off, since = timedelta(0), None
    for at, state in [(s["at"], s["state"]) for s in switches] + [(hi, "on")]:
        at = min(at, hi)
        if state == "off" and since is None:
            since = at
        elif state == "on" and since is not None:
            off += max(timedelta(0), at - max(since, lo))
            since = None
    return off / (hi - lo) if hi > lo else 0.0


class MindExpectations:
    def __init__(self, store: Any, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.store, self.clock = store, clock
        self.last_pass: dict[str, Any] = {}
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------------------------------ the menu
    def _reads(self, conn: Any, sql: str, *args: Any) -> list[dict[str, Any]]:
        return list(conn.execute(sql, args).fetchall())

    def read_past(self, at: datetime, concerns: Mapping[str, str] = {}) -> Past:
        since = at - LOOK_BACK
        with self.store.pool.connection() as conn, conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
            began = {}
            whole = self._reads(conn, _EVENTS_BEGAN)[0]["at"]
            for kind, (_, can) in STREAMS.items():
                # What Orion does counts from its first step: before that it could not happen.
                start = self._reads(conn, _KIND_BEGAN, kind)[0]["at"] if can else whole
                if start is not None:
                    began[kind] = start
            streams: dict[str, list] = defaultdict(list)
            for r in self._reads(conn, _EVENTS, list(STREAMS), since):
                streams[r["source_kind"]].append((r["at"], r["stored_at"]))
            topics: dict[str, list] = defaultdict(list)
            for r in self._reads(conn, _TOPICS, since):
                topics[r["key"]].append((r["at"], r["stored_at"]))
            acts = self._reads(conn, _ACTS, since, since)
            words = self._act_words(conn, [a for a in acts if a["closed_at"] is None], concerns)
            messages = [r["at"] for r in self._reads(conn, _MESSAGES, since)]
        return Past(messages=messages, streams=streams, streams_began=began, topics=topics, acts=acts, act_words=words)

    def _act_words(self, conn: Any, acts: Sequence[Mapping[str, Any]], concerns: Mapping[str, str]) -> dict[str, str]:
        """What each open act is about: the question asked, the promise made, the concern taken on. None found: it is not offered."""
        promised = {a["act_id"]: m for a in acts if (m := _PROMISE_REF.fullmatch(str(a["test_before"] or "")))}
        asked = [str(a["object_ref"]).removeprefix("orion_ask:") for a in acts if str(a["object_ref"] or "").startswith("orion_ask:")]
        made = {r["corr"]: r["made"] for r in self._reads(conn, _PROMISES, sorted({m[1] for m in promised.values()}))} if promised else {}
        words = {r["ref"]: str(r["question"] or "") for r in self._reads(conn, _ASKS, asked)} if asked else {}
        out: dict[str, str] = {}
        for a in acts:
            ref = str(a["object_ref"] or "")
            text = words.get(ref) or concerns.get(ref) or ""
            if a["act_id"] in promised:
                m = promised[a["act_id"]]
                rows, place = made.get(m[1]), int(m[2])
                row = rows[place] if isinstance(rows, list) and place < len(rows) else None
                text = str(next((row[k] for k in ("quote", "text", "promise") if row.get(k)), "") if isinstance(row, Mapping) else row or "")
            if text.strip():
                out[a["act_id"]] = " ".join(text.split())[:240]
        return out

    def menu(self, request: ExpectationMenuRequestV1) -> ExpectationMenuV1:
        at = self.clock()
        with self.store.pool.connection() as conn:
            placed = self._reads(conn, _OF_RUN, request.run_id)
            busy = {r["item_key"] for r in self._reads(conn, _OPEN)}
        if placed:
            return ExpectationMenuV1(at=at, already_placed=len(placed))
        past = self.read_past(at, request.concerns)
        return ExpectationMenuV1(at=at, last_message_at=past.messages[-1] if past.messages else None,
                                 items=build_menu(past, at, open_keys=busy, picture_words=request.picture_words))

    # ------------------------------------------------------------------------------------------ placing
    def place(self, request: ExpectationPlaceRequestV1) -> ExpectationPlacedV1:
        """At most MAX_PER_RUN things, each as two rows. A run that restarts places nothing twice: its first set stands.

        A thing counts when either answer gave a word, whichever it was: choosing by the picture's answer alone would favour it. The order
        is drawn from the run id, so the top of the menu is not asked about every time."""
        skipped: Counter[str] = Counter()
        with self.store.pool.connection() as conn, conn.transaction():
            conn.execute(_LOCK)
            if done := self._reads(conn, _OF_RUN, request.run_id):
                return ExpectationPlacedV1(expectation_ids=[r["expectation_id"] for r in done], skipped={"already_placed": len(done)})
            now = self.clock()
            opened = self._reads(conn, _OPEN)
            busy_items = {r["item_key"] for r in opened}
            busy_claims = {c["root_claim_id"] for r in opened for c in r["claims"]}
            ids: list[str] = []
            for pair in sorted(request.pairs, key=lambda p: _id("", request.run_id, p.item.key)):
                why = self._refuse(pair, now, busy_items, busy_claims, len(ids))
                if why:
                    skipped[why] += 1
                    continue
                busy_items.add(pair.item.key)
                busy_claims |= {c.root_claim_id for c in pair.with_picture.claims}
                ids.append(self._insert_pair(conn, request, pair, now))
        logger.info("mind_expectations_placed run=%s placed=%s skipped=%s", request.run_id, len(ids), dict(skipped))
        return ExpectationPlacedV1(expectation_ids=ids, skipped=dict(skipped))

    @staticmethod
    def _refuse(pair: ExpectationPairV1, now: datetime, busy_items: set[str], busy_claims: set[str], placed: int) -> Optional[str]:
        if pair.with_picture.word == pair.without_picture.word == "none":
            return "as_usual"
        if pair.item.deadline <= now:
            return "too_late"
        if pair.item.key in busy_items:
            return "already_open"
        if any(c.root_claim_id in busy_claims for c in pair.with_picture.claims):
            return "claim_in_an_open_guess"  # one at a time, so that a claim's results come one after another
        return "cap" if placed >= MAX_PER_RUN else None

    def _insert_pair(self, conn: Any, request: ExpectationPlaceRequestV1, pair: ExpectationPairV1, now: datetime) -> str:
        item, pair_id = pair.item, _id("mp_", request.run_id, pair.item.key)
        for shown, guess in ((True, pair.with_picture), (False, pair.without_picture)):
            row = {"expectation_id": _id("mx_", pair_id, shown), "pair_id": pair_id, "run_id": request.run_id, "version_id": request.version_id,
                   "picture_shown": shown, "item_key": item.key, "family": item.family, "item_text": item.text, "act_id": item.act_id,
                   "orion_can_cause": item.orion_can_cause, "usual": item.usual, "usual_n": item.usual_n, "word": guess.word,
                   "stated_p": stated_chance(item.usual, guess.word), "reason": guess.why or None,
                   # The comparison saw no claim. A guess of "as usual" rests on none either.
                   "claims": json.dumps([c.model_dump() for c in guess.claims] if shown and guess.word != "none" else []),
                   "model_id": request.model_id, "placed_at": now, "deadline": item.deadline}
            conn.execute(_INSERT["mind_expectation"], [row[c] for c in TABLES["mind_expectation"]])
        return _id("mx_", pair_id, True)

    # ------------------------------------------------------------------------------------------ settling
    def _outcome(self, conn: Any, row: Mapping[str, Any]) -> Optional[tuple[str, Optional[str], Optional[str]]]:
        """(result, why unknown, what was seen), or None: not known yet."""
        lo, hi, family = row["placed_at"], row["deadline"], row["family"]
        if row["act_id"]:
            act = self._reads(conn, _ACT, row["act_id"])
            closed = act_result(act[0]) if act else None
            return None if closed is None else (closed[0], closed[1], row["act_id"])
        stored_by = hi + wait_for(family)
        if family == "juniper_message":
            seen = self._reads(conn, _SEEN_MESSAGE, lo, hi)
        elif family.startswith("topic:"):
            seen = self._reads(conn, _SEEN_TOPIC, family.removeprefix("topic:"), lo, hi, stored_by)
        elif family in STREAMS:
            seen = self._reads(conn, _SEEN_EVENT, family, lo, hi, stored_by)
        else:
            return "unknown", f"no settler for {family}", None
        if seen:
            return "happened", None, seen[0]["ref"]
        if family in CAMERA_OF and off_share(self._reads(conn, _SWITCHES, CAMERA_OF[family], hi), lo, hi) >= CAMERA_OFF_SHARE:
            return "unknown", "the camera was switched off for at least half of the window", None
        return "did_not_happen", None, None

    def settle_due(self) -> dict[str, Any]:
        now = self.clock()
        counts: Counter[str] = Counter()
        self.last_error = None
        with self.store.pool.connection() as conn:
            due = self._reads(conn, _DUE, now, SETTLE_LIMIT)
        for row in due:
            if now < row["deadline"] + wait_for(row["family"]):
                counts["waiting"] += 1
                continue
            try:
                with self.store.pool.connection() as conn, conn.transaction():
                    conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
                    found = self._outcome(conn, row)
            except Exception as exc:  # noqa: BLE001 -- it could not be read: it waits, and closes as unknown in the end
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("mind_expectation_unread id=%s err=%s", row["expectation_id"], self.last_error)
                found = None
            if found is None:
                if now < row["deadline"] + EXPIRY:
                    counts["waiting"] += 1
                    continue
                found = ("unknown", "nobody could settle it in 7 days", None)
            result, why, seen = found
            known = result != "unknown"
            happened = result == "happened"
            values = {"expectation_id": row["expectation_id"], "result": result, "unknown_why": why, "seen_ref": seen,
                      "surprise": surprise(row["stated_p"], happened) if known else None,
                      "weight": weight(row["usual"], row["stated_p"], happened) if known else None, "settled_at": now}
            with self.store.pool.connection() as conn:
                conn.execute(_INSERT["mind_expectation_result"], [values[c] for c in TABLES["mind_expectation_result"]])
            counts[result] += 1
        self.last_pass = {"at": now, "due": len(due), "counts": dict(counts), "error": self.last_error}
        if set(counts) - {"waiting"}:
            logger.info("mind_expectations_settled %s", dict(counts))
        return self.last_pass

    # ------------------------------------------------------------------------------------------ reading
    def of_version(self, version_id: str) -> list[dict[str, Any]]:
        with self.store.pool.connection() as conn:
            return self._reads(conn, _ONE_VERSION, version_id)

    def report(self, days: int) -> dict[str, Any]:
        with self.store.pool.connection() as conn:
            rows = self._reads(conn, _PAIRS, self.clock() - timedelta(days=days))
        return {"days": days, "replay": "2026-12-24, 147 past moments: no. Guesses made with the picture did not beat the usual rate.",
                **score(rows)}


# ---------------------------------------------------------------------------------------------- the score

def groups_of(pairs: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Results of one family whose windows overlap are one result: counted apart they gave false passes 9 to 13% of the time."""
    by_family: dict[str, list] = defaultdict(list)
    for p in pairs:
        by_family[p["family"]].append(p)
    out: list[list[Mapping[str, Any]]] = []
    for members in by_family.values():
        end = None
        for p in sorted(members, key=lambda p: (p["placed_at"], p["deadline"])):
            if end is None or p["placed_at"] >= end:
                out.append([p])
                end = p["deadline"]
            else:
                out[-1].append(p)
                end = max(end, p["deadline"])
    return out


def _day_test(better: Mapping[str, list[float]], worse: Mapping[str, list[float]]) -> dict[str, Any]:
    """backtest.paired_win_p over Denver days, on the mean loss of each day."""
    import numpy as np
    from scipy import stats

    from app.backtest import paired_gap, paired_win_p

    days = sorted(better)
    a, b = (np.array([sum(x[d]) / len(x[d]) for d in days], dtype=float) for x in (better, worse))
    p, n = paired_win_p(a, b, TEST_LAG_DAYS)
    gap, se, _ = paired_gap(a, b, TEST_LAG_DAYS)
    if gap is None or se is None or p is None:
        return {"days": n, "gain_per_result": None, "p": None, "gain_at_most": None}
    return {"days": n, "gain_per_result": round(-gap, 4), "p": round(p, 4),
            "gain_at_most": round(-gap + float(stats.t.ppf(1 - ALPHA, df=n - 1)) * se, 4)}


def _tests(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups = groups_of(pairs)
    loss: dict[str, dict[str, list[float]]] = {k: defaultdict(list) for k in ("with", "without", "usual", "always_more")}
    word_of = {"with": lambda p: p["with"]["word"], "without": lambda p: p["without"]["word"], "usual": lambda p: "none",
               "always_more": lambda p: "more"}
    for g in groups:
        day = g[0]["placed_at"].astimezone(ZoneInfo(BASE_RATE_TZ)).date().isoformat()
        for arm, of in word_of.items():
            # The surprise, never below zero: the paired test takes the size of each number, so a signed one (minus the weight) breaks it.
            loss[arm][day].append(sum(surprise(stated_chance(p["usual"], of(p)), p["happened"]) for p in g) / len(g))
    out: dict[str, Any] = {"counted": len(groups)}
    if len(loss["with"]) >= 2:
        out |= {"picture_against_no_picture": _day_test(loss["with"], loss["without"]),
                "picture_against_usual": _day_test(loss["with"], loss["usual"]),
                "no_picture_against_usual": _day_test(loss["without"], loss["usual"]),
                # The usual rates ran low in the replay (44% expected, 51% happened). A picture that only says "more" must get no credit.
                "picture_against_always_more": _day_test(loss["with"], loss["always_more"])}
    return out


def verdict(main: Mapping[str, Any]) -> str:
    if main["counted"] < MIN_COUNTED or "picture_against_usual" not in main:
        return f"unclear: {main['counted']} counted results, {MIN_COUNTED} needed"
    tests = [main[k] for k in ("picture_against_no_picture", "picture_against_usual", "picture_against_always_more")]
    if any(t["p"] is None for t in tests):
        return "unclear: too few days"
    if all(t["p"] <= ALPHA for t in tests):
        return "yes: better with the picture than without it, better than the usual rate, and better than always saying more"
    if any(t["gain_at_most"] < MIN_USEFUL_GAIN for t in tests[:2]):
        return "no: a useful gain is ruled out"
    return "unclear: neither shown nor ruled out"


def score(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``rows``: both rows of each guess, with their result or None."""
    arms: dict[str, dict[bool, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        arms[r["pair_id"]][bool(r["picture_shown"])] = r
    whole = [a for a in arms.values() if len(a) == 2]
    settled = [{**a[True], "with": a[True], "without": a[False], "happened": a[True]["result"] == "happened"}
               for a in whole if a[True]["result"] not in (None, "unknown")]
    main = [p for p in settled if not p["orion_can_cause"]]
    own = [p for p in settled if p["orion_can_cause"]]
    shown = [a[True] for a in whole]
    done = [r for r in shown if r["result"] is not None]

    def unknown_share(up: bool) -> dict[str, int]:
        mine = [r for r in done if r["word"] != "none" and (WORDS[r["word"]] > 1) == up]
        return {"settled": len(mine), "unknown": sum(r["result"] == "unknown" for r in mine)}

    sizes: dict[str, dict[str, Any]] = {}
    for word in WORDS:
        mine = [p for p in settled if p["word"] == word]
        if mine:
            sizes[word] = {"n": len(mine), "stated_p": round(sum(p["stated_p"] for p in mine) / len(mine), 3),
                           "happened": round(sum(p["happened"] for p in mine) / len(mine), 3)}
    families: dict[str, list] = defaultdict(list)
    for p in settled:
        families[p["family"].split(":", 1)[0]].append(p)
    tests = _tests(main)
    return {
        "placed": len(whole), "open": len(whole) - len(done), "unknown": sum(r["result"] == "unknown" for r in done),
        "unknown_when_more": unknown_share(True), "unknown_when_less": unknown_share(False),  # a gap between the two is a fault in settling
        "guesses_that_name_a_claim": sum(bool(r["claims"]) for r in shown), "main": tests, "verdict": verdict(tests),
        "things_orion_can_cause": _tests(own), "sizes": sizes,  # checked after 200 settled guesses
        "usual_rates": {k: {"n": len(v), "expected": round(sum(p["usual"] for p in v) / len(v), 3),
                            "happened": round(sum(p["happened"] for p in v) / len(v), 3)} for k, v in sorted(families.items())}}
