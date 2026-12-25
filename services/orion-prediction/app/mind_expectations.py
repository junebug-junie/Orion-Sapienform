"""Expecting, the half that lives here: what Orion may guess about, the guesses, and what came of them.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md. orion-durable-runs asks the model; it gets the menu from here
(POST /expectations/menu) and hands the guesses back (POST /expectations/place). This module settles each one after its deadline, from
stored rows only. No model decides who was right. It is the only writer of mind_expectation and mind_expectation_result, both insert-only.

* An act is settled by the act ledger's own close, and a forecast by its own grader.
* Everything else: a row inside the window means that it happened, and a quiet window means that it did not. Unknown needs separate proof
  that it could not have been seen (not_seen_because): a camera or a service that was down.
* Guesses about one thing in one run share the answer: it is looked up once, and written for the guess with the picture and without it.

A result reaches Orion's timeline as one ``expectation_result`` event, written by the chronicle in orion-durable-runs."""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from app.backtest import paired_gap, paired_win_p
from app.store import JUNIPER_MESSAGE_SQL
from orion.curiosity.finding_bet import FACULTY as FINDING_FACULTY
from orion.expecting import menu as menus
from orion.expecting.ids import expectation_id
from orion.expecting.past import read_forecasts, read_past
from orion.expecting.score import stated_chance, weight
from orion.grammar.reply_base_rate import BASE_RATE_TZ
from orion.prediction.surprisal import outcome_surprisal
from orion.schemas.expecting import ExpectationMenuItemV1, MindExpectationResultV1, MindExpectationV1

logger = logging.getLogger("orion-prediction.mind_expectations")

GUESS_COLS = ("expectation_id", "version_id", "run_id", "with_picture", "claim_ids", "root_claim_ids", "item_key", "family", "item_text",
              "usual", "usual_n", "usual_kind", "opened_at", "deadline", "act_id", "orion_can_cause", "word", "stated", "why", "placed_at",
              "reachable_1h_p")
RESULT_COLS = ("expectation_id", "result", "unknown_reason", "seen_ref", "surprise_nats", "weight", "settled_at")
TABLES = {"mind_expectation": GUESS_COLS, "mind_expectation_result": RESULT_COLS}

MAX_PER_RUN = 3  # things guessed about in one run; each has its comparison beside it
TICK_SEC = 60.0
DUE_LIMIT = 2000
READ_TIMEOUT_MS = 10_000
SUMMARY_EVERY = timedelta(minutes=10)
SUMMARY_DAYS = 28
REACHABLE_FRESH = timedelta(hours=2)
STATED_TOLERANCE = 0.01
# The camera behind each thing that a camera sees.
CAMERA_OF = {"office_24h": menus.OFFICE_CAMERA, "street_24h": "walkway"}
ALPHA, TEST_LAG_DAYS = 0.05, 2  # for the paired test over days in the summary

_OPEN = "SELECT item_key, max(deadline) AS until FROM mind_expectation WHERE deadline > %(at)s GROUP BY 1"
_OPEN_CLAIMS = "SELECT DISTINCT unnest(root_claim_ids) AS id FROM mind_expectation WHERE deadline > %s AND with_picture"
_OPEN_KEYS = "SELECT DISTINCT item_key FROM mind_expectation WHERE deadline > %s AND run_id <> %s"
_OF_RUN = "SELECT expectation_id, item_key FROM mind_expectation WHERE run_id = %s"
_REACHABLE = "SELECT p FROM prediction_reachable_forecast WHERE origin <= %s AND origin > %s ORDER BY origin DESC LIMIT 1"
_INSERT = {t: f"INSERT INTO {t} ({', '.join(c)}) VALUES ({', '.join(['%s'] * len(c))}) ON CONFLICT (expectation_id) DO NOTHING"
           for t, c in TABLES.items()}
_DUE = """SELECT e.* FROM mind_expectation e
WHERE e.deadline <= %s AND NOT EXISTS (SELECT 1 FROM mind_expectation_result r WHERE r.expectation_id = e.expectation_id)
ORDER BY e.deadline, e.expectation_id LIMIT %s"""
_ACT = """SELECT act_id, signal_id, actor, opened_at, horizon_at, closed_at, outcome_value, outcome_source, outcome_note
FROM grammar_acts WHERE act_id = %s"""
# What was seen, named by its event in Orion's timeline when it has one, so that a claim can cite what settled the guess.
_MESSAGES = f"""SELECT m.timestamp AS at, m.timestamp AS stored,
  coalesce((SELECT e.event_id FROM temporal_self_event e WHERE e.source_kind = 'chat_turn' AND e.correlation_id = m.correlation_id
            ORDER BY e.occurred_at LIMIT 1), 'chat_message:' || m.id) AS ref
FROM (SELECT id, correlation_id, timestamp FROM chat_message
      WHERE {JUNIPER_MESSAGE_SQL} AND timestamp > %s AND timestamp <= %s ORDER BY timestamp LIMIT 1) m"""
_EVENTS = """SELECT occurred_at AS at, ingested_at AS stored, event_id AS ref FROM temporal_self_event
WHERE source_kind = %s AND occurred_at > %s AND occurred_at <= %s AND ingested_at <= %s ORDER BY occurred_at LIMIT 1"""
_TOPIC = """SELECT m.occurred_at AS at, m.created_at AS stored, 'memory_episode:' || m.memory_id::text AS ref
FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
WHERE r.referent_key = %s AND m.occurred_at > %s AND m.occurred_at <= %s AND m.created_at <= %s ORDER BY m.occurred_at LIMIT 1"""
_FINDING = "SELECT status, void_reason, bet_id AS ref FROM prediction_turn_self_bet WHERE faculty = %s AND bet_id = %s"
_CAMERA_MINUTES = """SELECT count(DISTINCT date_trunc('minute', observed_at)) AS n FROM vision_scene_inventory
WHERE stream_id = %s AND observed_at > %s AND observed_at <= %s"""
# An outage that is known to have ended. A "down" with nothing after it is Hub being down still, or equilibrium restarting during the outage,
# so that "up again" was never written. A message from her after it proves that it ended. Until then the window waits (_hub_still_down).
_HUB = """SELECT down_since_ts AS down, transitioned_at AS up FROM equilibrium_service_transitions
WHERE service = 'hub' AND to_status <> 'down' AND down_since_ts < %s AND transitioned_at > %s"""
_HUB_LAST = """SELECT to_status, transitioned_at AS at FROM equilibrium_service_transitions
WHERE service = 'hub' ORDER BY transitioned_at DESC LIMIT 1"""
_WROTE_SINCE = f"SELECT 1 FROM chat_message WHERE {JUNIPER_MESSAGE_SQL} AND timestamp > %s LIMIT 1"
_CHRONICLE_WROTE = "SELECT 1 FROM temporal_self_event WHERE ingested_at > %s AND ingested_at <= %s LIMIT 1"
_MEMORY_WROTE = "SELECT 1 FROM episode_memory WHERE created_at > %s AND created_at <= %s LIMIT 1"
_ROWS = """SELECT e.run_id, e.item_key, e.family, e.with_picture, e.word, e.usual, e.usual_kind, e.stated, e.orion_can_cause, e.opened_at,
  e.deadline, r.result, r.weight FROM mind_expectation e LEFT JOIN mind_expectation_result r USING (expectation_id)
WHERE e.placed_at > %s ORDER BY e.placed_at, e.expectation_id"""


class BadGuess(ValueError):
    """The caller handed in a guess that breaks the contract. Nothing of that request is stored."""


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


class MindExpectations:
    def __init__(self, store: Any, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.store, self.clock = store, clock
        self.last_pass: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}

    def _all(self, conn: Any, sql: str, *args: Any) -> list[dict[str, Any]]:
        return list(conn.execute(sql, args).fetchall())

    # ------------------------------------------------------------------------------------------ the menu
    def menu(self, at: datetime, *, picture_words: str = "", limit: int = menus.MENU_MAX,
             prime_state: Mapping[str, Any] | None = None) -> list[ExpectationMenuItemV1]:
        """``prime_state``: Prime's saved state, for the words of the concerns they took on. Without it those are not offered."""
        at = min(at, self.clock())
        with self.store.pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
            query = lambda sql, params: list(conn.execute(sql, params).fetchall())  # noqa: E731
            past = read_past(query, prime_state or {}, since=at - menus.HISTORY)
            past.forecasts = read_forecasts(query, at)
            open_until = {r["item_key"]: r["until"] for r in query(_OPEN, {"at": at})}
        return menus.build_menu(past, at, open_until=open_until, picture_words=picture_words, limit=limit)

    # ------------------------------------------------------------------------------------------ placing
    def place(self, guesses: Sequence[MindExpectationV1]) -> dict[str, Any]:
        """{"stored": new rows, "expectation_ids": every guess of this request that is stored now, "refused": why others are not}.

        A run that restarts places nothing twice. Code keeps the limits of the design here, where the open guesses are known: at most
        MAX_PER_RUN things in one run, one open guess at a time about a thing, and one at a time that names a claim. A thing is taken or
        left whole, with and without the picture: choosing by one of the two answers would favour it."""
        for g in guesses:
            self._check(g)
        by_thing: dict[tuple[str, str], list[MindExpectationV1]] = defaultdict(list)
        for g in guesses:
            by_thing[(g.run_id, g.item.key)].append(g)
        # Drawn from the ids, so that the top of the menu is not what gets asked about every time.
        order = sorted(by_thing, key=lambda k: hashlib.sha256("|".join(k).encode()).hexdigest())
        ids: list[str] = []
        stored = 0
        refused: Counter[str] = Counter()
        with self.store.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('mind_expectation'))")
            now = self.clock()
            soon = self._all(conn, _REACHABLE, now, now - REACHABLE_FRESH)
            for key in order:
                run_id, item_key = key
                pair = by_thing[key]
                placed = self._all(conn, _OF_RUN, run_id)
                if item_key in {r["item_key"] for r in placed}:
                    known = {r["expectation_id"] for r in placed}
                    ids += [g.expectation_id for g in pair if g.expectation_id in known]
                    continue
                claims = {c for g in pair for c in g.root_claim_ids}
                why = ("as_usual" if all(g.word == "as usual" for g in pair) else
                       "too_late" if pair[0].item.deadline <= now else
                       "thing_has_an_open_guess" if item_key in {r["item_key"] for r in self._all(conn, _OPEN_KEYS, now, run_id)} else
                       "claim_has_an_open_guess" if claims & {r["id"] for r in self._all(conn, _OPEN_CLAIMS, now)} else
                       "over_the_limit" if len({r["item_key"] for r in placed}) >= MAX_PER_RUN else None)
                if why:
                    refused[why] += 1
                    continue
                for g in pair:
                    stored += conn.execute(_INSERT["mind_expectation"], self._row(g, soon[0]["p"] if soon else None)).rowcount
                    ids.append(g.expectation_id)
        logger.info("mind_expectations_placed stored=%s refused=%s", stored, dict(refused))
        return {"stored": stored, "expectation_ids": ids, "refused": dict(refused)}

    @staticmethod
    def _check(g: MindExpectationV1) -> None:
        if g.expectation_id != expectation_id(g.run_id, g.item.key, g.with_picture):
            raise BadGuess(f"{g.expectation_id}: the id does not come from its run, thing and arm")
        if abs(g.stated - stated_chance(g.item.usual, g.word)) > STATED_TOLERANCE:
            raise BadGuess(f"{g.expectation_id}: {g.word!r} on {g.item.usual:.3f} is not {g.stated:.3f}")
        if not g.with_picture and (g.claim_ids or g.root_claim_ids):
            raise BadGuess(f"{g.expectation_id}: a guess made without the picture names a claim")
        if len(g.claim_ids) != len(g.root_claim_ids):
            raise BadGuess(f"{g.expectation_id}: each claim needs the first claim with its words")
        if g.item.act_id is None and g.item.key.startswith("act:"):
            raise BadGuess(f"{g.expectation_id}: a guess about an act needs its act_id")
        menus.wait_for(g.item.key)  # raises ValueError for a thing nobody can check

    @staticmethod
    def _row(g: MindExpectationV1, reachable: Optional[float]) -> list[Any]:
        item = g.item
        row = {**g.model_dump(exclude={"item"}), **item.model_dump(exclude={"key", "text"}), "item_key": item.key, "item_text": item.text,
               "reachable_1h_p": reachable if item.family == "juniper_message" else None}
        return [row[c] for c in GUESS_COLS]

    # ------------------------------------------------------------------------------------------ settling
    def settle_due(self) -> dict[str, Any]:
        now = self.clock()
        counts: Counter[str] = Counter()
        error: Optional[str] = None
        with self.store.pool.connection() as conn:
            due = self._all(conn, _DUE, now, DUE_LIMIT)
        things: dict[tuple[str, datetime, datetime], list[dict[str, Any]]] = defaultdict(list)
        for row in due:
            things[(row["item_key"], row["opened_at"], row["deadline"])].append(row)
        for rows in things.values():
            row = rows[0]
            try:
                if now < row["deadline"] + menus.wait_for(row["item_key"]):
                    counts["waiting"] += len(rows)
                    continue
                with self.store.pool.connection() as conn, conn.transaction():
                    conn.execute("SET TRANSACTION READ ONLY")
                    conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
                    seen = self._look(conn, row, now)
            except Exception as exc:  # noqa: BLE001 -- one thing that cannot be read never holds up the others
                error = _err(exc)
                logger.warning("mind_expectation_unread key=%s err=%s", row["item_key"], error)
                seen = (menus.Seen(None, row["deadline"], why=f"it could not be read: {error}"[:200])
                        if now > row["deadline"] + menus.GIVE_UP else None)
            if seen is None:
                counts["waiting"] += len(rows)
                continue
            with self.store.pool.connection() as conn:
                for r in rows:
                    result = self._result(r, seen, now)
                    values = result.model_dump()
                    conn.execute(_INSERT["mind_expectation_result"], [values[c] for c in RESULT_COLS])
                    counts[result.result] += 1
        self.last_pass = {"at": now, "due": len(due), "counts": dict(counts), "error": error}
        if set(counts) - {"waiting"}:
            logger.info("mind_expectations_settled %s", dict(counts))
        if not self.summary or now - self.summary["at"] >= SUMMARY_EVERY:
            with self.store.pool.connection() as conn:
                self.summary = {"at": now, "days": SUMMARY_DAYS, **summarize(self._all(conn, _ROWS, now - timedelta(days=SUMMARY_DAYS)))}
        return self.last_pass

    @staticmethod
    def _result(row: Mapping[str, Any], seen: menus.Seen, now: datetime) -> MindExpectationResultV1:
        known = seen.happened is not None
        return MindExpectationResultV1(
            expectation_id=row["expectation_id"],
            result="unknown" if not known else "happened" if seen.happened else "did_not_happen",
            unknown_reason=None if known else seen.why, seen_ref=seen.ref,
            surprise_nats=outcome_surprisal(row["stated"], seen.happened) if known else None,
            weight=weight(row["usual"], row["stated"], seen.happened) if known else None, settled_at=now)

    def _look(self, conn: Any, row: Mapping[str, Any], now: datetime) -> Optional[menus.Seen]:
        key, lo, hi = row["item_key"], row["opened_at"], row["deadline"]
        wait = menus.wait_for(key)
        if row["act_id"] is not None:
            acts = self._all(conn, _ACT, row["act_id"])
            return menus.settle_act(acts[0] if acts else None, deadline=hi, now=now)
        if key.startswith("forecast:"):
            found = self._all(conn, _FINDING, FINDING_FACULTY, f"{FINDING_FACULTY}:{key.removeprefix(menus.FINDING)}")
            f = found[0] if found else {"status": None, "void_reason": None, "ref": None}
            return menus.settle_forecast(f["status"], deadline=hi, now=now, ref=f["ref"], void_reason=f["void_reason"])
        if key in menus.JUNIPER_HOURS:
            rows = self._all(conn, _MESSAGES, lo, hi)
            if not rows and self._hub_still_down(conn, lo, hi):
                return (menus.Seen(None, hi, why="Hub went down, and nothing since shows that it came back")
                        if now > hi + menus.GIVE_UP else None)
        elif key.startswith("topic:"):
            rows = self._all(conn, _TOPIC, key.removeprefix("topic:"), lo, hi, hi + wait)
        else:
            rows = self._all(conn, _EVENTS, menus.STREAM_KINDS[key], lo, hi, hi + wait)
        return menus.settle_window([(r["at"], r["stored"], r["ref"]) for r in rows], opened=lo, deadline=hi, wait=wait,
                                   not_seen_because=None if rows else self._not_seen_because(conn, key, lo, hi, hi + wait))

    def _hub_still_down(self, conn: Any, lo: datetime, hi: datetime) -> bool:
        """An outage that has not ended took most of the window. Silence is no answer yet."""
        last = self._all(conn, _HUB_LAST)
        if not last or last[0]["to_status"] != "down" or last[0]["at"] >= hi:
            return False
        return menus.share_up([(last[0]["at"], False)], lo, hi) < menus.COULD_NOT_SEE and not self._all(conn, _WROTE_SINCE, last[0]["at"])

    def _not_seen_because(self, conn: Any, key: str, lo: datetime, hi: datetime, stored_by: datetime) -> Optional[str]:
        """The proof that a quiet window says nothing, or None. It never looks at the quiet stream itself."""
        if key in menus.JUNIPER_HOURS:
            changes = [c for r in self._all(conn, _HUB, hi, lo) for c in ((r["down"], False), (r["up"], True))]
            up = menus.share_up(changes, lo, hi)
            return f"Hub was up for {up:.0%} of the window, so she could not write" if up < menus.COULD_NOT_SEE else None
        if key.startswith("topic:"):
            return None if self._all(conn, _MEMORY_WROTE, lo, stored_by) else "no memory of anything was stored in that time"
        if not self._all(conn, _CHRONICLE_WROTE, hi, stored_by):
            return "nothing at all reached the timeline after the window, so a late event could not either"
        if camera := CAMERA_OF.get(key):
            minutes = self._all(conn, _CAMERA_MINUTES, camera, lo, hi)[0]["n"]
            share = minutes / max(1.0, (hi - lo).total_seconds() / 60)
            if share < menus.COULD_NOT_SEE:
                return f"the {camera} camera watched {share:.0%} of the window"
        return None


# ------------------------------------------------------------------------------------------------- how it goes

def groups_of(things: Iterable[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Results of one family whose windows overlap are one result: counted apart, luck passes the test 9 to 13% of the time."""
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for t in things:
        by_family[t["family"]].append(t)
    out: list[list[Mapping[str, Any]]] = []
    for members in by_family.values():
        end: Optional[datetime] = None
        for t in sorted(members, key=lambda t: (t["opened_at"], t["deadline"])):
            if end is None or t["opened_at"] >= end:
                out.append([])
                end = t["deadline"]
            out[-1].append(t)
            end = max(end, t["deadline"])
    return out


def _mean(xs: Sequence[float]) -> Optional[float]:
    return round(float(np.mean(xs)), 3) if len(xs) else None


def _gain(things: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How much better the guesses with the picture did, per result, against three rivals: the same model without the picture, the usual
    rate, and always saying "more" (usual rates have run low, and a picture that only says "more" must get no credit for that)."""
    groups = groups_of(things)
    loss: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for g in groups:
        day = g[0]["opened_at"].astimezone(ZoneInfo(BASE_RATE_TZ)).date().isoformat()
        for arm, stated in (("picture", lambda t: t["with"]), ("no_picture", lambda t: t["without"]), ("usual_rate", lambda t: t["usual"]),
                            ("always_more", lambda t: stated_chance(t["usual"], "more"))):
            loss[arm][day].append(float(np.mean([outcome_surprisal(stated(t), t["happened"]) for t in g])))
    days = sorted(loss["picture"])
    out: dict[str, Any] = {"counted": len(groups), "days": len(days)}
    mine = np.array([np.mean(loss["picture"][d]) for d in days], dtype=float)
    for rival in ("no_picture", "usual_rate", "always_more"):
        other = np.array([np.mean(loss[rival][d]) for d in days], dtype=float)
        gap, _, _ = paired_gap(mine, other, TEST_LAG_DAYS)
        p, _ = paired_win_p(mine, other, TEST_LAG_DAYS)
        out[f"against_{rival}"] = {"gain": None if gap is None else round(-gap, 4), "p": None if p is None else round(p, 4)}
    return out


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What to look at when something is wrong. Nothing here holds up the loop: these are measurements."""
    arms: dict[tuple[str, str], dict[bool, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        arms[(r["run_id"], r["item_key"])][bool(r["with_picture"])] = r
    shown = [a[True] for a in arms.values() if True in a]
    settled = [r for r in shown if r["result"] is not None]
    known = [r for r in settled if r["result"] != "unknown"]
    happened = lambda r: r["result"] == "happened"  # noqa: E731

    def said(name: str) -> dict[str, Any]:
        kinds: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in known:
            kinds[r[name].split(":", 1)[0]].append(r)
        return {k: {"n": len(v), "usual_said": _mean([r["usual"] for r in v]), "happened": _mean([happened(r) for r in v])}
                for k, v in sorted(kinds.items())}

    def unknown(words: tuple[str, ...]) -> dict[str, int]:
        mine = [r for r in settled if r["word"] in words]
        return {"settled": len(mine), "unknown": sum(r["result"] == "unknown" for r in mine)}

    words: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in known:
        words[r["word"]].append(r)
    both = [{"family": a[True]["family"], "opened_at": a[True]["opened_at"], "deadline": a[True]["deadline"], "usual": a[True]["usual"],
             "with": a[True]["stated"], "without": a[False]["stated"], "happened": happened(a[True]),
             "can_cause": a[True]["orion_can_cause"]}
            for a in arms.values() if len(a) == 2 and a[True]["result"] not in (None, "unknown")]
    return {
        "placed": len(shown), "open": len(shown) - len(settled), "unknown": len(settled) - len(known),
        "unknown_when_more": unknown(("more", "much more")), "unknown_when_less": unknown(("less", "much less")),  # a gap: a fault in settling
        "usual_rate_by_kind": said("usual_kind"), "usual_rate_by_family": said("family"),
        "words": {w: {"n": len(v), "stated": _mean([r["stated"] for r in v]), "happened": _mean([happened(r) for r in v])}
                  for w, v in sorted(words.items())},
        "gain": _gain([t for t in both if not t["can_cause"]]), "gain_where_orion_can_cause_it": _gain([t for t in both if t["can_cause"]])}


def parse_state(raw: Any) -> dict[str, Any]:
    """Prime's saved state from Redis. Unreadable: none, and concerns are then left off the menu."""
    try:
        state = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}
