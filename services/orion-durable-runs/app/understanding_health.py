"""How Orion's standing picture is doing: the figures behind ``GET /understanding/health`` and the alerts (issue #5743).

Everything is counted from the stored rows on each read, so a restart loses nothing. No claim text leaves this module."""
from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence, get_args

from app.understanding_poll import AWAY_AFTER, DEADLINE, OLDEST_WINNER_SQL, RUNS_LIKE, STARTED_SQL
from app.understanding_store import _all, read_picture
from orion.schemas.presence import PRIME_PRESENCE_KEY, parse_presence, presence_now
from orion.schemas.understanding import (
    UnderstandingClaimV1, UnderstandingDropReason, UnderstandingDropRefusal, UnderstandingMissOutcome, UnderstandingRefusalReason,
)
from orion.understanding.evidence import ALLOWED_KINDS, LABEL_DEPENDENT_KINDS, evidence_text
from orion.understanding.grader import MIN_PAIRS, THROW_OUT_SHARE, false_support
from orion.understanding.sql import OLDEST_TURN_SQL

logger = logging.getLogger("orion-durable-runs.understanding.health")

DAY = timedelta(hours=24)
GRADE_WINDOW = timedelta(days=7)
GRADED_SHARE_MIN = 0.9
CLAIMS_JUDGED_MIN = 0.8  # of a version's claims; with fewer it is no graded version for the gate
PROVEN_JUDGE_MIN = 0.9  # of the easy pairs, asked of a judge with MIN_PAIRS of them: fewer can never be thrown out
CHECK_SEC = 600.0
FAILED_CHECKS_ALERT = 3  # in a row: half an hour in which nobody would hear that the picture stopped
PICTURE_LOST_ALERT = 0.5  # of the two 40-turn benchmarks kept (2026-12-23), one run went over it: 4 of 5 claims
PICTURE_LOST_MIN_CLAIMS = 3  # one of one claim gone is a picture that ended, not a collapse
RUNS_LISTED = 50
BACK_ON = ("first_start", "switched_on", "saving_again")  # Prime was off for a reader until this change
BACK_ON_GRACE = timedelta(minutes=5)  # the poller looks once a minute

_COUNTS = ("claims_before", "dropped_claims", "refused_claims_by_reason", "refused_carried_by_reason", "refused_drops_by_reason",
           "refused_citations_by_kind", "concern_restatements", "seen_by_kind", "read_by_kind", "unreadable_by_kind",
           "too_old_by_kind", "gathered_by_kind")
RECORDS_SQL = f"""
SELECT version_id AS id, 'version' AS outcome, created_at, trigger_kind, elapsed_ms,
       (SELECT count(*) FROM understanding_claim c WHERE c.version_id = v.version_id) AS claims, {', '.join(_COUNTS)}
FROM understanding_version v WHERE created_at > %(since)s
UNION ALL
SELECT miss_id, outcome, created_at, trigger_kind, NULL, NULL, {', '.join(_COUNTS)}
FROM understanding_miss WHERE created_at > %(since)s
ORDER BY created_at
"""
CITED_SQL = """
SELECT x->>'source_kind' AS kind, count(DISTINCT x->>'event_id') AS n
FROM understanding_claim c, jsonb_array_elements(c.citations_json) x WHERE c.created_at > %(since)s GROUP BY 1
"""
# A released claim and its earlier forms, back to the first one stored after Prime let its concern go.
RELEASED_SINCE_SQL = """
WITH RECURSIVE line AS (
  SELECT claim_id AS head, claim_id, carried_from_claim_id, released_concern_id, created_at
  FROM understanding_claim WHERE claim_id = ANY(%(ids)s)
  UNION
  SELECT l.head, c.claim_id, c.carried_from_claim_id, c.released_concern_id, c.created_at
  FROM line l JOIN understanding_claim c ON c.claim_id = l.carried_from_claim_id AND c.released_concern_id = l.released_concern_id)
SELECT head, min(created_at) AS since FROM line GROUP BY head
"""
INVALIDATED_SQL = """
SELECT (SELECT count(*) FROM episode_memory WHERE invalid_at IS NOT NULL) AS invalidated,
       array_agg(DISTINCT c.claim_id) FILTER (WHERE c.created_at <= m.invalid_at) AS before,
       array_agg(DISTINCT c.claim_id) FILTER (WHERE c.created_at > m.invalid_at) AS after
FROM understanding_claim c
CROSS JOIN LATERAL jsonb_array_elements(c.citations_json) x
JOIN temporal_self_event e ON e.event_id = x->>'event_id'
JOIN episode_memory m ON m.memory_id::text = e.source_ref AND m.invalid_at IS NOT NULL
WHERE x->>'source_kind' = 'memory_episode'
"""
PRESENCE_ROWS_SQL = """
SELECT source_kind, label, verdict, payload_json FROM temporal_self_event
WHERE source_kind = 'presence_transition' AND occurred_at > %(since)s
"""
LABEL_LOST_SQL = """
SELECT source_kind, count(*) AS n FROM temporal_self_event
WHERE ingested_at > %(since)s AND source_kind = ANY(%(kinds)s) AND btrim(coalesce(label, '')) = '' GROUP BY 1
"""
# created_at has no time zone there; it is UTC. A restart forgets what was told, and each one sent the same collapse again (4 times on 2026-12-25).
TOLD_SQL = """
SELECT DISTINCT dedupe_key FROM notify_requests WHERE dedupe_key = ANY(%(keys)s) AND created_at > %(since)s
"""
LAST_GOOD_SQL = """
SELECT (SELECT max(created_at) FROM understanding_version v WHERE NOT EXISTS (
          SELECT 1 FROM understanding_version_grade g WHERE g.version_id = v.version_id AND g.thrown_out)) AS version_at,
       (SELECT max(created_at) FROM understanding_miss WHERE outcome = 'nothing_changed') AS unchanged_at,
       (SELECT max(created_at) FROM understanding_miss WHERE outcome = 'no_valid_claims' AND claims_before > 0
          AND jsonb_array_length(dropped_claims) >= claims_before) AS emptied_at
"""
RUNS_SQL = """
SELECT min(created_at) AS first_at, count(*) FILTER (WHERE terminal IS NOT NULL) AS finished
FROM durable_admission_runs WHERE run_id LIKE %(like)s
"""
# The runs started since the oldest unanswered trigger. ``back``: when Prime came back, if later; a run from before that says
# nothing about what came while Prime was off.
TRIES_SQL = """
SELECT coalesce(bool_or(terminal IS NULL AND created_at > %(young)s), false) AS flying,
       coalesce(bool_or(terminal IS NOT NULL AND created_at > %(back)s), false) AS ended
FROM durable_admission_runs WHERE run_id LIKE %(like)s AND created_at > %(since)s
"""
GRADES_SQL = """
SELECT v.version_id, v.created_at, min(g.recorded_at) FILTER (WHERE g.grade_status = 'graded') AS graded_at,
       coalesce(bool_or(g.thrown_out), false) AS thrown_out,
       (array_agg(g.lag_reason ORDER BY g.recorded_at DESC) FILTER (WHERE g.lag_reason IS NOT NULL))[1] AS lag_reason,
       (array_agg(g.grade_summary->'counts') FILTER (WHERE g.grade_status = 'graded'))[1] AS said,
       (array_agg(jsonb_array_length(g.grade_summary->'unread_claims')) FILTER (WHERE g.grade_status = 'graded'))[1] AS unread
FROM understanding_version v LEFT JOIN understanding_version_grade g ON g.version_id = v.version_id
WHERE v.created_at > %(since)s GROUP BY v.version_id, v.created_at
"""
CHECKS_SQL = """
SELECT pair_tier, judge_verdict, judge_model_id, same_kind, arc_adjacent, hours_to_nearest_citation AS hours
FROM understanding_grader_check WHERE checked_at > %(since)s
"""


# ----------------------------------------------------------------------------------------------- pure

def _share(part: int, whole: int) -> Optional[float]:
    return round(part / whole, 3) if whole else None


def _middle(values: Iterable[float], q: float = 0.5) -> Optional[float]:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else None


def grade_status(row: Mapping[str, Any], now: datetime) -> str:
    """Never stored: ``row`` is one of GRADES_SQL. A throw-out is final, whatever was recorded after it."""
    if row["thrown_out"]:
        return "thrown_out"
    if row["graded_at"]:
        return "graded"
    return "never_checked" if now - row["created_at"] > DAY else "not_checked_yet"


def picture_change(record: Mapping[str, Any]) -> dict[str, Any]:
    """What one run did to the picture. A merged claim lives on in another one, so it is not lost."""
    before = int(record["claims_before"])
    gone = [d for d in record["dropped_claims"] if not d.get("merged")]
    after = int(record["claims"]) if record["claims"] is not None else before - len(record["dropped_claims"])
    return {"id": record["id"], "at": record["created_at"].isoformat(), "outcome": record["outcome"], "claims_before": before,
            "claims_after": after, "lost": len(gone), "lost_share": _share(len(gone), before),
            "lost_by_reason": dict(Counter(str(d.get("reason")) for d in gone))}


def collapsed(change: Mapping[str, Any]) -> bool:
    return change["claims_before"] >= PICTURE_LOST_MIN_CLAIMS and change["lost_share"] >= PICTURE_LOST_ALERT


def _sum(records: Sequence[Mapping[str, Any]], column: str) -> Counter[str]:
    out: Counter[str] = Counter()
    for r in records:
        out.update(r[column])
    return out


def _each(literal: Any, counts: Mapping[str, int]) -> dict[str, int]:
    """Every reason on a line of its own, also the ones that never happened."""
    return {str(name): counts.get(str(name), 0) for name in get_args(literal)}


def refusals(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    refused, carried = _sum(records, "refused_claims_by_reason"), _sum(records, "refused_carried_by_reason")
    dropped = Counter(str(d.get("reason")) for r in records for d in r["dropped_claims"] if not d.get("merged"))
    return {
        "refused_claims_by_reason": _each(UnderstandingRefusalReason, refused),
        "refused_carried_by_reason": _each(UnderstandingRefusalReason, carried),
        # What the model got wrong. Step 1b's breaker is set from this one, not from the mixed one above.
        "refused_without_carried_by_reason": _each(UnderstandingRefusalReason, refused - carried),
        "refused_drops_by_reason": _each(UnderstandingDropRefusal, _sum(records, "refused_drops_by_reason")),
        "concern_restatements": sum(int(r["concern_restatements"]) for r in records),
        "refused_citations_by_kind": dict(_sum(records, "refused_citations_by_kind")),
        "dropped_by_reason": _each(UnderstandingDropReason, dropped),
        "dropped_because_merged": sum(bool(d.get("merged")) for r in records for d in r["dropped_claims"]),
    }


def kinds(records: Sequence[Mapping[str, Any]], cited: Mapping[str, int]) -> dict[str, dict[str, Any]]:
    """One line per allowed kind, also the ones with no event. An event two runs looked at counts twice, except in ``cited``."""
    seen, read, unreadable, old, gathered = (_sum(records, c) for c in (
        "seen_by_kind", "read_by_kind", "unreadable_by_kind", "too_old_by_kind", "gathered_by_kind"))
    out = {}
    for k in sorted(ALLOWED_KINDS):
        state = ("cited" if cited.get(k) else "gathered_not_cited" if gathered[k] else "never_seen" if not seen[k]
                 else "unreadable" if read[k] and unreadable[k] == read[k] else "seen_not_gathered")
        out[k] = {"state": state, "seen": seen[k], "read": read[k], "unreadable": unreadable[k], "too_old": old[k],
                  "gathered": gathered[k], "cited": cited.get(k, 0), "unreadable_share": _share(unreadable[k], read[k]),
                  "too_old_share": _share(old[k], read[k])}
    return out


def claims_judged(version: Mapping[str, Any]) -> bool:
    """A claim whose evidence could not be read any more got no verdict, and says nothing about the picture."""
    judged, unread = sum((version["said"] or {}).values()), int(version["unread"] or 0)
    return judged > 0 and judged / (judged + unread) >= CLAIMS_JUDGED_MIN


def grading(versions: Sequence[Mapping[str, Any]], checks: Sequence[Mapping[str, Any]], *, now: datetime) -> dict[str, Any]:
    """The last 7 days of the grader. ``underpowered_because`` empty: the grader gate is green."""
    partly = [v for v in versions if v["graded_at"] and not claims_judged(v)]
    in_time = [v for v in versions if v["graded_at"] and v["graded_at"] - v["created_at"] <= DAY and claims_judged(v) and not v["thrown_out"]]
    due = [v for v in versions if v in in_time or v["thrown_out"] or now - v["created_at"] > DAY]
    waiting = [v for v in versions if not v["graded_at"] and not v["thrown_out"]]
    # A row says why within minutes. A version over an hour old with none means that the grader's loop does not run.
    lag = Counter(v["lag_reason"] or ("not_attempted" if now - v["created_at"] > timedelta(hours=1) else "new") for v in waiting)
    tiers = {}
    for tier in ("easy", "hard"):
        rows = [c for c in checks if c["pair_tier"] == tier]
        verdicts = Counter(str(c["judge_verdict"]) for c in rows)
        n, share = false_support(verdicts)
        pairs = [c for c in rows if c["hours"] is not None]
        tiers[tier] = {"n": n, "false_support_share": None if share is None else round(share, 3), "verdicts": dict(verdicts),
                       "same_kind": sum(bool(c["same_kind"]) for c in pairs), "arc_adjacent": sum(bool(c["arc_adjacent"]) for c in pairs),
                       "median_hours_to_nearest_citation": _middle(c["hours"] for c in pairs)}
    easy_by_judge: dict[str, Counter[str]] = {}
    for c in checks:
        if c["pair_tier"] == "easy":
            easy_by_judge.setdefault(str(c["judge_model_id"]), Counter())[str(c["judge_verdict"])] += 1
    judges = {j: {"easy_n": n, "false_support_share": None if s is None else round(s, 3), "can_be_thrown_out": n >= MIN_PAIRS}
              for j, v in sorted(easy_by_judge.items()) for n, s in [false_support(v)]}
    proven = _share(sum(j["easy_n"] for j in judges.values() if j["can_be_thrown_out"]), tiers["easy"]["n"])
    said: Counter[str] = Counter()
    for v in versions:
        said.update(v["said"] or {})
    share = _share(len(in_time), len(due))
    why = [*(["too few versions graded within 24 h"] if share is None or share < GRADED_SHARE_MIN else []),
           *(f"fewer than {MIN_PAIRS} {t} pairs" for t in tiers if tiers[t]["n"] < MIN_PAIRS),
           *(["too many easy pairs went to a judge with fewer than 20 of them"] if proven is not None and proven < PROVEN_JUDGE_MIN
             and tiers["easy"]["n"] >= MIN_PAIRS else [])]
    return {
        "days": GRADE_WINDOW.days, "versions": len(versions), "graded_within_24h": len(in_time), "of_due": len(due),
        "graded_within_24h_share": share,
        "partly_judged": len(partly), "claims_without_verdict": sum(int(v["unread"] or 0) for v in versions), "ungraded_by_reason": dict(lag),
        "never_checked": sum(grade_status(v, now) == "never_checked" for v in versions),
        "thrown_out": sum(bool(v["thrown_out"]) for v in versions),
        # Beside the wrong pairs on purpose: a judge that refuses everything would pass both tiers.
        "real_claims": {"verdicts": dict(said), "supported_share": _share(said["supported"], sum(said.values()))},
        "wrong_pairs": tiers, "judges": judges, "underpowered": bool(why), "underpowered_because": why,
        "read_hard_pairs": tiers["hard"]["n"] >= MIN_PAIRS and (tiers["hard"]["false_support_share"] or 0) >= THROW_OUT_SHARE}


def lane_status(*, now: datetime, version_at: Optional[datetime], picture_at: Optional[datetime], unchanged_at: Optional[datetime], emptied_at: Optional[datetime],
                trigger_at: Optional[datetime], first_try: bool, presence_off: bool, first_run_at: Optional[datetime], finished: int, up_since: datetime) -> str:
    """``version_at``: the newest version not thrown out. ``picture_at``: the newest of all, which is the picture. ``emptied_at``: the newest run that ended the last
    claims with a reason. One that found no claim and had none to end is no answer: a broken prompt does that every time.
    ``trigger_at``: when the oldest message or winner since then could have started a run, or None. The oldest, because
    the newest is always fresh while Juniper keeps writing. ``first_try``: no run has ended since it came, or since Prime came back, and one is on its way or
    Prime came back a moment ago. After hours with Prime off the oldest message is old before any run could start.

    The design also lists "capped". That cannot happen on its own: a cap needs runs in the last 24 h, so the lane either has a
    fresh result or those runs all came to nothing, and that is dark. Capped triggers are counted under ``runs``."""
    if emptied_at and (picture_at is None or emptied_at > picture_at):
        # It looked, and no claim still held; the version before it is no picture any more. A later run that found
        # nothing new leaves it empty, so that is not "unchanged".
        if now - max(emptied_at, unchanged_at or emptied_at) <= DAY:
            return "emptied"
        unchanged_at = None
    if version_at and now - version_at <= DAY:
        return "ok"
    if unchanged_at and now - unchanged_at <= DAY:
        return "unchanged"  # it looked, and the picture still held
    if trigger_at is None:
        return "quiet"
    if presence_off:
        return "presence_off"
    if not finished and now - (first_run_at or up_since) <= DAY:
        return "starting"
    if first_try or now - trigger_at <= DEADLINE:
        return "waiting"  # a run may wait this long for its seat
    return "dark"


def alerts_of(report: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(dedupe key, title, text) of what Juniper should know now. Counts and reasons only."""
    out = []
    today = report["at"][:10]
    if report["status"] == "dark":
        out.append((f"understanding:dark:{today}", "Orion's standing picture has stopped",
                    f"Something new happened, and no good picture was stored for over 24 hours. The last one is from "
                    f"{report['last_good_version_at'] or 'never'}. Runs in 24 h: {report['runs']['last_24h']}. "
                    f"Outcomes: {report['runs']['outcomes'] or 'none'}. Last error: {report['last_errors'] or 'none'}. See /understanding/health."))
    for c in report["picture"]["collapses"]:
        out.append((f"understanding:collapse:{c['id']}", "Orion's standing picture lost most of its claims in one run",
                    f"{c['lost']} of {c['claims_before']} claims went at {c['at'][:16]} UTC, {c['claims_after']} are left. "
                    f"Reasons: {c['lost_by_reason']}. The run ended as {c['outcome']}."))
    for kind, n in sorted(report["label_lost_by_kind"].items()):
        out.append((f"understanding:label:{kind}:{today}", f"Stored {kind} events have lost their words",
                    f"{n} {kind} event(s) of the last 24 hours have a blank label, so Orion's standing picture cannot read them. "
                    f"What writes them has changed."))
    return out


# ----------------------------------------------------------------------------------------------- the reads

class UnderstandingHealth:
    """``notify``: (title, text, dedupe key) -> was it sent. ``errors``: what the two loops last failed on."""

    def __init__(self, pool: Any, redis_getter: Callable[[], Any], notify: Callable[[str, str, str], Awaitable[bool]], *,
                 errors: Callable[[], dict[str, Any]] = dict,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.notify, self.errors, self.now = pool, redis_getter, notify, errors, now
        self.up_since = now()
        self.told: dict[str, datetime] = {}
        self.last_error: Optional[str] = None
        self.failed_checks = 0

    async def report(self, days: int = 1) -> dict[str, Any]:
        """``days``: how far back the counts go (14 for the review). The status and the grader's 7 days do not change with it."""
        now = self.now()
        since, day = {"since": now - timedelta(days=days)}, {"since": now - DAY}
        presence = parse_presence(await asyncio.wait_for(self.redis_getter().get(PRIME_PRESENCE_KEY), timeout=2.0))
        back = max((e.at for e in presence.recent if e.reason in BACK_ON), default=None) if presence else None
        async with self.pool.connection() as conn:
            records = await _all(conn, RECORDS_SQL, since)
            cited = {r["kind"]: int(r["n"]) for r in await _all(conn, CITED_SQL, since)}
            [good] = await _all(conn, LAST_GOOD_SQL)
            [started] = await _all(conn, STARTED_SQL, {"like": RUNS_LIKE, "hour": now - timedelta(hours=1), "day": now - DAY})
            [runs] = await _all(conn, RUNS_SQL, {"like": RUNS_LIKE})
            right_at = max((t for t in good.values() if t), default=now - DAY)
            [turn] = await _all(conn, OLDEST_TURN_SQL, {"since": right_at})
            [win] = await _all(conn, OLDEST_WINNER_SQL, {"since": right_at})
            triggers = [t for t in (turn["at"], win["at"] and win["at"] + AWAY_AFTER) if t and t <= now]
            [tries] = await _all(conn, TRIES_SQL, {
                "like": RUNS_LIKE, "since": (oldest := min(triggers, default=now)), "back": max(oldest, back or oldest), "young": now - DEADLINE})
            lost = {r["source_kind"]: int(r["n"]) for r in await _all(conn, LABEL_LOST_SQL, {**day, "kinds": sorted(LABEL_DEPENDENT_KINDS)})}
            versions = await _all(conn, GRADES_SQL, {"since": now - GRADE_WINDOW})
            checks = await _all(conn, CHECKS_SQL, {"since": now - GRADE_WINDOW})
            newest, claims = await read_picture(conn)
            released = [c for c in claims if c.released_concern_id]
            let_go = {r["head"]: r["since"] for r in await _all(conn, RELEASED_SINCE_SQL, {"ids": [c.claim_id for c in released]})}
            [memories] = await _all(conn, INVALIDATED_SQL)
            transitions = await _all(conn, PRESENCE_ROWS_SQL, since)
        changes = [picture_change(r) for r in records if r["outcome"] not in ("capped", "skipped_presence_off")]
        versions_ms = [float(r["elapsed_ms"]) for r in records if r["elapsed_ms"]]  # 0: the model was not asked
        just_back = back is not None and now - back <= BACK_ON_GRACE
        reasons = Counter(evidence_text(r).reason for r in transitions)
        return {
            "at": now.isoformat(), "days": days,
            "status": lane_status(
                now=now, version_at=good["version_at"], picture_at=newest["created_at"] if newest else None, unchanged_at=good["unchanged_at"], emptied_at=good["emptied_at"],
                trigger_at=min(triggers, default=None), first_try=not tries["ended"] and (tries["flying"] or just_back),
                presence_off=presence_now(presence, now)[0] == "off", first_run_at=runs["first_at"],
                finished=int(runs["finished"]), up_since=self.up_since),
            "last_good_version_at": good["version_at"].isoformat() if good["version_at"] else None,
            "runs": {"last_1h": int(started["hour"]), "last_24h": int(started["day"]),
                     "outcomes": dict(Counter(r["outcome"] for r in records)),
                     "misses": _each(UnderstandingMissOutcome, Counter(r["outcome"] for r in records)),
                     "version_model_ms": {"n": len(versions_ms), "median": _middle(versions_ms), "p95": _middle(versions_ms, 0.95)}},
            "picture": {"version_id": newest["version_id"] if newest else None, "claims": len(claims),
                        "collapse_limit": PICTURE_LOST_ALERT,
                        "collapses": [c for c in changes if collapsed(c) and c["at"] > (now - DAY).isoformat()],
                        "runs": changes[-RUNS_LISTED:]},
            "claims": refusals(records),
            "released_concerns": {"claims": len(released), "of": len(claims), "share": _share(len(released), len(claims)),
                                  "each": [_released(c, let_go.get(c.claim_id), now) for c in released]},
            "kinds": kinds(records, cited), "label_lost_by_kind": lost,
            "invalidated_memories": _memories(memories, {c.claim_id for c in claims}),
            "presence_transition": {"rows": len(transitions), "state_missing": reasons["fields_missing"]},
            "grader": grading(versions, checks, now=now),
            "last_errors": {k: v for k, v in self.errors().items() if v},
        }

    async def check(self) -> int:
        """Sends each alert once. Returns how many were sent."""
        now, sent = self.now(), 0
        self.told = {k: t for k, t in self.told.items() if now - t < 2 * DAY}
        alerts = alerts_of(await self.report())
        before = await self._told_before([a[0] for a in alerts if a[0] not in self.told], now)
        for key, title, text in alerts:
            if key not in self.told and key not in before and await self.notify(title, text, key):
                self.told[key] = now
                sent += 1
        return sent

    async def _told_before(self, keys: list[str], now: datetime) -> set[str]:
        """Sent by an earlier process. When that cannot be read the alert goes out: twice is better than never."""
        if not keys:
            return set()
        try:
            async with self.pool.connection() as conn:
                return {r["dedupe_key"] for r in await _all(conn, TOLD_SQL, {"keys": keys, "since": (now - 2 * DAY).astimezone(timezone.utc).replace(tzinfo=None)})}
        except Exception as exc:  # noqa: BLE001
            logger.warning("understanding_alerts_told_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
            return set()

    async def check_failed(self, exc: Exception) -> None:
        """A check that cannot read its tables sends no alert at all, so that is an alert of its own."""
        self.last_error = f"{type(exc).__name__}: {exc}"[:300]
        self.failed_checks += 1
        now = self.now()
        key = f"understanding:check_failed:{now:%Y-%m-%d}"
        if self.failed_checks >= FAILED_CHECKS_ALERT and key not in self.told and key not in await self._told_before([key], now) and await self.notify(
                "Nobody is watching Orion's standing picture",
                f"The last {self.failed_checks} checks of it failed, so no other alert about it can come. Last error: {self.last_error}", key):
            self.told[key] = now

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.check()
                self.last_error, self.failed_checks = None, 0
            except Exception as exc:  # noqa: BLE001 -- look again in ten minutes; /understanding/health shows it
                logger.exception("understanding_health_check_failed")
                try:
                    await self.check_failed(exc)
                except Exception:  # noqa: BLE001 -- the notice could not be sent either: the next check tries again
                    logger.exception("understanding_health_notice_failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=CHECK_SEC)
            except asyncio.TimeoutError:
                pass


def _released(claim: UnderstandingClaimV1, since: Optional[datetime], now: datetime) -> dict[str, Any]:
    new = [c.occurred_at for c in claim.citations if since and c.occurred_at > since]
    return {"claim_id": claim.claim_id, "released_concern_id": claim.released_concern_id,
            "days_since_let_go": round((now - since) / DAY, 1) if since else None,
            "new_events_since": len(new), "newest_event_at": max(new).isoformat() if new else None}


def _memories(row: Mapping[str, Any], picture: set[str]) -> dict[str, Any]:
    """Does a claim leave when the memory it rests on is taken back? ``unexercised``: none ever did, so nothing is shown."""
    before, after = set(row["before"] or ()), set(row["after"] or ())
    return {"invalidated": int(row["invalidated"]), "claims_that_cited_one": len(before), "stored_after_it_was_taken_back": len(after),
            "still_in_the_picture": len((before | after) & picture),
            "state": "unexercised" if not before | after else "failing" if after else "clean"}
