"""Read-only feed for the Mind view (static/mind.html): Orion's mind as boxes, with stored rows as their lights.

The boxes, arrows and words come from ``config/mind_view/mind_map.yaml``. The rules (what is running, where a bus step
belongs) are in ``orion/integration/mind_map.py``. This module only reads rows and hands them over.

* ``GET /api/mind-view/map`` -- the map.
* ``GET /api/mind-view/state`` -- per feed: its lights in the last hours, newest row, writer's last sighting and status.
* ``GET /api/mind-view/part/{part}`` -- the newest rows of one part.
* ``GET /api/mind-view/exchanges`` -- recent exchanges (one correlation id each) that can be picked for a replay.
* ``GET /api/mind-view/replay/{correlation_id}`` -- one exchange's stored steps, placed on the map, with its holes.
* ``GET /api/mind-view/coverage`` -- per kind, how many rows have an id and a stored path; and where the newest paths land.

Nothing here writes, and nothing calls ``/temporal-self/now`` (that would register as Orion seeing something).
Spec: docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Iterable, Mapping, Optional

from fastapi import APIRouter, HTTPException, Query

from orion.integration import mind_map as mm
from orion.mind_atlas.normalize import normalize_node
from orion.sky_trail.resolve import GRAPH_STALE_SEC
from orion.sky_trail.verdicts import severity_of
from orion.temporal_self.catchup import EPISODE_KINDS, SPLIT_KIND
from orion.temporal_self.now import now_label
from scripts import inner_sky_routes as sky
from scripts.mind_atlas_routes import _json, shape_work_list
from scripts.mind_atlas_routes import _rows as _atlas_rows

logger = logging.getLogger("orion-hub.mind-view")

router = APIRouter(prefix="/api/mind-view", tags=["mind"])

DAYS = 28
BASELINE_TTL_SEC = 3600.0  # 28-day gaps, delays and cites move slowly
COVERAGE_TTL_SEC = 3600.0  # 18.5 s in one cold run: never on a page load
PARTIAL_TTL_SEC = 300.0  # an answer with a hole in it (one table's read failed) is worked out again this soon, not after an hour
RETRY_SEC = 60.0  # a slow read that failed waits this long, so an open page cannot hammer a struggling database
MAX_LIGHTS = 20000
ORDER_NOTE = "order of arrival, not cause"
READ_MS, COVERAGE_MS = 15_000, 60_000  # a hung read must not hold one of Hub's worker threads
# The exchange list looks at ids newest first, this many at a time, and stops at a bound it then reports.
SCAN_CHUNK, SCAN_MAX_IDS, SCAN_SEC = 400, 12_000, 6.0


def _rows(sql: str, params: Mapping[str, Any], timeout_ms: int = READ_MS) -> list[dict[str, Any]]:
    return _atlas_rows(sql, params, timeout_ms=timeout_ms)


NOTES = "_prime_notes"  # beside the feeds in the baselines: a name no feed can have

# --------------------------------------------------------------------------- slow facts, kept for an hour


def _has_hole(value: Any) -> bool:
    """True when one of the reads behind this answer failed, so part of it says "not known"."""
    return isinstance(value, dict) and any(isinstance(v, dict) and (v.get("failed") or v.get("n", 0) is None) for v in value.values())


class Kept:
    """One value worked out at most once per ``ttl``. ``peek`` never makes a caller wait: it starts the work on a thread
    and gives back what there is, which is None until the first result. A failure is tried again after ``RETRY_SEC``, and
    an answer with a hole in it after ``PARTIAL_TTL_SEC``."""

    def __init__(self, work, ttl: float) -> None:
        self._work, self._ttl = work, ttl
        self._lock = threading.Lock()
        self._busy = False
        self._failed_at: Optional[float] = None
        self.value: Any = None
        self.as_of: Optional[float] = None
        self.error: Optional[str] = None

    def _run(self) -> None:
        try:
            self.value, self.as_of, self.error, self._failed_at = self._work(), time.time(), None, None
        except Exception as exc:  # noqa: BLE001 - the page shows the error; the next call tries again
            logger.warning("mind %s failed: %s", self._work.__name__, exc)
            self.error, self._failed_at = str(getattr(exc, "detail", exc))[:200], time.time()

    def _stale(self) -> bool:
        if self._failed_at is not None and time.time() - self._failed_at < RETRY_SEC:
            return False
        return self.as_of is None or time.time() - self.as_of > (min(self._ttl, PARTIAL_TTL_SEC) if _has_hole(self.value) else self._ttl)

    def peek(self) -> Any:
        with self._lock:
            start = self._stale() and not self._busy
            self._busy = self._busy or start
        if start:

            def go() -> None:
                try:
                    self._run()
                finally:
                    self._busy = False

            threading.Thread(target=go, name="mind-kept", daemon=True).start()
        return self.value


def _tables() -> list[mm.Feed]:
    """Feeds outside the sky table, plus the sky table itself. Names come from the repo's own map file."""
    out = [f for f in mm.load_map().feeds if f.kind is None]
    for f in out:
        for name in (f.table, f.at, f.label or "x"):
            if not mm._IDENT.match(name):
                raise HTTPException(500, f"bad name in mind_map.yaml: {name!r}")
    return out


def _safe(sql: str, params: Mapping[str, Any]) -> Optional[list[dict[str, Any]]]:
    """None when this one read failed. One bad column or table then costs its own feed, never the whole page."""
    try:
        return _rows(sql, params)
    except HTTPException:  # _rows logged the reason
        return None


def _unreadable(tables: Iterable[str]) -> dict[str, str]:
    """table -> why this database login cannot read it, asked of the live database. A table that is fine is left out."""
    got = _safe(
        """
        SELECT t AS name, to_regclass('public.' || t) IS NOT NULL AS there,
               coalesce(has_table_privilege(to_regclass('public.' || t)::oid, 'SELECT'), false) AS may
        FROM unnest(CAST(:tables AS text[])) AS t
        """, {"tables": sorted(set(tables))})
    return {str(r["name"]): f"table {r['name']} is not in this database" if not r["there"] else f"Hub's login may not read {r['name']}"
            for r in got or [] if not (r["there"] and r["may"])}


def _baselines() -> dict[str, dict[str, Any]]:
    """feed key -> rows in 28 days, the 99th percentile gap and delay (seconds), cites by organ, and how often Prime's
    catch-up showed the kind. A table that could not be read is ``{"failed": True}``."""
    out: dict[str, dict[str, Any]] = {}
    for r in _rows(
        """
        SELECT source_kind AS key, count(*) AS n,
               percentile_cont(0.99) WITHIN GROUP (ORDER BY gap) AS gap,
               percentile_cont(0.99) WITHIN GROUP (ORDER BY greatest(delay, 0)) AS delay
        FROM (SELECT source_kind, extract(epoch FROM ingested_at - occurred_at) AS delay,
                     extract(epoch FROM occurred_at - lag(occurred_at) OVER (PARTITION BY source_kind ORDER BY occurred_at)) AS gap
              FROM temporal_self_event
              WHERE occurred_at > now() - make_interval(days => :days) AND occurred_at <= now()) x
        GROUP BY source_kind
        """, {"days": DAYS}):
        out[str(r["key"])] = {"n": int(r["n"]), "gap": r["gap"], "delay": r["delay"], "cites": {}}
    for f in _tables():
        # Sky rows arrive minutes after they happened. Without that delay the now would read quiet between two arrivals.
        delay = "extract(epoch FROM ingested_at - occurred_at)" if f.table == mm.SKY_TABLE else "NULL::float8"
        got = _safe(
            f"""
            SELECT count(*) AS n, percentile_cont(0.99) WITHIN GROUP (ORDER BY gap) AS gap,
                   percentile_cont(0.99) WITHIN GROUP (ORDER BY greatest(delay, 0)) AS delay
            FROM (SELECT extract(epoch FROM {f.at} - lag({f.at}) OVER (ORDER BY {f.at})) AS gap, {delay} AS delay FROM {f.table}
                  WHERE {f.at} > now() - make_interval(days => :days) AND {f.at} <= now()) x
            """, {"days": DAYS})
        if not got:
            out[f.key] = {"failed": True}
            continue
        r = got[0]
        out[f.key] = {"n": int(r["n"]), "gap": r["gap"], "delay": r["delay"] if f.table == mm.SKY_TABLE else None, "cites": {}}
    for r in _rows(
        """
        SELECT e.source_kind AS key, u.citing_organ AS organ, count(*) AS n
        FROM experience_use u JOIN temporal_self_event e ON e.event_id = u.event_id
        WHERE u.cited_at > now() - make_interval(days => :days)
        GROUP BY 1, 2 ORDER BY 3 DESC
        """, {"days": DAYS}):
        if str(r["key"]) in out:
            out[str(r["key"])]["cites"][str(r["organ"])] = int(r["n"])
    # What the catch-up really showed, from the note on Prime's own act. A long note is cut, so these are "at least".
    for r in _rows(
        """
        SELECT split_part(trim(ref), ':', 1) AS key, count(*) AS n, extract(epoch FROM max(opened_at)) AS last
        FROM grammar_acts, regexp_split_to_table(substring(outcome_note FROM 'shown_episodes: ([^|]*)'), ',') AS ref
        WHERE actor = 'prime' AND opened_at > now() - make_interval(days => :days) AND outcome_note LIKE '%shown_episodes:%'
        GROUP BY 1
        """, {"days": DAYS}):
        if str(r["key"]) in out:
            out[str(r["key"])]["shown"] = {"n": int(r["n"]), "last": float(r["last"])}
    # How many notes that list was read from. A list that stops being written, or changes its form, then shows here.
    notes = _rows(
        """
        SELECT count(*) AS acts, count(*) FILTER (WHERE outcome_note LIKE '%shown_episodes:%') AS marked,
               count(*) FILTER (WHERE outcome_note ~ 'shown_episodes: [a-z_]+:') AS parsed
        FROM grammar_acts WHERE actor = 'prime' AND opened_at > now() - make_interval(days => :days)
        """, {"days": DAYS})
    if notes:
        out[NOTES] = {k: int(notes[0][k]) for k in ("acts", "marked", "parsed")}
    return out


def _proofs() -> dict[str, dict[str, Any]]:
    """"from>to" -> of how many rows how many show a built join in 28 days, and the newest.
    since: when the evidence began, if that was inside the 28 days. n is None when the read failed, with why."""
    m = mm.load_map()
    out: dict[str, dict[str, Any]] = {}
    for a, b, _what, state, *proof in m.raw.get("joins") or []:
        if state != mm.BUILT:
            continue
        sql = mm.PROOFS[proof[0]][2]
        params = {"days": DAYS, "kinds": [f.key for f in m.feeds if f.part == a and f.kind],
                  "organs": list((m.parts.get(b) or {}).get("organs") or [])}
        got = _safe(sql, {k: v for k, v in params.items() if f":{k}" in sql})
        since = sky._epoch(got[0].get("since")) if got else None
        if since is not None and since < time.time() - (DAYS - 1) * 86400:
            since = None  # the evidence is as old as the window, so "in 28 days" is true
        out[f"{a}>{b}"] = ({"n": int(got[0]["n"]), "total": int(got[0]["total"]), "last": sky._epoch(got[0]["last"]), "since": since} if got else
                           {"n": None, "total": None, "last": None, "since": None,
                            "why": "; ".join(_unreadable(mm.proof_tables(proof[0])).values()) or "the read failed; Hub's log has the reason"})
    return out


def _paths_on_map() -> dict[str, Any]:
    """Where every step stored in 24 hours lands: all of them, so a service that speaks once an hour counts too. A rising "not on the
    map" means that the map fell behind the bus. Nothing keeps this number: it can be worked out again for as long as the paths are kept."""
    pairs = _rows("""SELECT s->>'organ' AS organ, s->>'channel' AS channel, count(*) AS n, extract(epoch FROM min(segment_started_at)) AS first
                     FROM bus_tract, jsonb_array_elements(CASE WHEN jsonb_typeof(steps) = 'array' THEN steps ELSE '[]'::jsonb END) AS s
                     WHERE segment_started_at > now() - interval '24 hours' GROUP BY 1, 2""", {}, COVERAGE_MS)
    whole = _rows("""SELECT count(*) AS paths, coalesce(sum(step_count), 0) AS steps FROM bus_tract
                     WHERE segment_started_at > now() - interval '24 hours'""", {}, COVERAGE_MS)[0]
    got = mm.census(mm.load_map(), pairs)
    got["counts"]["missing"] = max(0, int(whole["steps"]) - got["counts"]["stored"])
    return {"paths": int(whole["paths"]), **got}


def _coverage() -> dict[str, Any]:
    return {"paths": _paths_on_map(), "kinds": _kinds_with_path()}


def _kinds_with_path() -> list[dict[str, Any]]:
    return [{"kind": str(r["kind"]), "rows": int(r["n"]), "with_id": int(r["ids"]), "with_path": int(r["paths"])} for r in _rows(
        """
        WITH e AS (SELECT source_kind, correlation_id FROM temporal_self_event
                   WHERE occurred_at > now() - interval '24 hours'),
             p AS (SELECT DISTINCT t.correlation_id FROM bus_tract t
                   JOIN (SELECT DISTINCT correlation_id FROM e WHERE correlation_id IS NOT NULL) i USING (correlation_id))
        SELECT e.source_kind AS kind, count(*) AS n, count(e.correlation_id) AS ids, count(p.correlation_id) AS paths
        FROM e LEFT JOIN p USING (correlation_id) GROUP BY 1 ORDER BY 2 DESC
        """, {}, COVERAGE_MS)]


BASELINES = Kept(_baselines, BASELINE_TTL_SEC)
COVERAGE = Kept(_coverage, COVERAGE_TTL_SEC)
JOINS = Kept(_proofs, BASELINE_TTL_SEC)


# --------------------------------------------------------------------------- state


def _lights(hours: int, failed: set[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in _rows(
        """
        SELECT source_kind AS key, extract(epoch FROM occurred_at) AS t FROM temporal_self_event
        WHERE occurred_at > now() - make_interval(hours => :hours) AND occurred_at <= now()
        ORDER BY occurred_at LIMIT :cap
        """, {"hours": hours, "cap": MAX_LIGHTS}):
        out.setdefault(str(r["key"]), []).append(round(float(r["t"]), 1))
    for f in _tables():
        if f.table == mm.SKY_TABLE:
            continue  # the same rows again: the page draws them from the kinds
        got = _safe(
            f"SELECT extract(epoch FROM {f.at}) AS t FROM {f.table} WHERE {f.at} > now() - make_interval(hours => :hours) "
            f"AND {f.at} <= now() ORDER BY {f.at} LIMIT :cap", {"hours": hours, "cap": MAX_LIGHTS})
        if got is None:
            failed.add(f.key)
        out[f.key] = [round(float(r["t"]), 1) for r in got or []]
    return out


def _newest(failed: set[str]) -> dict[str, tuple[Optional[float], Optional[float]]]:
    """feed key -> (newest row happened, newest row arrived). A row dated in the future has not happened."""
    out = {str(r["key"]): (float(r["at"]), float(r["arrived"]) if r["arrived"] is not None else None) for r in _rows(
        """
        SELECT source_kind AS key, extract(epoch FROM max(occurred_at)) AS at, extract(epoch FROM max(ingested_at)) AS arrived
        FROM temporal_self_event WHERE occurred_at <= now() GROUP BY source_kind
        """, {})}
    for f in _tables():
        got = None if f.key in failed else _safe(f"SELECT extract(epoch FROM max({f.at})) AS at FROM {f.table} WHERE {f.at} <= now()", {})
        if not got:
            failed.add(f.key)
            continue
        out[f.key] = (float(got[0]["at"]) if got[0]["at"] is not None else None, None)
    return out


def _writers_seen(now: float) -> tuple[dict[str, float], Optional[str]]:
    """service -> when it last published anything, and why that could not be read."""
    try:
        services = sky.read_body(sky._graph_client(), now)["services"]
    except Exception as exc:  # noqa: BLE001 - status then says "not known", with this reason
        logger.warning("mind: bus graph read failed: %s", exc)
        return {}, str(exc)[:200]
    seen: dict[str, float] = {}
    for s in services:
        if s.get("last") is not None:
            node = normalize_node(s["id"])
            seen[node] = max(seen.get(node, 0.0), float(s["last"]))
    # The bus always talks. When no service has a recent time, the graph's own recorder stopped, not the services.
    newest = max(seen.values(), default=None)
    if newest is None or now - newest > GRAPH_STALE_SEC:
        return seen, "the bus graph is empty" if newest is None else f"the bus graph has not changed for {round((now - newest) / 60)} min"
    return seen, None


def shape_state(m: mm.MindMap, *, now: float, lights: Mapping[str, list[float]], newest: Mapping[str, tuple],
                base: Optional[Mapping[str, Mapping[str, Any]]], seen: Mapping[str, float], graph_error: Optional[str],
                failed: Iterable[str] = (), joins: Optional[Mapping[str, Any]] = None,
                unreadable: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """``base`` None: the slow facts are not worked out yet. ``failed``: tables that could not be read just now."""
    failed = {*failed, *(k for k, b in (base or {}).items() if b.get("failed"))}
    feeds: dict[str, dict[str, Any]] = {}
    cited: dict[str, int] = {}
    for f in m.feeds:
        b = {"n": 0, "gap": None, "delay": None, "cites": {}, "shown": None, **((base or {}).get(f.key) or {})}
        last, arrived = newest.get(f.key, (None, None))
        writer_last = seen.get(f.writer or "")
        status = mm.feed_status(now=now, last=last, rows_28d=b["n"], gap_p99=b["gap"], delay_p99=b["delay"],
                                writer_last=writer_last, writer_known=graph_error is None and f.writer is not None,
                                retired=f.retired is not None)
        if f.key in failed or (base is None and status not in (mm.RETIRED, mm.NEVER)):
            status = mm.NOT_READ
        sums = {o: int(n) for o, n in b["cites"].items()}
        cited[f.part] = cited.get(f.part, 0) + sum(sums.values())
        feeds[f.key] = {"part": f.part, "status": status, "last_happened": last, "last_arrived": arrived,
                        "window_sec": mm.window_sec(b["gap"], b["delay"]), "rows_28d": b["n"], "writer_last": writer_last,
                        "cites_28d": sums, "lights": list(lights.get(f.key, ())),
                        # Why a feed was not read: "failed" (the read broke) or "waiting" (the slow facts come after a restart).
                        "not_read": "failed" if f.key in failed else "waiting" if base is None else None,
                        "why_not": (unreadable or {}).get(f.table) if f.key in failed else None,
                        # Two different facts. What the code of this image lists, and what Prime's own acts say was shown.
                        "prime_lists": "some rows" if f.kind == SPLIT_KIND else "each row" if f.kind in EPISODE_KINDS else None,
                        "prime_shown_28d": b["shown"]}
    direct = {f.part for f in m.feeds if f.kind is None and any(s != f.writer for s in m.readers.get(f.table, ()))}
    direct |= {f.part for f in m.feeds if feeds[f.key]["prime_shown_28d"]}
    has_feed = {f.part for f in m.feeds}
    return {"as_of": now, "feeds": feeds, "bus_error": graph_error, "joins": joins, "prime_notes": (base or {}).get(NOTES),
            # No service is declared to read it, and nothing cited its rows. It cannot say "nobody reads this".
            "in_shadow": [] if base is None else sorted(p for p in has_feed if p not in direct and not cited.get(p))}


@router.get("/map")
def mind_map_route() -> dict[str, Any]:
    return mm.page_map(mm.load_map())


@router.get("/state")
def state(hours: int = Query(default=12, ge=1, le=24)) -> dict[str, Any]:
    now = time.time()
    seen, graph_error = _writers_seen(now)
    failed: set[str] = set()
    lights = _lights(hours, failed)
    newest = _newest(failed)
    out = shape_state(mm.load_map(), now=now, lights=lights, newest=newest, base=BASELINES.peek(), seen=seen, graph_error=graph_error,
                      failed=failed, joins=JOINS.peek(), unreadable=_unreadable(failed) if failed else None)
    return {**out, "hours": hours, "baselines_as_of": BASELINES.as_of, "baselines_error": BASELINES.error}


@router.get("/coverage")
def coverage() -> dict[str, Any]:
    """Never waits: null until the first result after a restart, and always with the time it was worked out."""
    got = COVERAGE.peek() or {}
    return {"kinds": got.get("kinds"), "paths": got.get("paths"), "as_of": COVERAGE.as_of, "error": COVERAGE.error}


# --------------------------------------------------------------------------- one part, and exchanges


def _label(row: Mapping[str, Any]) -> str:
    return now_label(str(row["source_kind"]), row.get("label"), row.get("verdict"), sky._payload(row.get("payload_json")))


@router.get("/part/{part}")
def part(part: str, limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    m = mm.load_map()
    if part not in m.parts:
        raise HTTPException(404, "no such part")
    kinds = [f.key for f in m.feeds if f.part == part and f.kind]
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    everything = any(f.table == mm.SKY_TABLE for f in m.feeds if f.part == part and f.kind is None)
    if kinds or everything:
        for r in _rows(
            """
            SELECT event_id, source_kind, occurred_at, label, verdict, payload_json, correlation_id FROM temporal_self_event
            WHERE occurred_at <= now() AND (:everything OR source_kind = ANY(:kinds)) ORDER BY occurred_at DESC LIMIT :n
            """, {"kinds": kinds, "everything": everything, "n": limit}):
            rows.append({"t": sky._epoch(r["occurred_at"]), "feed": r["source_kind"], "label": _label(r),
                         "ref": f"experience:{r['event_id']}", "corr": r["correlation_id"] or None,
                         "severity": severity_of(r.get("verdict"), sky._payload(r.get("payload_json")))})
    for f in _tables():
        if f.part != part or f.table == mm.SKY_TABLE:
            continue
        col = f"left({f.label}::text, 200)" if f.label else "NULL"
        got = _safe(f"SELECT {f.at} AS t, {col} AS label FROM {f.table} WHERE {f.at} <= now() "
                    f"ORDER BY {f.at} DESC LIMIT :n", {"n": limit})
        if got is None:
            failed.append(f.key)
        rows += [{"t": sky._epoch(r["t"]), "feed": f.key, "label": r["label"] or "", "ref": None, "corr": None, "severity": None}
                 for r in got or []]
    rows.sort(key=lambda r: -(r["t"] or 0))
    return {"part": part, "rows": rows[:limit], "failed": failed}


def shape_exchanges(events: list[Mapping[str, Any]], paths: Mapping[str, Mapping[str, Any]], part_of: Mapping[str, str],
                    chat: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Sky rows grouped by correlation id, newest first. ``chat``: ids known to be chat turns, whatever rows they have so far. An exchange with no stored path says so."""
    by_id: dict[str, dict[str, Any]] = {}
    for r in events:
        corr = str(r["correlation_id"])
        severity = severity_of(r.get("verdict"), sky._payload(r.get("payload_json")))
        kind = str(r["source_kind"])
        item = by_id.setdefault(corr, {"corr": corr, "t": sky._epoch(r["occurred_at"]), "label": _label(r), "kind": kind,
                                       "lane": "chat" if corr in chat else "background", "trouble": None, "parts": [], "rows": 0})
        item["rows"] += 1
        if kind == "chat_turn":
            item.update(lane="chat", label=_label(r), kind=kind)
        if severity == "red" or (severity == "amber" and item["trouble"] is None):
            item["trouble"] = severity
        if part_of.get(kind) and part_of[kind] not in item["parts"]:
            item["parts"].append(part_of[kind])
    for corr, item in by_id.items():
        p = paths.get(corr)
        item["steps"] = int(p["steps"]) if p else None
        item["seconds"] = max(0.0, float(p["ended"]) - float(p["began"])) if p else None
        item["cut"] = bool(p["cut"]) if p else False
    return sorted(by_id.values(), key=lambda i: -i["t"])


MAX_STRETCHES = 100  # of one exchange; the most seen for one id in 28 days is 22
SETTLE_SEC = 300.0  # a path is stored after 2 quiet minutes; after 5, one that a recorder restart lost is not waited for
# A run's record is often written some seconds after its last step. In 30 days, 4,201 paths: the whole ones ended at most 12.5 s
# before the first write, and the 4 that lost the run's closing steps ended 140 s or more before it.
LATE_WRITE_SEC = 30.0


def _runs_of(turns: list[str]) -> list[dict[str, Any]]:
    """The runs that answered these chat turns: run, turn, the first and the last write to the run's record, and how long
    ago the last was, by the database's own clock. The record is written as the run ends, in up to four pieces.
    A message that a durable run answered keeps its own id for the words and the storage, and each attempt at the answer
    works under an id of its own. The two are one exchange."""
    return _rows(
        """
        SELECT correlation_id AS run, chat_correlation_id AS turn, extract(epoch FROM created_at AT TIME ZONE 'UTC') AS first,
               extract(epoch FROM updated_at AT TIME ZONE 'UTC') AS done, extract(epoch FROM now() - (updated_at AT TIME ZONE 'UTC')) AS ago
        FROM harness_turn_trace WHERE chat_correlation_id = ANY(:turns) ORDER BY created_at
        """, {"turns": turns}) if turns else []


def _short(run: Mapping[str, Any], ended: Mapping[str, float]) -> bool:
    """The run's stored path stops well before its record was first written, or there is none. Not the last write: a late
    piece of the record can come after the last step."""
    return ended.get(str(run["run"]), 0.0) < float(run["first"]) - LATE_WRITE_SEC


def _unsettled(runs: Iterable[Mapping[str, Any]], ended: Mapping[str, float]) -> set[str]:
    """Turns whose stored path still ends before their run did. Their first few steps are stored long before the rest.
    Against the last write, not the first as in ``_short``: waiting too long only delays Live, and playing too early loses
    the rest of the turn. The allowance is safe: a path is stored after 2 quiet minutes, so what ends this close to the
    last write was followed by quiet.
    A run that is "done" in the future is a clock fault, and nothing waits for it."""
    return {str(r["turn"]) for r in runs if -60 < float(r["ago"]) < SETTLE_SEC
            and any(ended.get(str(i), 0.0) < float(r["done"]) - LATE_WRITE_SEC for i in (r["run"], r["turn"]))}


def _join_paths(paths: Iterable[Mapping[str, Any]], turn_of: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """The stored paths of an exchange as one: a turn's own and those of the runs that answered it."""
    out: dict[str, dict[str, Any]] = {}
    for p in paths:
        corr = str(p["correlation_id"])
        corr, had = turn_of.get(corr, corr), out.get(turn_of.get(corr, corr))
        out[corr] = {"steps": int(p["steps"]) + (had["steps"] if had else 0), "cut": bool(p["cut"]) or bool(had and had["cut"]),
                     "began": min(float(p["began"]), had["began"]) if had else float(p["began"]),
                     "ended": max(float(p["ended"]), had["ended"]) if had else float(p["ended"])}
    return out


@router.get("/exchanges")
def exchanges(
    lane: str = Query(default="all", pattern="^(all|chat|background)$"),
    trouble: bool = Query(default=False),
    part: Optional[str] = Query(default=None, max_length=60),
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    m = mm.load_map()
    part_of = {f.key: f.part for f in m.feeds if f.kind}
    kinds = [k for k, p in part_of.items() if (part is None or p == part) and (lane != "chat" or k == "chat_turn")]
    began = time.monotonic()
    ids = _rows(
        """
        SELECT coalesce(h.chat_correlation_id, e.correlation_id) AS corr, extract(epoch FROM max(e.occurred_at)) AS last
        FROM temporal_self_event e LEFT JOIN harness_turn_trace h ON h.correlation_id = e.correlation_id
        WHERE e.occurred_at > now() - make_interval(hours => :hours) AND e.occurred_at <= now()
          AND e.correlation_id IS NOT NULL AND e.source_kind = ANY(:kinds)
        GROUP BY 1 ORDER BY 2 DESC LIMIT :cap
        """, {"hours": hours, "kinds": kinds, "cap": SCAN_MAX_IDS + 1})
    out: list[dict[str, Any]] = []
    seen = followable = 0
    dropped = False
    # Newest first, until there are ``limit`` that can be followed. What was not looked at is said, never dropped in silence.
    while seen < min(len(ids), SCAN_MAX_IDS) and followable < limit and time.monotonic() - began < SCAN_SEC:
        chunk = [str(r["corr"]) for r in ids[seen:min(seen + SCAN_CHUNK, SCAN_MAX_IDS)]]
        seen += len(chunk)
        runs = _runs_of(chunk)
        turn_of = {str(r["run"]): str(r["turn"]) for r in runs}
        # Every row of those ids, so an exchange keeps its true lane and trouble.
        events = [{**e, "correlation_id": turn_of.get(str(e["correlation_id"]), e["correlation_id"])} for e in _rows(
            """
            SELECT correlation_id, source_kind, occurred_at, label, verdict, payload_json FROM temporal_self_event
            WHERE correlation_id = ANY(:ids) AND occurred_at > now() - make_interval(hours => :hours) AND occurred_at <= now()
            ORDER BY occurred_at DESC
            """, {"hours": hours, "ids": [*chunk, *turn_of]})]
        chat = set(turn_of.values())  # the chat_turn row itself reaches the now about 5 minutes late
        want = {i["corr"] for i in shape_exchanges(events, {}, part_of, chat)
                if (lane == "all" or i["lane"] == lane) and (not trouble or i["trouble"])}
        stored = _rows(
            """
            SELECT correlation_id, sum(step_count) AS steps, bool_or(truncated) AS cut,
                   extract(epoch FROM min(segment_started_at)) AS began, extract(epoch FROM max(ended_at)) AS ended
            FROM bus_tract WHERE correlation_id = ANY(:ids) GROUP BY 1
            """, {"ids": sorted(want) + [run for run, turn in turn_of.items() if turn in want]}) if want else []
        ended = {str(p["correlation_id"]): float(p["ended"]) for p in stored}
        waits = _unsettled(runs, ended)
        short = {str(r["turn"]) for r in runs if _short(r, ended)}
        for item in shape_exchanges([e for e in events if str(e["correlation_id"]) in want], _join_paths(stored, turn_of), part_of, chat):
            item["settled"] = item["corr"] not in waits
            item["run_short"] = item["corr"] in short  # settled or not: a run's path is not stored to its end
            if followable == limit:
                dropped = True
                break
            out.append(item)
            followable += item["steps"] is not None
    cut = dropped or seen < len(ids)
    # How far back the list is whole. Older exchanges in the window were not listed.
    back_to = None if not cut else out[-1]["t"] if dropped else float(ids[seen - 1]["last"])
    return {"as_of": time.time(), "exchanges": out, "cut": cut, "back_to": back_to}


def _near(moment: Any) -> list[dict[str, Any]]:
    """Rows close in time that do have an id. Near in time, not on a path: the page says so."""
    return [{"t": sky._epoch(r["occurred_at"]), "kind": r["source_kind"], "label": _label(r), "corr": r["correlation_id"]}
            for r in _rows(
        """
        SELECT source_kind, occurred_at, label, verdict, payload_json, correlation_id FROM temporal_self_event
        WHERE correlation_id IS NOT NULL AND occurred_at BETWEEN CAST(:at AS timestamptz) - interval '5 minutes'
              AND CAST(:at AS timestamptz) + interval '5 minutes'
        ORDER BY abs(extract(epoch FROM occurred_at - CAST(:at AS timestamptz))) LIMIT 6
        """, {"at": moment})]


def _work(segments: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Tokens and GPU seconds by the program that asked. None: not read yet. 0: read, and there was none.
    ``partial``: some stretch of the path is not read yet, so a total can still grow."""
    out: dict[str, Any] = {"tokens": None, "gpu_sec": None, "by": {}, "partial": False}
    for seg in segments:
        for column, key, fields in (("calls", "tokens", ("prompt_tokens", "completion_tokens")), ("gpu", "gpu_sec", ("held_sec",))):
            items = shape_work_list(seg.get(column))
            if items is None:
                out["partial"] = True
                continue
            out[key] = out[key] or 0
            for item in items:
                n = sum(float(item.get(f) or 0) for f in fields)
                out[key] += n
                by = out["by"].setdefault(("model gateway" if item.get("door") else normalize_node(item.get("holder"))) or "unknown", {"tokens": 0, "gpu_sec": 0})
                by[key] += n
    return out


@router.get("/replay/{correlation_id:path}")
def replay(correlation_id: str) -> dict[str, Any]:
    corr = correlation_id.strip()
    if not corr or len(corr) > 300:
        raise HTTPException(400, "not an id")
    if corr.startswith("experience:"):  # a light on the sky: find its id, or say why it has none
        found = _rows("SELECT correlation_id, source_kind, occurred_at, label, verdict, payload_json FROM temporal_self_event "
                      "WHERE event_id = :e", {"e": corr.removeprefix("experience:")})
        if not found:
            raise HTTPException(404, "no such row")
        if not found[0]["correlation_id"]:
            return {"correlation_id": None, "runs": [], "events": [], "beats": [], "chat": None, "work": None, "order_note": ORDER_NOTE,
                    "label": _label(found[0]), "why_no_path": f"no id: this {found[0]['source_kind']} row carries none",
                    "near": _near(found[0]["occurred_at"])}
        corr = str(found[0]["correlation_id"])
    turn = _rows("SELECT chat_correlation_id AS turn FROM harness_turn_trace WHERE correlation_id = :c "
                 "AND chat_correlation_id IS NOT NULL", {"c": corr})
    if turn:  # the id of a run that answered a chat message: the exchange is the message
        corr = str(turn[0]["turn"])
    answered = _runs_of([corr])
    runs = [str(r["run"]) for r in answered]
    ids = [corr, *runs]
    segments = _rows(
        """
        SELECT correlation_id, extract(epoch FROM segment_started_at) AS start, extract(epoch FROM ended_at) AS "end", steps, step_count,
               truncated, closed_by, calls, gpu
        FROM bus_tract WHERE correlation_id = ANY(:ids) ORDER BY segment_started_at DESC LIMIT :n
        """, {"ids": ids, "n": MAX_STRETCHES + 1})
    older_cut = len(segments) > MAX_STRETCHES  # the newest are kept: they hold the reply
    segments = segments[:MAX_STRETCHES][::-1]
    # Asked on its own: a run whose stretches were all left out above is still stored to its end.
    ended = {str(r["run"]): float(r["ended"]) for r in _rows(
        "SELECT correlation_id AS run, extract(epoch FROM max(ended_at)) AS ended FROM bus_tract WHERE correlation_id = ANY(:ids) GROUP BY 1",
        {"ids": runs})} if runs else {}
    for s in segments:
        s["steps"] = _json(s.get("steps"), [])
    events = [{"t": sky._epoch(r["occurred_at"]), "kind": r["source_kind"], "label": _label(r), "ref": f"experience:{r['event_id']}"}
              for r in _rows(
        """
        SELECT event_id, source_kind, occurred_at, label, verdict, payload_json FROM temporal_self_event
        WHERE correlation_id = ANY(:ids) ORDER BY occurred_at LIMIT 40
        """, {"ids": ids})]
    if not segments and not events:
        raise HTTPException(404, "no row has this id")
    out: dict[str, Any] = {"correlation_id": corr, "runs": runs, "older_cut": older_cut,
                           "runs_short": [str(r["run"]) for r in answered if _short(r, ended)], "order_note": ORDER_NOTE, "events": events, "why_no_path": None,
                           "chat": None, "work": _work(segments)}
    if not segments:
        fresh = events and time.time() - (events[-1]["t"] or 0) < 300
        out["why_no_path"] = ("not stored yet: a path is written after 2 quiet minutes" if fresh
                              else "no stored path: the row has this id, and the bus recorder has nothing for it")
        return {**out, "beats": []}
    # The words of the exchange, as the Cockpit already shows them.
    chat = _rows("SELECT left(prompt, 4000) AS prompt, left(response, 8000) AS response FROM chat_history_log "
                 "WHERE correlation_id = :c ORDER BY created_at LIMIT 1", {"c": corr})
    if chat and (chat[0]["prompt"] or chat[0]["response"]):
        out["chat"] = {"prompt": chat[0]["prompt"] or "", "response": chat[0]["response"] or ""}
    return {**out, **mm.shape_replay(mm.load_map(), segments)}
