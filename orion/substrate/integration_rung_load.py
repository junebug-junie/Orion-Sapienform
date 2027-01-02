"""What the integration test reads, for any 27-day window. The replay script and the weekly run share this code.

Every loader takes a reader (SQL text in, rows of text out, as psql -At prints them) and a ``Window``. FIXED is the
window of patches 1 and 2, and with it every query is the text the script has always sent
(orion/substrate/tests/test_integration_rung_load.py). Nothing here makes a score.
"""
from __future__ import annotations

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Mapping

import numpy as np

from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_controls as ic

Reader = Callable[[str], list[list[str]]]


class CannotMeasure(RuntimeError):
    """The window's records do not allow a measurement. The text says why."""


@dataclass(frozen=True)
class Window:
    """[start, end) in UTC, as the ISO text the queries carry."""

    start: str
    end: str

    @property
    def hours(self) -> int:
        return int((datetime.fromisoformat(self.end) - datetime.fromisoformat(self.start)).total_seconds() // 3600)

    @property
    def inside(self) -> str:
        return f"occurred_at >= '{self.start}' AND occurred_at < '{self.end}'"

    @property
    def hours_in(self) -> str:
        return f"extract(epoch FROM occurred_at - '{self.start}'::timestamptz) / 3600"

    def grid(self, hours: float) -> ir.Grid:
        return ir.window_grid(hours, self.hours, self.start)


FIXED = Window(ir.WINDOW_START, ir.WINDOW_END)


def window_ending(end: date) -> Window:
    """The window of the same length as the fixed one that ends at 00:00 UTC on ``end``."""
    stop = datetime(end.year, end.month, end.day, tzinfo=timezone.utc)
    return Window((stop - timedelta(hours=ir.WINDOW_HOURS)).isoformat(), stop.isoformat())


ELSE = "everything else"
# Which part a GPU wait's job belongs to: its durable workflow, else the bare holder name.
WORKFLOW_PART = {
    "curiosity.investigate": "inquiry", "curiosity.compaction": "inquiry", "reading.turn": "inquiry",
    "reading.resonance": "inquiry", "reverie.visual": "imagining", "dream.carry": "imagining", "dream.day": "imagining",
    "dream": "imagining", "orion-thought": "imagining",
}
# Named holders that belong to no part. cortex-exec and cortex-orch do not say which organ asked.
OTHER_HOLDERS = ("cortex-exec", "cortex-orch", "orion-topic-foundry", "orion-memory-consolidation", "orion-hub-retro", "operator")


def wait_part(holder: str, workflow: str) -> tuple[str, bool]:
    """(part or 'everything else', could it be placed)."""
    if workflow:
        return WORKFLOW_PART.get(workflow, ELSE), True
    if holder.startswith("durable-runs:curiosity-compaction"):
        return "inquiry", True
    if holder.startswith("durable-runs:compactor:"):
        return ELSE, True
    head = holder.split(":", 1)[0]
    if head in WORKFLOW_PART:
        return WORKFLOW_PART[head], True
    return ELSE, head in OTHER_HOLDERS


def count_queries(window: Window) -> dict[str, str]:
    """Counts printed beside the result. They change nothing."""
    first, last = window.start[:10], window.end[:10]
    return {
    "noticing": f"""SELECT m.trigger_kind, CASE WHEN m.trigger_kind = 'transport' THEN
  CASE WHEN m.trigger_reason LIKE 'transport:rpc_timeout%' THEN 'one call' ELSE 'whole route' END END AS grain, count(*)
FROM temporal_self_event e LEFT JOIN orion_metacog m ON m.id = e.source_ref
WHERE e.source_kind = 'metacog_observation' AND e.occurred_at >= '{first}' AND e.occurred_at < '{last}'
GROUP BY 1, 2 ORDER BY 3 DESC""",
    "outreach": f"""SELECT coalesce(client_meta->>'source', 'composed message') AS source, count(*),
  count(DISTINCT date_trunc('hour', created_at)) AS hours
FROM chat_history_log WHERE created_at >= '{first}' AND created_at < '{last}'
  AND (client_meta->>'unsolicited')::boolean GROUP BY 1 ORDER BY 2 DESC""",
    }


def census_query(window: Window) -> str:
    return f"SELECT source_kind, count(*) FROM temporal_self_event WHERE {window.inside} GROUP BY 1"


# Reasons in ir.LEFT_OUT that are facts about the fixed window, not about the kind.
_ABOUT_THE_FIXED_WINDOW = (ir._LATE, ir._RARE)


# Kinds that began after the parts were frozen, with the day each was placed. They are left out by the same rule as the kinds
# that started partway through the fixed window: too little history. The frozen lists and their hash do not change, so a
# weekly result stays comparable with the first one. Making one of these a part needs a dated revision of the spec.
ADDED_LATER: dict[str, str] = {
    "chore": "began 2026-12-22, after the parts were frozen; left out on 2026-12-23 for too little history",
    "letter_chore": "began 2026-12-23, after the parts were frozen; left out on 2026-12-23 for too little history",
    "camera_switch": "added 2026-12-24, after the parts were frozen; left out on 2026-12-24 for having no history yet",
    "camera_answer": "added 2026-12-25, after the parts were frozen; left out on 2026-12-25 for having no history yet",
    "choice_sitting": "added 2026-12-24, after the parts were frozen; left out because a reading, a curiosity run or a message already counts",
    "expectation_result": "added 2026-12-25, after the parts were frozen; left out because it is computed from what other parts did",
    "name_told": "added 2026-12-25, after the parts were frozen; left out for having no history yet",
    "name_correction": "added 2026-12-25, after the parts were frozen; left out for having no history yet",
    "who_told": "added 2026-12-29, after the parts were frozen; left out for having no history yet",
    "autopilot_turn": "added 2026-12-30, after the parts were frozen; left out because the chat turn it stands beside already counts",
    "embodied_roam": "added 2026-12-25, after the parts were frozen; left out on 2026-12-25 for having no history yet",
    "pursuit_moment": "added 2026-12-26, after the parts were frozen; left out on 2026-12-26 for having no history yet",
    "way_moment": "added 2026-12-29, after the parts were frozen; left out on 2026-12-29 for having no history yet",
    "wonder_sitting": "added 2026-12-27, after the parts were frozen; left out on 2026-12-27 for having no history yet",
    "look_back_day": "added 2026-12-29, after the parts were frozen; left out on 2026-12-29 for having no history yet",
    "feeling_noticed": "added 2026-12-30, after the parts were frozen; left out on 2026-12-30 for having no history yet",
    "mind_change": "added 2026-12-31, after the parts were frozen; left out on 2026-12-31 for having no history yet",
    "someone_moment": "added 2026-12-31, after the parts were frozen; left out on 2026-12-31 for having no history yet",
    "with_you_ask": "added 2026-12-31, after the parts were frozen; left out on 2026-12-31 for having no history yet",
    "feeling_rollup_lane_failed": "added 2026-12-31, after the parts were frozen; left out because it is a diagnostic, not an experience Orion lived",
    "understanding_version": "added 2026-12-24, after the parts were frozen; left out because the events a version is made of already count",
}


def census(counts: Mapping[str, int], window: Window) -> dict[str, dict]:
    """ir.census, with an honest reason for a window other than the fixed one. The list itself is frozen, so a kind left out
    then stays out, but "started partway through the window" is not said about a window it may fill.

    A kind in neither list raises ir.UnlistedKind."""
    out = ir.census({k: n for k, n in counts.items() if k not in ADDED_LATER})
    out |= {k: {"rows": n, "part": None, "left_out": ADDED_LATER[k]} for k, n in counts.items() if k in ADDED_LATER}
    if window != FIXED:
        for v in out.values():
            if v["left_out"] in _ABOUT_THE_FIXED_WINDOW:
                v["left_out"] = (f"left out when the parts were frozen: {v['left_out']} "
                                 f"({FIXED.start[:10]} to {FIXED.end[:10]}); not looked at again for this window")
    return out


def load_rows(read: Reader, window: Window) -> list[ir.Row]:
    """Rows of the parts' kinds and chat turns. chr(31) joins the names a row carries."""
    kinds = [k for ks in ir.PARTS.values() for k in ks] + ["chat_turn"]
    got = read(f"""SELECT e.source_kind, {window.hours_in}, e.source_ref, coalesce(e.correlation_id, ''),
      replace(array_to_string(coalesce(e.related_refs, '{{}}') || coalesce(e.payload_json->>'wake_ref', ''), chr(31)), '|', '/'),
      coalesce(e.payload_json->>'speaker', ''), coalesce(c.client_meta->>'source', ''),
      (e.source_kind = 'vision_percept' AND (coalesce(e.payload_json->>'event_type', '') = 'person_presence'
        OR coalesce(e.payload_json->>'entities', '') LIKE '%person%')), (coalesce(e.payload_json->>'wake_road', '') <> '')
      FROM temporal_self_event e LEFT JOIN chat_history_log c ON e.source_kind = 'chat_turn' AND c.correlation_id = e.correlation_id
      WHERE e.source_kind IN ({','.join(repr(k) for k in kinds)})
        AND e.occurred_at >= '{window.start}'::timestamptz - interval '{ir.LEAD_IN_HOURS} hours'
        AND e.occurred_at < '{window.end}' ORDER BY e.occurred_at, e.event_id""")
    return [ir.Row(kind=k, at=float(at), ref=ref, cid=cid or None, names=tuple(n for n in names.split(chr(31)) if n),
                   speaker=sp, source=src, person=person == "t", woke=woke == "t") for k, at, ref, cid, names, sp, src, person, woke in got]


def load_waits(read: Reader, window: Window) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    got = read(f"""SELECT {window.hours_in}, coalesce((e.payload_json->>'waited_ms')::float, 0), coalesce(e.payload_json->>'holder', ''),
      coalesce(d.workflow, '') FROM temporal_self_event e
      LEFT JOIN durable_run_workflow d ON e.payload_json->>'holder' = 'durable-runs:' || d.run_id
      WHERE e.source_kind = 'gpu_wait' AND e.occurred_at >= '{window.start}'::timestamptz - interval '{ir.LEAD_IN_HOURS} hours'
        AND e.occurred_at < '{window.end}'""")
    at = np.array([float(g[0]) for g in got])
    ms = np.array([float(g[1]) for g in got])
    placed = [wait_part(g[2], g[3]) for g in got]
    owner = np.array([p for p, _ in placed])
    inside = at >= 0
    unplaced = Counter(g[2].split(":", 1)[0] for g, (_, ok), i in zip(got, placed, inside) if i and not ok)
    return at, ms, owner, {
        "rows_by_part": {str(k): int(((owner == k) & inside).sum()) for k in sorted(set(owner))},
        "hours_waited_by_part": {str(k): round(float(ms[(owner == k) & inside].sum()) / 3.6e6, 1) for k in sorted(set(owner))},
        "holders_not_placed": dict(unplaced),
    }


def load_sittings(read: Reader, window: Window) -> tuple[np.ndarray, np.ndarray]:
    zero = f"'{window.start}'::timestamptz"
    got = read(f"""SELECT extract(epoch FROM started_at - {zero}) / 3600, extract(epoch FROM coalesce(ended_at, last_input_at) - {zero}) / 3600
      FROM retro_sitting WHERE started_at < '{window.end}' AND coalesce(ended_at, last_input_at) >= {zero}""")
    return np.array([float(a) for a, _ in got]), np.array([float(b) for _, b in got])


# Services whose outage would make silence say nothing, and whose silence that would be. Names as they sign their
# health messages. orion-dream writes dream_cycle and sends none, so its outages cannot be seen.
NEEDED = {"cortex-exec": "every part", "llm-gateway": "every part", "orion-gpu-pool": "every part", "orion-durable-runs": "every part",
          "sql-writer": "prime, inquiry", "hub": "inquiry", "orion-mind": "prime", "orion-thought": "imagining",
          "vision-window": "seeing", "vision-host": "seeing"}
NO_HEALTH_RECORD = {"orion-dream": "imagining"}


def missing_hours(read: Reader, window: Window) -> tuple[np.ndarray, dict]:
    """Hours to leave out: the record itself was not being written, or a service it needs was down.

    Down means no health message in a complete five-minute bucket. No job traffic is not down: an idle service has
    none, and leaving its hours out would throw away real quiet (found in review of PR #5804). The bus record names
    who sent each health message only from part-way through the window. Earlier hours cannot be checked, and are kept."""
    got = read(f"""SELECT floor({window.hours_in})::int, count(*) FROM temporal_self_event
      WHERE source_kind IN ('attention_row', 'prediction_surprise') AND {window.inside} GROUP BY 1""")
    down = np.ones(window.hours, dtype=bool)
    for h, _ in got:
        down[int(h)] = False
    no_record = int(down.sum())
    signed = read(f"""SELECT floor(extract(epoch FROM bucket_start - '{window.start}'::timestamptz) / 3600)::int, bucket_start::text,
        array_to_string(ARRAY(SELECT concat(p->>'organ', '=', p->>'count') FROM jsonb_array_elements(publishes) p WHERE p->>'channel' = 'orion:system:health'), ' ')
      FROM bus_traffic_rollup_5m WHERE bucket_start >= '{window.start}' AND bucket_start < '{window.end}'
        AND NOT partial AND jsonb_array_length(publishes) > 0""")
    hours_down = {s: set() for s in NEEDED}
    sent: dict[str, list[int]] = {s: [] for s in NEEDED}
    for h, _, names in signed:
        got_from = Counter()
        for organ, _, n in (x.rpartition("=") for x in names.split()):
            got_from[organ] += int(n)
        for s in NEEDED:
            sent[s].append(got_from[s])
            if not got_from[s]:
                hours_down[s].add(int(h))
    for hs in hours_down.values():
        down[list(hs)] = True
    buckets = Counter(int(h) for h, _, _ in signed)  # a five-minute bucket that is absent or partial says nothing
    checked = {h for h, n in buckets.items() if n == 12}
    if down.mean() > 0.25:
        raise CannotMeasure(f"{down.mean():.0%} of hours would be left out: the bus record is not usable here")
    return down, {
        "how": "an hour is missing when neither attention_row nor prediction_surprise wrote a row in it, or when a service the "
               "parts need sent no health message in a complete five-minute bucket of it (bus_traffic_rollup_5m)",
        "missing_hours": int(down.sum()), "hours_without_a_record": no_record,
        "hours_down_by_service": {s: len(hs) for s, hs in hours_down.items()},
        "hours_checked_for_health": len(checked), "hours_checked_in_part": len(buckets) - len(checked),
        "hours_that_cannot_be_checked": window.hours - len(buckets),
        # Several cortex-exec containers sign with one name, so one of them down shows only as fewer messages. Not a rule: read it.
        "fewest_health_messages_as_share_of_usual": {s: round(min(v) / max(float(np.median(v)), 1.0), 2) for s, v in sent.items() if v},
        "cannot_tell": "hours before the record named who sent each health message, any outage of orion-dream, one cortex-exec "
                       "container down while the others run, and a stop of under five minutes still read as silence. "
                       "equilibrium_service_transitions records each service going down, and Orion's login may not read it (issue #5627).",
    }


def to_grid(hourly: np.ndarray, grid: ir.Grid) -> np.ndarray:
    """A step is missing if any hour it touches is."""
    s = grid.starts
    return np.array([hourly[int(np.floor(a)):int(np.ceil(a + grid.hours))].any() for a in s])


def her_times(rows: list[ir.Row]) -> tuple[np.ndarray, np.ndarray]:
    """Juniper's own turns, and moments a person was recorded in the house. Never outreach, never a guest."""
    turns = np.array([r.at for r in rows if r.kind == "chat_turn" and r.speaker == "juniper"])
    seen = np.array([r.at for r in rows if r.kind in ir.PRESENCE_KINDS or (r.kind == "vision_percept" and r.person)])
    return turns, seen


def causes_on(grid: ir.Grid, turns, seen, waits, ms, owner, names, sittings=None) -> ir.Causes:
    others = ~np.isin(owner, names)
    return ir.Causes(
        juniper=ir.juniper_causes(turns, seen, grid), queue_others=ir.queue_causes(waits[others], ms[others], grid),
        queue_all=ir.queue_causes(waits, ms, grid), slow=ir.slow_causes(grid), sitting=ir.sitting_causes(*sittings, grid) if sittings else None,
    )


def reach_table(read: Reader, window: Window) -> dict:
    """How far each left-out kind reaches: rows, and rows whose correlation_id is also on a part's row or a chat turn."""
    known = [k for ks in ir.PARTS.values() for k in ks] + ["chat_turn"]
    got = read(f"""WITH ids AS (SELECT DISTINCT correlation_id FROM temporal_self_event WHERE {window.inside}
        AND correlation_id IS NOT NULL AND source_kind IN ({','.join(repr(k) for k in known)}))
      SELECT e.source_kind, count(*), count(i.correlation_id), count(DISTINCT i.correlation_id) FROM temporal_self_event e
      LEFT JOIN ids i ON i.correlation_id = e.correlation_id
      WHERE {window.inside} AND e.source_kind NOT IN ({','.join(repr(k) for k in known)}) GROUP BY 1 ORDER BY 2 DESC""")
    return {k: {"rows": int(n), "same_id_rows": int(s), "same_id_distinct": int(d)} for k, n, s, d in got}


def make_world(grid: ir.Grid, mine, names, checks: Mapping[str, ir.PartCheck], causes: ir.Causes, turns, waits, ms, owner) -> ic.World:
    """What the simulated controls are built from: each part's own shape, and the real shared causes."""
    counts = ir.count_rows(mine, names, grid)
    return ic.World(
        names=names, grid=grid, models=tuple(ic.fit_part(counts[:, i], grid.per_day) for i in range(len(names))),
        causes=causes, turns=turns, waits=waits, waited_ms=ms, wait_owner=owner,
        can_fall_silent=tuple(checks[n].longest_silence_h >= 1 for n in names),
    )


_WORLD: ic.World | None = None


def _start(world: ic.World, nice: int) -> None:
    global _WORLD
    if nice:
        os.nice(nice)
    _WORLD = world


def _job(job):
    return ic.one_run(_WORLD, *job)


def pool_runner(world: ic.World, workers: int, nice: int = 0):
    def run(jobs):
        with ProcessPoolExecutor(workers, initializer=_start, initargs=(world, nice)) as ex:
            return list(ex.map(_job, jobs, chunksize=8))
    return run
