"""Is what is left an independent prediction error? The grading record of one look (issue #5157, task C4). Pure: the rows and the
acts are handed in. Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("The grading record").

Only a particular decision is a separate cause (``reads.ACTS_SQL``): Orion's habits are in the 28 days the forecast learned. Such
an act counts when a stored path ties it to what was graded:

* Counted rows: a row names the act, or the run it started; or the act regulated this organ.
* A silence, which has no rows: the act's stored target is this organ, or runs it starts have written this kind of row.

"Checked, and no path" is not a cause. "Could not be traced" is unknown. ``parent_act_id`` is never read: it is almost always empty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

LOOK_BACK = timedelta(hours=6)    # until a kind of act has CASES measured cases
CASES = 20
ACTS_BACK = timedelta(days=14)    # no look-back reaches further: acts are read from here
MAX_ACTS = 20                     # ids kept per list; the counts say how many there were
WRITER_OF_OTHERS = "orion-sql-writer"
# What an act's object says it aimed at, as the act family that does that work. Anything else aims at its own actor's organ.
AIMS = {"curiosity_focus": "durable.curiosity_investigate", "intention": "durable.intention"}
OWN = ("scout_look", "exploration_finding")


def find_root(*needs: str) -> Path:
    """The directory that holds these files: the repo, or /app in the container."""
    for d in Path(__file__).resolve().parents:
        if all((d / n).exists() for n in needs):
            return d
    raise FileNotFoundError(f"no directory above {__file__} holds {needs}")


class Provenance:
    """Which organ a kind or an act family belongs to, and who writes and publishes a source table. From the repo's registries."""

    def __init__(self, root: Optional[Path] = None):
        files = ("config/integration/organs.yaml", "config/integration/postgres_table_writers.yaml",
                 "config/prediction/scout_sources.yaml", "orion/bus/channels.yaml")
        root = root or find_root(*files)
        organs, writers, sources, channels = (yaml.safe_load((root / f).read_text()) for f in files)
        self.by_kind = {k: o for o, e in organs["organs"].items() for k in e.get("temporal_sources") or ()}
        self.by_family = {f: o for o, e in organs["organs"].items() for f in e.get("families") or ()}
        self.writers = {t["name"].removeprefix("public."): s for s, e in writers["services"].items() for t in e.get("tables") or ()}
        self.writers |= sources["written_by"]
        self.retired = frozenset(sources["retired"])
        producers = {c["name"]: c.get("producer_services") or [] for c in channels["channels"]}
        self.publishers = {t: sorted({p for c in cs for p in producers.get(c, ())}) for t, cs in sources["channels"].items()}

    def source(self, table: str) -> dict[str, Any]:
        writer = self.writers.get(table)
        return {"source_table": table, "writer": writer,
                "published_by": self.publishers.get(table) if writer == WRITER_OF_OTHERS else None}

    def aim(self, act: Mapping[str, Any]) -> Optional[str]:
        """The organ an act aimed at, or None when its target cannot be read."""
        prefix, _, rest = (act["object_ref"] or "").partition(":")
        return self.by_family.get(rest if prefix == "physiology_family" else AIMS.get(prefix, act["actor"]))


def act_kind(act: Mapping[str, Any]) -> str:
    return f"{act['actor']}:{act['verb']}:{(act['object_ref'] or '').partition(':')[0]}"


def run_of(act: Mapping[str, Any]) -> Optional[str]:
    """The run an act started: a question's is stored on its focus row, something Prime took on runs as intention-<concern id>."""
    prefix, _, rest = (act["object_ref"] or "").partition(":")
    return f"intention-{rest}" if prefix == "intention" else act["offered_run_id"]


def names(row: Mapping[str, Any]) -> set[str]:
    """Everything a row names, with and without a "kind:" in front."""
    refs = {r for r in (row["source_ref"], row["correlation_id"], row["act_id"], row["run_id"], *(row["related_refs"] or ())) if r}
    return refs | {r.partition(":")[2] for r in refs if ":" in r}


@dataclass(frozen=True)
class ActHabits:
    """Measured from the stored rows once a day. ``look_back``: how long after such an act closed 95% of the rows naming it had
    arrived, only for a kind of act with 20 cases. ``writes``: the kinds of row that named one. ``named_kinds``: see reads.py."""

    look_back: Mapping[str, timedelta] = field(default_factory=dict)
    writes: Mapping[str, frozenset[str]] = field(default_factory=dict)
    named_kinds: frozenset[str] = frozenset()

    def back(self, act: Mapping[str, Any]) -> timedelta:
        return self.look_back.get(act_kind(act), LOOK_BACK)


def habits(acts: Iterable[Mapping[str, Any]], rows: Iterable[Mapping[str, Any]], named_kinds: Iterable[str]) -> ActHabits:
    by_name: dict[str, Mapping[str, Any]] = {}
    for a in acts:
        if a["closed_at"] is not None:
            by_name |= {n: a for n in (a["id"], run_of(a)) if n}
    delays: dict[str, list[float]] = {}
    cases: dict[str, set[str]] = {}
    writes: dict[str, set[str]] = {}
    for r in rows:
        for act in {a["id"]: a for n in names(r) if (a := by_name.get(n))}.values():
            kind = act_kind(act)
            delays.setdefault(kind, []).append(max(0.0, (r["ingested_at"] - act["closed_at"]).total_seconds()))
            cases.setdefault(kind, set()).add(act["id"])
            writes.setdefault(kind, set()).add(r["source_kind"])
    back = {k: min(ACTS_BACK, timedelta(seconds=sorted(d)[math.ceil(0.95 * len(d)) - 1]))
            for k, d in delays.items() if len(cases[k]) >= CASES}
    return ActHabits(back, {k: frozenset(v) for k, v in writes.items()}, frozenset(named_kinds))


def _path_to_rows(act: Mapping[str, Any], rows: list[Mapping[str, Any]], organ: Optional[str], who: Provenance
                  ) -> tuple[Optional[bool], str]:
    run = run_of(act)
    wanted = {n for n in (act["id"], run) if n}
    for r in rows:
        if hit := wanted & names(r):
            return True, f"temporal_self_event:{r['event_id']} names {sorted(hit)[0]}"
    if act["verb"] == "regulate":
        aim = who.aim(act)
        return (None, "its target cannot be read") if aim is None else (aim == organ, f"it regulated {aim}")
    if act["verb"] == "ask" and not run:
        return (False, "no run took it") if act["focus_found"] else (None, "its question has no stored row")
    aimed = organ is not None and who.aim(act) == organ          # a look Orion chose starts no run, and still works on its organ
    if (run or aimed) and not all(r["names_work"] for r in rows):
        return None, f"it {f'started {run}' if run else f'aimed at {organ}'}, and these rows do not name the work behind them"
    return False, "no counted row names it"


def _path_to_silence(act: Mapping[str, Any], kind: str, organ: Optional[str], who: Provenance, seen: ActHabits
                     ) -> tuple[Optional[bool], str]:
    aim, run = who.aim(act), run_of(act)
    if aim is None or organ is None:
        return None, "its target cannot be read"
    if aim == organ:
        return True, f"it aimed at {organ}"
    if kind in seen.writes.get(act_kind(act), ()):
        return True, f"runs it starts have written {kind}"
    if run and kind not in seen.named_kinds:
        return None, f"it started {run}, and {kind} rows do not name the work behind them"
    return False, "it aimed elsewhere"


def grading_record(*, kind: str, source_table: str, rows: list[Mapping[str, Any]], test: str, forecast: Mapping[str, Any],
                   start: datetime, end: datetime, acts: Iterable[Mapping[str, Any]], seen: ActHabits, who: Provenance,
                   expected: Mapping[str, float]) -> tuple[dict[str, Any], Optional[bool]]:
    """The five answers, and ``independent``: True, False, or None for unknown. ``start`` to ``end`` is what was graded: the window
    for a count, from the last row to the read for a silence. ``expected``: act id -> rows the forecast already held for it."""
    tables: dict[str, list[Mapping[str, Any]]] = {} if rows else {source_table: []}
    for r in rows:
        tables.setdefault(r["source_table"] or "", []).append(r)
    inputs = [{"source_kind": kind, **who.source(t), "rows": len(rs),
               "from_sentinel": sum(r["source_kind"] in OWN or any(n.partition(":")[0] in OWN for n in names(r)) for r in rs)}
              for t, rs in tables.items()]
    organ = who.by_kind.get(kind)
    causes, unknown, checked = [], [], 0
    for act in acts:
        closed = act["closed_at"] or end
        if act["opened_at"] > end or closed < start - seen.back(act):
            continue
        checked += 1
        hit, path = (_path_to_silence(act, kind, organ, who, seen) if test == "silence"
                     else _path_to_rows(act, rows, organ, who))
        if hit is False:
            continue
        (causes if hit else unknown).append(
            {"id": act["id"], "actor": act["actor"], "verb": act["verb"], "object_ref": act["object_ref"], "run": run_of(act),
             "opened_at": act["opened_at"].isoformat(), "closed_at": act["closed_at"].isoformat() if act["closed_at"] else None,
             "path": path, "expected_effect": expected.get(act["id"], "none")})
    unforeseen = [a for a in causes if a["expected_effect"] == "none"]
    untraced = [i for i in inputs if not i["writer"] or (i["writer"] == WRITER_OF_OTHERS and not i["published_by"])]
    if any(i["from_sentinel"] for i in inputs):
        independent, why = False, "an input came from a sentinel or its own finding"
    elif unforeseen:
        independent, why = False, f"{len(unforeseen)} acts could have moved it, with no expected effect in the forecast"
    elif unknown:
        independent, why = None, f"{len(unknown)} acts could not be traced: {unknown[0]['path']}"
    elif untraced:
        independent, why = None, f"nothing on record says who writes {untraced[0]['source_table'] or 'these rows'}"
    else:
        independent, why = True, f"{checked} particular acts checked, none of them an unforeseen cause"
    return {"forecast": dict(forecast), "graded": {"test": test, "from": start.isoformat(), "to": end.isoformat()},
            "inputs": inputs, "acts": causes[:MAX_ACTS], "untraced_acts": unknown[:MAX_ACTS],
            "acts_checked": checked, "acts_found": len(causes), "acts_untraced": len(unknown), "reason": why}, independent


__all__ = ["ACTS_BACK", "ActHabits", "Provenance", "act_kind", "find_root", "grading_record", "habits", "names", "run_of"]
