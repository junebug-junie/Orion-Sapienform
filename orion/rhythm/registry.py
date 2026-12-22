"""Load ``config/rhythm/clocks.yaml`` and check each clock's organ against ``organs.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import yaml

from orion.schemas.temporal_self import TemporalSourceKind

_KINDS = set(get_args(TemporalSourceKind))


@dataclass(frozen=True)
class MeasureSource:
    table: str
    time_column: str
    tick_key: str | None = None
    filter_sql: str | None = None
    temporal_source_kind: str | None = None


@dataclass(frozen=True)
class ClockEntry:
    id: str
    organ: str
    band: int
    configured_sec: float | None
    configured_from: str
    source: MeasureSource
    notes: str = ""


@dataclass(frozen=True)
class ClockRegistry:
    clocks: dict[str, ClockEntry]
    exemptions: dict[str, str]


def load_clock_registry(root: Path | None = None) -> ClockRegistry:
    """The clock registry from disk. Raises if an organ, band, or source kind is unknown."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "config/rhythm/clocks.yaml").read_text(encoding="utf-8")) or {}
    organs_raw = yaml.safe_load(
        (root / "config/integration/organs.yaml").read_text(encoding="utf-8")
    ) or {}
    known_organs = set((organs_raw.get("organs") or {}))
    if not known_organs:
        raise ValueError("organs.yaml: top-level 'organs' map is missing or empty")

    clocks_raw = raw.get("clocks")
    if not isinstance(clocks_raw, dict) or not clocks_raw:
        raise ValueError("clocks.yaml: top-level 'clocks' map is missing or empty")

    clocks: dict[str, ClockEntry] = {}
    for clock_id, body in clocks_raw.items():
        clocks[clock_id] = _clock(str(clock_id), body, known_organs)

    exemptions = _exemptions(raw.get("exemptions") or {})
    configured = {c.configured_from for c in clocks.values()}
    overlap = sorted(set(exemptions) & configured)
    if overlap:
        raise ValueError(f"clocks.yaml: exemption also used as configured_from: {overlap[0]}")
    return ClockRegistry(clocks=clocks, exemptions=exemptions)


def _clock(clock_id: str, body: Any, known_organs: set[str]) -> ClockEntry:
    if not isinstance(body, dict):
        raise ValueError(f"clocks.yaml: {clock_id} must be a map")
    service, dot, loop = clock_id.partition(".")
    if not service or not dot or not loop or "." in loop:
        raise ValueError(f"clocks.yaml: {clock_id} is not <service>.<loop>")
    organ = body.get("organ")
    if organ not in known_organs:
        raise ValueError(f"clocks.yaml: {clock_id} organ {organ!r} is not in organs.yaml")
    band = body.get("band")
    if type(band) is not int or not 0 <= band <= 5:
        raise ValueError(f"clocks.yaml: {clock_id} band must be an integer 0..5")
    configured_from = body.get("configured_from")
    if not isinstance(configured_from, str) or not configured_from.strip():
        raise ValueError(f"clocks.yaml: {clock_id} configured_from is empty")
    configured_sec = body.get("configured_sec")
    if configured_sec is not None:
        if isinstance(configured_sec, bool) or not isinstance(configured_sec, (int, float)):
            raise ValueError(f"clocks.yaml: {clock_id} configured_sec must be a number or null")
        configured_sec = float(configured_sec)
    notes = body.get("notes") or ""
    if not isinstance(notes, str):
        raise ValueError(f"clocks.yaml: {clock_id} notes must be a string")
    source = _source(clock_id, body.get("source"))
    if source.table == "UNVERIFIED" or source.time_column == "UNVERIFIED":
        if "UNVERIFIED" not in notes:
            raise ValueError(f"clocks.yaml: {clock_id} UNVERIFIED source must say so in notes")
    stated_id = body.get("id")
    if stated_id is not None and stated_id != clock_id:
        raise ValueError(f"clocks.yaml: {clock_id} id field is {stated_id!r}")
    return ClockEntry(
        id=clock_id,
        organ=str(organ),
        band=band,
        configured_sec=configured_sec,
        configured_from=configured_from,
        source=source,
        notes=notes,
    )


def _source(clock_id: str, body: Any) -> MeasureSource:
    if not isinstance(body, dict):
        raise ValueError(f"clocks.yaml: {clock_id} source must be a map")
    table = body.get("table")
    time_column = body.get("time_column")
    if not isinstance(table, str) or not table.strip():
        raise ValueError(f"clocks.yaml: {clock_id} source.table is empty")
    if not isinstance(time_column, str) or not time_column.strip():
        raise ValueError(f"clocks.yaml: {clock_id} source.time_column is empty")
    kind = body.get("temporal_source_kind")
    if kind is not None and kind not in _KINDS:
        raise ValueError(f"clocks.yaml: {clock_id} temporal_source_kind {kind!r} is unknown")
    if table == "temporal_self_event" and kind is None:
        raise ValueError(f"clocks.yaml: {clock_id} temporal_self_event source needs a kind")
    tick_key = body.get("tick_key")
    filter_sql = body.get("filter_sql")
    if tick_key is not None and not isinstance(tick_key, str):
        raise ValueError(f"clocks.yaml: {clock_id} tick_key must be a string or null")
    if table == "temporal_self_event":
        # One correlation_id (or source_ref) is one tick even when it is stamped
        # more than once (#4501). A missing key inflates the tick count.
        if tick_key not in {"correlation_id", "source_ref"}:
            raise ValueError(
                f"clocks.yaml: {clock_id} temporal_self_event tick_key must be "
                "correlation_id or source_ref"
            )
    if filter_sql is not None and not isinstance(filter_sql, str):
        raise ValueError(f"clocks.yaml: {clock_id} filter_sql must be a string or null")
    return MeasureSource(
        table=table,
        time_column=time_column,
        tick_key=tick_key,
        filter_sql=filter_sql,
        temporal_source_kind=kind,
    )


def _exemptions(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("clocks.yaml: exemptions must be a map")
    out: dict[str, str] = {}
    for key, reason in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("clocks.yaml: exemption key is empty")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"clocks.yaml: exemption {key} needs a reason")
        out[key] = reason
    return out
