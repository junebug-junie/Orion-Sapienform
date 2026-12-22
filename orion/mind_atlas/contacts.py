"""Contacts: one rail-specific touch between two things in a time bucket.

Work is never summed across lenses. Tokens, GPU seconds, and message counts
stay in their own fields.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from orion.mind_atlas.normalize import is_door, normalize_node
from orion.schemas.temporal_self import reader_key_organ

GRAIN_SECONDS = {"5m": 300, "1h": 3600, "6h": 21600, "1d": 86400}

# Rails that leave no stored row. Drawn dark. Never filled by a guess.
DARK_RAILS = (
    {"rail": "embeddings_chroma", "producer": "vector-host", "note": "no row"},
    {"rail": "health_probes", "producer": "health checks", "note": "no row"},
    {"rail": "cortex_exec_http_adapters", "producer": "orion-cortex-exec", "note": "no row"},
    {"rail": "durable_status_poll", "producer": "durable-runs callers", "note": "no row"},
    {"rail": "notify_table_reads", "producer": "notify readers", "note": "no row"},
    {"rail": "langgraph_checkpoints", "producer": "durable-runs", "note": "no time and no writer"},
    {"rail": "direct_table_reads", "producer": "the reading service", "note": "the read is not stored"},
    {"rail": "redis_streams_except_gpu", "producer": "stream writers", "note": "no row"},
)


@dataclass(frozen=True)
class Contact:
    bucket_start: datetime
    grain: str
    rail: str
    src_kind: str
    src: str
    dst_kind: str
    dst: str
    count: int
    work_tokens: float
    work_gpu_sec: float
    latency_mean_sec: float | None


@dataclass(frozen=True)
class CallMass:
    """Token accounting for one window.

    Door tokens and service tokens are one cut. They do not overlap. A blank
    holder is neither. The two unattributed shares are a second cut: work that
    never became a node.
    """

    tokens: float = 0.0
    http_door_tokens: float = 0.0
    service_tokens: float = 0.0
    no_correlation_tokens: float = 0.0
    unmatched_tokens: float = 0.0
    calls: int = 0

    @property
    def no_correlation_share(self) -> float:
        return self.no_correlation_tokens / self.tokens if self.tokens else 0.0

    @property
    def unmatched_share(self) -> float:
        return self.unmatched_tokens / self.tokens if self.tokens else 0.0

    @property
    def unattributed_share(self) -> float:
        return self.no_correlation_share + self.unmatched_share


def floor_time(ts: datetime, grain: str) -> datetime:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    sec = GRAIN_SECONDS[grain]
    epoch = int(ts.timestamp())
    return datetime.fromtimestamp(epoch - (epoch % sec), tz=timezone.utc)


def _as_time(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        ts = value
    else:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def contacts_from_rollups(rows: list[dict], *, grain: str = "5m") -> tuple[list[Contact], int]:
    """Hops and publishes. Partial buckets are skipped. Returns contacts and how many were skipped.

    A door is not a node, so a hop that touches one is dropped. `orion-hub` and `hub` add.
    """
    out: list[Contact] = []
    skipped = 0
    for row in rows:
        if row.get("partial"):
            skipped += 1
            continue
        start = floor_time(_as_time(row["bucket_start"]), grain)
        for hop in row.get("hops") or []:
            src = normalize_node(hop.get("from_organ"))
            dst = normalize_node(hop.get("to_organ"))
            if not src or not dst or src == dst or is_door(src) or is_door(dst):
                continue
            count = int(hop.get("count") or 0)
            if count < 1:
                continue
            out.append(
                Contact(
                    start, grain, "bus_hop", "organ", src, "organ", dst, count, 0.0, 0.0,
                    float(hop.get("latency_mean_sec") or 0.0),
                )
            )
        for pub in row.get("publishes") or []:
            src = normalize_node(pub.get("organ"))
            dst = (pub.get("channel") or "").strip()
            if not src or not dst or is_door(src):
                continue
            count = int(pub.get("count") or 0)
            if count < 1:
                continue
            out.append(Contact(start, grain, "bus_publish", "organ", src, "channel", dst, count, 0.0, 0.0, None))
    return _merge(out), skipped


def attribute_holder(
    holder: str | None,
    correlation_id: str | None,
    first_publishers: dict[str, tuple[str, str]],
) -> tuple[str, str, str | None]:
    """Return (src_kind, src, channel).

    A real service name is kept. A door is replaced by the first organ that
    published on that correlation id. No id, or an id with no publisher, is
    unattributed and is not a node.
    """
    if holder and not is_door(holder):
        return "organ", normalize_node(holder), None
    cid = (correlation_id or "").strip()
    if not cid:
        return "unattributed", "no_correlation", None
    found = first_publishers.get(cid)
    if not found:
        return "unattributed", "unmatched", None
    organ, channel = found
    organ = normalize_node(organ)
    if not organ or is_door(organ):
        return "unattributed", "unmatched", None
    return "organ", organ, channel or None


def call_tokens(row: dict) -> float:
    return float(row.get("prompt_tokens") or 0) + float(row.get("completion_tokens") or 0)


def contacts_from_calls(
    rows: list[dict],
    first_publishers: dict[str, tuple[str, str]],
    *,
    grain: str = "5m",
) -> tuple[list[Contact], CallMass, dict[str, dict[str, float]]]:
    """Attributed calls become organ -> model contacts. Unattributed tokens stay in CallMass only.

    `channel_tokens` maps organ -> channel -> tokens, for concept names. It is
    not a second edge, so the tokens are not counted twice.
    """
    contacts: list[Contact] = []
    mass = CallMass()
    channel_tokens: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        tokens = call_tokens(row)
        holder = row.get("holder")
        kind, src, channel = attribute_holder(holder, row.get("correlation_id"), first_publishers)
        door = is_door(holder)
        named_service = bool(holder) and not door
        mass = CallMass(
            tokens=mass.tokens + tokens,
            http_door_tokens=mass.http_door_tokens + (tokens if door else 0.0),
            service_tokens=mass.service_tokens + (tokens if named_service else 0.0),
            no_correlation_tokens=mass.no_correlation_tokens + (tokens if src == "no_correlation" else 0.0),
            unmatched_tokens=mass.unmatched_tokens + (tokens if src == "unmatched" else 0.0),
            calls=mass.calls + 1,
        )
        if kind != "organ":
            continue
        model = (row.get("model") or "").strip() or "unknown-model"
        start = floor_time(_as_time(row["recorded_at"]), grain)
        latency = _duration_sec(row.get("duration_ms"))
        contacts.append(Contact(start, grain, "model_call", "organ", src, "model", model, 1, tokens, 0.0, latency))
        if channel:
            channel_tokens[src][channel] += tokens
    plain = {organ: dict(channels) for organ, channels in channel_tokens.items()}
    return _merge(contacts), mass, plain


def contacts_from_gpu(rows: list[dict], *, grain: str = "5m") -> list[Contact]:
    """Released holds only. Seconds are held_ms / 1000. The lane is the pool role."""
    out: list[Contact] = []
    for row in rows:
        if (row.get("event") or "") != "released":
            continue
        holder = normalize_node(row.get("holder"))
        if not holder or is_door(holder):
            continue
        held = float(row.get("held_ms") or 0.0) / 1000.0
        if held < 0:
            continue
        lane = (row.get("role") or row.get("work_class") or "").strip() or "unspecified"
        start = floor_time(_as_time(row["generated_at"]), grain)
        out.append(Contact(start, grain, "gpu_hold", "organ", holder, "lane", lane, 1, 0.0, held, None))
    return _merge(out)


def contacts_from_shown(rows: list[dict], *, grain: str = "5m") -> list[Contact]:
    out: list[Contact] = []
    for row in rows:
        organ = normalize_node(reader_key_organ(str(row.get("reader_organ") or "")))
        if not organ:
            continue
        start = floor_time(_as_time(row["shown_at"]), grain)
        out.append(Contact(start, grain, "now_read", "organ", organ, "experience", "temporal-self", 1, 0.0, 0.0, None))
    return _merge(out)


def contacts_from_cites(rows: list[dict], *, grain: str = "5m") -> tuple[list[Contact], list[float]]:
    """Cite target is the experience kind. Age is capped at 30 days and also returned for the measure."""
    cap = 30 * 24 * 3600
    out: list[Contact] = []
    ages: list[float] = []
    for row in rows:
        organ = normalize_node(row.get("citing_organ"))
        if not organ:
            continue
        kind = (row.get("source_kind") or "").strip() or "unknown-kind"
        age = _cite_age_sec(row.get("cited_at"), row.get("occurred_at"))
        if age is not None:
            age = min(age, float(cap))
            ages.append(age)
        start = floor_time(_as_time(row["cited_at"]), grain)
        out.append(Contact(start, grain, "cite", "organ", organ, "experience_kind", kind, 1, 0.0, 0.0, age))
    return _merge(out), ages


def contacts_from_notify(rows: list[dict], *, grain: str = "5m") -> list[Contact]:
    out: list[Contact] = []
    for row in rows:
        src = normalize_node(row.get("source_service"))
        if not src:
            continue
        start = floor_time(_as_time(row["created_at"]), grain)
        out.append(Contact(start, grain, "notify", "service", src, "service", "notify", 1, 0.0, 0.0, None))
    return _merge(out)


def contacts_from_mind_runs(rows: list[dict], *, grain: str = "5m") -> list[Contact]:
    out: list[Contact] = []
    for row in rows:
        start = floor_time(_as_time(row["created_at_utc"]), grain)
        out.append(Contact(start, grain, "mind_run", "organ", "cortex-orch", "organ", "mind", 1, 0.0, 0.0, None))
    return _merge(out)


def contacts_from_durable(rows: list[dict], *, grain: str = "5m") -> list[Contact]:
    """One contact per workflow. Count is distinct runs, not node transitions."""
    grouped: dict[tuple[datetime, str], set[str]] = defaultdict(set)
    for row in rows:
        workflow = (row.get("workflow") or "").strip() or "unknown-workflow"
        run_id = (row.get("run_id") or "").strip()
        if not run_id:
            continue
        start = floor_time(_as_time(row["generated_at"]), grain)
        grouped[(start, workflow)].add(run_id)
    out = [
        Contact(start, grain, "durable_run", "workflow", workflow, "service", "durable-runs", len(runs), 0.0, 0.0, None)
        for (start, workflow), runs in grouped.items()
    ]
    return _merge(out)


def sum_contacts(contacts: list[Contact], *, grain: str, window_start: datetime) -> list[Contact]:
    """Add 5-minute contacts into one bucket at a coarser grain. Latency is the count-weighted mean."""
    window_start = floor_time(window_start, grain)
    moved = [
        Contact(
            window_start, grain, c.rail, c.src_kind, c.src, c.dst_kind, c.dst,
            c.count, c.work_tokens, c.work_gpu_sec, c.latency_mean_sec,
        )
        for c in contacts
    ]
    return _merge(moved)


def _duration_sec(duration_ms) -> float | None:
    if duration_ms is None:
        return None
    try:
        seconds = float(duration_ms) / 1000.0
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    return seconds


def _cite_age_sec(cited_at, occurred_at) -> float | None:
    if cited_at is None or occurred_at is None:
        return None
    try:
        delta = (_as_time(cited_at) - _as_time(occurred_at)).total_seconds()
    except (TypeError, ValueError):
        return None
    if delta < 0:
        return None
    return float(delta)


def _merge(contacts: list[Contact]) -> list[Contact]:
    bucket: dict[tuple, list] = {}
    for c in contacts:
        key = (c.bucket_start, c.grain, c.rail, c.src_kind, c.src, c.dst_kind, c.dst)
        slot = bucket.get(key)
        if slot is None:
            bucket[key] = [c.count, c.work_tokens, c.work_gpu_sec, c.latency_mean_sec, c.count if c.latency_mean_sec is not None else 0]
            continue
        slot[0] += c.count
        slot[1] += c.work_tokens
        slot[2] += c.work_gpu_sec
        if c.latency_mean_sec is not None:
            prev_n = slot[4]
            new_n = prev_n + c.count
            prev = slot[3] if slot[3] is not None else 0.0
            slot[3] = (prev * prev_n + c.latency_mean_sec * c.count) / new_n if new_n else None
            slot[4] = new_n
    out: list[Contact] = []
    for key, slot in bucket.items():
        start, grain, rail, src_kind, src, dst_kind, dst = key
        out.append(Contact(start, grain, rail, src_kind, src, dst_kind, dst, int(slot[0]), float(slot[1]), float(slot[2]), slot[3]))
    out.sort(key=lambda c: (c.bucket_start, c.rail, c.src, c.dst))
    return out
