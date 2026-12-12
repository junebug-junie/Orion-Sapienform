"""Replay the stored rollup into the formation report.

The report is the gate before the picture is drawn. A class of concept change
counts only when it beats the noise floor from the even and odd halves of the
same windows. The default grain for that decision is 6 h.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from orion.mind_atlas.concepts import class_counts, graph_from_contacts, match_family, parts_from_graph
from orion.mind_atlas.contacts import GRAIN_SECONDS, Contact, contacts_from_calls, floor_time
from orion.mind_atlas.enrich import first_publishers
from orion.mind_atlas.normalize import is_door, normalize_node
from orion.mind_atlas.measures import edge_set, link_turnover, summarize_series

GRAINS = ("1h", "6h", "1d")
DECISION_GRAIN = "6h"
VARIANTS = ("hops", "hops_plus_scaled_publishes", "hops_plus_raw_publishes")


def replay_rollups(rows: list[dict]) -> dict:
    """`rows` are 5-minute rollup dicts: bucket_start, hops, publishes, partial.

    Partial buckets are skipped. They are an undercount, not a quiet mind.
    A window that lost one is not paired with the windows beside it.
    """
    ordered = sorted(rows, key=lambda row: _time(row["bucket_start"]))
    skipped = sum(1 for row in ordered if row.get("partial"))
    grains = {}
    formation = False
    for grain in GRAINS:
        grains[grain] = _grain_report(ordered, grain)
        if grain == DECISION_GRAIN and grains[grain]["formation_above_noise"]:
            formation = True
    return {
        "skipped_partial_buckets": skipped,
        "rollup_buckets": len(ordered) - skipped,
        "decision_grain": DECISION_GRAIN,
        "formation_above_noise": formation,
        "grains": grains,
        "notes": [
            "Contact Q rest is Q < 0.05 (near a random graph, which means no regions).",
            "Link turnover at 0 means the links froze. It is not a calm reading.",
            "A pinned or flat series is marked drop. Patch 3 leaves a dropped measure off the picture.",
            "The family tree is kept for the picture only when formation_above_noise is true at 6 h.",
        ],
    }


def _grain_report(rows: list[dict], grain: str) -> dict:
    grouped: dict[datetime, list[dict]] = defaultdict(list)
    partial_keys: set[datetime] = set()
    for row in rows:
        key = floor_time(_time(row["bucket_start"]), grain)
        if row.get("partial"):
            partial_keys.add(key)
            continue
        grouped[key].append(row)
    keys = sorted(set(grouped) | partial_keys)
    variants = {name: _variant(keys, grouped, partial_keys, name, grain) for name in VARIANTS}
    above = any(
        variants[name]["split_merge"]["above"] or variants[name]["born_died"]["above"]
        for name in VARIANTS
    )
    return {"windows": len(grouped), "variants": variants, "formation_above_noise": above}


def _variant(keys: list[datetime], grouped: dict, partial_keys: set, name: str, grain: str) -> dict:
    events: Counter = Counter()
    noise: Counter = Counter()
    qs: list[float] = []
    turnovers: list[float] = []
    prev_parts = None
    prev_edges: set | None = None
    prev_key: datetime | None = None
    noise_pairs = 0
    grain_sec = GRAIN_SECONDS[grain]
    for key in keys:
        if key in partial_keys:
            prev_parts = None
            prev_edges = None
            prev_key = key
            continue
        buckets = grouped[key]
        adj = _variant_graph(buckets, name)
        parts, q = parts_from_graph(adj)
        gap = prev_key is not None and (key - prev_key).total_seconds() > grain_sec
        if prev_parts is not None and not gap:
            family = match_family(prev_parts, parts, grain="x", window_start_iso="t")
            events.update(family.events)
            current_edges = _edges(adj)
            turned = link_turnover(prev_edges or set(), current_edges)
            if turned is not None:
                turnovers.append(turned)
        if q is not None:
            qs.append(q)
        prev_parts = _as_previous(parts)
        prev_edges = _edges(adj)
        prev_key = key
        half = _half_noise(buckets, name)
        if half is not None:
            noise.update(half)
            noise_pairs += 1
    between = class_counts(events)
    floor = class_counts(noise)
    same = _same_size(keys, grouped, partial_keys, name, grain_sec)
    return {
        "events": {k: int(events.get(k, 0)) for k in ("born", "died", "split", "merged", "grew", "shrank", "continued")},
        "noise_events": {k: int(noise.get(k, 0)) for k in ("born", "died", "split", "merged")},
        "noise_pairs": noise_pairs,
        "split_merge": _beat(between["split_merge"], floor["split_merge"]),
        "born_died": _beat(between["born_died"], floor["born_died"]),
        "same_size": same,
        "contact_q": summarize_series(qs, at_rest=lambda v: v < 0.05),
        "link_turnover": summarize_series(turnovers, at_rest=lambda v: 0.05 <= v <= 0.5),
    }


def _beat(between: int, floor: int) -> dict:
    return {"between": between, "floor": floor, "above": between > floor}


def _same_size(keys: list[datetime], grouped: dict, partial_keys: set, name: str, grain_sec: int) -> dict:
    """Events between two half-size graphs that sit on either side of a real window boundary.

    The noise floor compares the even and odd halves of one window. This compares
    the odd half of one window with the even half of the next, so both sides are
    the same size as the floor. It does not replace the floor.
    """
    events: Counter = Counter()
    pairs = 0
    prev_key: datetime | None = None
    prev_buckets: list[dict] | None = None
    for key in keys:
        buckets = None if key in partial_keys else grouped.get(key)
        gap = prev_key is not None and (key - prev_key).total_seconds() > grain_sec
        if prev_buckets is not None and buckets is not None and not gap:
            left = _half_parts(prev_buckets, name, odd=True)
            right = _half_parts(buckets, name, odd=False)
            if left is not None and right is not None:
                family = match_family(_as_previous(left), right, grain="x", window_start_iso="s")
                events.update(family.events)
                pairs += 1
        prev_key = key
        prev_buckets = buckets
    counts = class_counts(events)
    return {"pairs": pairs, "split_merge": counts["split_merge"], "born_died": counts["born_died"]}


def _half_parts(buckets: list[dict], name: str, *, odd: bool):
    chosen = [row for i, row in enumerate(buckets) if (i % 2 == 1) == odd]
    if not chosen:
        return None
    parts, _ = parts_from_graph(_variant_graph(chosen, name))
    if not parts:
        return None
    return parts


def _half_noise(buckets: list[dict], name: str) -> Counter | None:
    even = [row for i, row in enumerate(buckets) if i % 2 == 0]
    odd = [row for i, row in enumerate(buckets) if i % 2 == 1]
    if not even or not odd:
        return None
    left, _ = parts_from_graph(_variant_graph(even, name))
    right, _ = parts_from_graph(_variant_graph(odd, name))
    family = match_family(_as_previous(left), right, grain="x", window_start_iso="n")
    return Counter(family.events)


def _variant_graph(buckets: list[dict], name: str):
    hop_contacts = []
    publish_contacts = []
    for row in buckets:
        start = floor_time(_time(row["bucket_start"]), "5m")
        for hop in row.get("hops") or []:
            src, dst = normalize_node(hop.get("from_organ")), normalize_node(hop.get("to_organ"))
            count = int(hop.get("count") or 0)
            if not src or not dst or src == dst or count < 1 or is_door(src) or is_door(dst):
                continue
            hop_contacts.append(_bare(start, "bus_hop", src, dst, count))
        for pub in row.get("publishes") or []:
            src = normalize_node(pub.get("organ"))
            dst = str(pub.get("channel") or "").strip()
            count = int(pub.get("count") or 0)
            if not src or not dst or count < 1 or is_door(src):
                continue
            publish_contacts.append(_bare(start, "bus_publish", src, dst, count))
    if name == "hops":
        return graph_from_contacts(hop_contacts, lambda c: float(c.count))
    hop_mass = sum(c.count for c in hop_contacts)
    pub_mass = sum(c.count for c in publish_contacts)
    if name == "hops_plus_scaled_publishes":
        scale = (hop_mass / pub_mass) if pub_mass else 0.0

        def weight(c: Contact) -> float:
            if c.rail == "bus_hop":
                return float(c.count)
            return float(c.count) * scale

        return graph_from_contacts(hop_contacts + publish_contacts, weight)
    return graph_from_contacts(hop_contacts + publish_contacts, lambda c: float(c.count))


def _as_previous(parts) -> list[dict]:
    return [
        {"concept_id": f"p{i}", "level": 0, "members": dict(part.members), "mass": part.mass}
        for i, part in enumerate(parts)
    ]


def _edges(adj) -> set[tuple[str, str]]:
    edges = set()
    for src, row in adj.items():
        for dst in row:
            if src < dst:
                edges.add((src, dst))
    return edges


def _bare(start: datetime, rail: str, src: str, dst: str, count: int) -> Contact:
    dst_kind = "channel" if rail == "bus_publish" else "organ"
    return Contact(start, "5m", rail, "organ", src, dst_kind, dst, count, 0.0, 0.0, None)


def _time(value) -> datetime:
    if isinstance(value, datetime):
        ts = value
    else:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def rail_window(now: datetime, first_tract: datetime | None, last_tract: datetime | None) -> tuple[datetime, datetime]:
    """The call window the rail-share check can actually join.

    Thought paths start the day the recorder ships. Calls from before that
    have no path, so they are not unmatched work. They are not in the window.
    """
    end = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=1)
    if first_tract is not None:
        start = max(start, _as_utc(first_tract))
        if last_tract is not None:
            end = max(end, _as_utc(last_tract))
    return start, end


def _as_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def rail_day(calls: list[dict], tracts: list[dict]) -> dict:
    """One day's model-call accounting. This is acceptance check 3.

    Contact rows hold the tokens that became a node. The rest stay in the
    unattributed shares. Those two parts together equal the call table.
    A door label is never a node.
    """
    contacts, mass, _channels = contacts_from_calls(calls, first_publishers(tracts), grain="1d")
    contact_tokens = sum(c.work_tokens for c in contacts)
    unattributed = mass.no_correlation_tokens + mass.unmatched_tokens
    door_nodes = sorted({c.src for c in contacts if is_door(c.src)} | {c.dst for c in contacts if is_door(c.dst)})
    return {
        "calls": mass.calls,
        "llm_tokens": mass.tokens,
        "contact_tokens": contact_tokens,
        "unattributed_tokens": unattributed,
        "accounted": abs((contact_tokens + unattributed) - mass.tokens) < 1e-6,
        "http_door_share": (mass.http_door_tokens / mass.tokens) if mass.tokens else 0.0,
        "service_share": (mass.service_tokens / mass.tokens) if mass.tokens else 0.0,
        "no_correlation_share": mass.no_correlation_share,
        "unmatched_share": mass.unmatched_share,
        "unattributed_share": mass.unattributed_share,
        "door_nodes": door_nodes,
    }


def blank_share_by_kind(rows: list[dict]) -> dict[str, dict]:
    """Share of experience rows with no correlation id, per source kind.

    The voyage names this gap instead of ending on a blank step.
    """
    total: dict[str, int] = defaultdict(int)
    blank: dict[str, int] = defaultdict(int)
    for row in rows:
        kind = (row.get("source_kind") or "").strip() or "unknown"
        total[kind] += 1
        cid = row.get("correlation_id")
        if cid is None or str(cid).strip() == "":
            blank[kind] += 1
    return {
        kind: {"rows": total[kind], "blank": blank[kind], "blank_share": blank[kind] / total[kind]}
        for kind in sorted(total)
    }
