"""One window: contacts, concepts, and measures. No bus and no database."""

from __future__ import annotations

from datetime import datetime, timezone

from orion.mind_atlas.concepts import (
    class_counts,
    graph_from_contacts,
    hop_weight,
    match_family,
    parts_from_graph,
    token_weight,
)
from orion.mind_atlas.contacts import (
    DARK_RAILS,
    Contact,
    contacts_from_calls,
    contacts_from_cites,
    contacts_from_durable,
    contacts_from_gpu,
    contacts_from_mind_runs,
    contacts_from_notify,
    contacts_from_rollups,
    contacts_from_shown,
    floor_time,
    sum_contacts,
)
from orion.mind_atlas.measures import edge_set, link_turnover, median, node_roles, role_counts


def _iso(ts: datetime) -> str:
    return floor_time(ts, "5m").astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_window(
    *,
    window_start: datetime,
    window_end: datetime,
    grain: str,
    rollups: list[dict] | None = None,
    calls: list[dict] | None = None,
    gpu_events: list[dict] | None = None,
    shown: list[dict] | None = None,
    cites: list[dict] | None = None,
    notifies: list[dict] | None = None,
    mind_runs: list[dict] | None = None,
    durable: list[dict] | None = None,
    first_publishers: dict[str, tuple[str, str]] | None = None,
    previous: list[dict] | None = None,
    previous_edges: set[tuple[str, str]] | None = None,
    read_failures: list[str] | None = None,
    tracts: list[dict] | None = None,
    emit_5m: bool = False,
) -> dict:
    """Build one window payload and, for the hour, the 5-minute contact batches.

    The stored concept partition is weighted by tokens. Message-count variants
    are the replay's job. A partial rollup bucket is left out of the contacts
    and the flag on the window says so.
    """
    window_start = floor_time(window_start, grain)
    failures = list(read_failures or [])
    fine, skipped = contacts_from_rollups(rollups or [])
    call_contacts, mass, channel_tokens = contacts_from_calls(calls or [], first_publishers or {})
    cite_contacts, ages = contacts_from_cites(cites or [])
    fine = (
        fine
        + call_contacts
        + contacts_from_gpu(gpu_events or [])
        + contacts_from_shown(shown or [])
        + cite_contacts
        + contacts_from_notify(notifies or [])
        + contacts_from_mind_runs(mind_runs or [])
        + contacts_from_durable(durable or [])
    )
    summed = sum_contacts(fine, grain=grain, window_start=window_start)
    adj = graph_from_contacts(summed, token_weight)
    parts, contact_q = parts_from_graph(adj)
    family = match_family(
        previous or [],
        parts,
        grain=grain,
        window_start_iso=_iso(window_start),
        channel_tokens=channel_tokens,
    )
    hop_edges = edge_set(summed, hop_weight)
    partition = {}
    for index, part in enumerate(parts):
        for node in part.members:
            partition[node] = index
    roles = role_counts(node_roles(adj, partition))
    measures = {
        "lens": "tokens",
        "contact_q": contact_q,
        "link_turnover": (
            link_turnover(previous_edges, hop_edges) if previous_edges is not None else None
        ),
        "roles": roles,
        "events": {name: int(family.events.get(name, 0)) for name in (
            "born", "died", "split", "merged", "grew", "shrank", "continued",
        )},
        "class_counts": class_counts(family.events),
        "tract_size": _tract_size(tracts or []),
        "cite_depth_sec": {"n": len(ages), "p50": median(ages), "capped_at_sec": 30 * 24 * 3600},
        "skipped_partial_buckets": skipped,
        "read_failures": failures,
        "lonely_concepts": sum(1 for part in parts if len(part.members) == 1),
    }
    token_on_rails = _tokens_by_rail(summed)
    rail_share = {
        "token_rails": token_on_rails,
        "http_door_share": (mass.http_door_tokens / mass.tokens) if mass.tokens else 0.0,
        "service_share": (mass.service_tokens / mass.tokens) if mass.tokens else 0.0,
        "no_correlation_share": mass.no_correlation_share,
        "unmatched_share": mass.unmatched_share,
        "gpu_sec": sum(c.work_gpu_sec for c in summed if c.rail == "gpu_hold"),
        "message_count": sum(c.count for c in summed if c.rail == "bus_publish"),
        "model_tokens": mass.tokens,
        "contact_model_tokens": sum(c.work_tokens for c in summed if c.rail == "model_call"),
    }
    window = {
        "schema_version": "mind.atlas.window.v1",
        "window_start": window_start,
        "window_end": window_end,
        "grain": grain,
        "partial": skipped > 0 or bool(failures),
        "unattributed_share": mass.unattributed_share,
        "rail_share": rail_share,
        "dark_rails": [dict(item) for item in DARK_RAILS],
        "measures": measures,
        "contacts": [_contact_dict(c) for c in summed],
        "concepts": [_concept_dict(c) for c in family.concepts],
    }
    batches = []
    if emit_5m:
        by_bucket: dict[datetime, list[Contact]] = {}
        for contact in fine:
            by_bucket.setdefault(contact.bucket_start, []).append(contact)
        for start in sorted(by_bucket):
            batches.append({
                "schema_version": "mind.atlas.contact_batch.v1",
                "bucket_start": start,
                "grain": "5m",
                "contacts": [_contact_dict(c) for c in by_bucket[start]],
            })
    return {"window": window, "contact_batches": batches, "call_mass": mass, "hop_edges": hop_edges}


def _tokens_by_rail(contacts: list[Contact]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for c in contacts:
        if c.work_tokens:
            totals[c.rail] = totals.get(c.rail, 0.0) + c.work_tokens
    whole = sum(totals.values())
    if not whole:
        return {}
    return {rail: value / whole for rail, value in sorted(totals.items())}


def _tract_size(tracts: list[dict]) -> dict:
    organs = [float(t.get("organ_count") or 0) for t in tracts]
    durations = []
    for t in tracts:
        try:
            start = t["segment_started_at"]
            end = t["ended_at"]
            if hasattr(start, "timestamp"):
                durations.append((end - start).total_seconds())
        except (TypeError, KeyError):
            continue
    return {"n": len(tracts), "organs_p50": median(organs), "duration_p50_sec": median(durations)}


def _contact_dict(c: Contact) -> dict:
    return {
        "bucket_start": c.bucket_start,
        "grain": c.grain,
        "rail": c.rail,
        "src_kind": c.src_kind,
        "src": c.src,
        "dst_kind": c.dst_kind,
        "dst": c.dst,
        "count": c.count,
        "work_tokens": c.work_tokens,
        "work_gpu_sec": c.work_gpu_sec,
        "latency_mean_sec": c.latency_mean_sec,
    }


def _concept_dict(c) -> dict:
    return {
        "concept_id": c.concept_id,
        "level": c.level,
        "name_terms": c.name_terms,
        "name_from": c.name_from,
        "members": c.members,
        "mass": c.mass,
        "parent_ids": c.parent_ids,
        "event": c.event,
    }
