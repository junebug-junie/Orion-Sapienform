"""Gate tests for the mind atlas reducer. No database and no bus."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.mind_atlas.concepts import graph_from_contacts, match_family, parts_from_graph, token_weight
from orion.mind_atlas.contacts import (
    contacts_from_calls,
    contacts_from_gpu,
    contacts_from_rollups,
    contacts_from_shown,
)
from orion.mind_atlas.cycle import run_mind_atlas_cycle
from orion.mind_atlas.enrich import enrich_tracts, first_publishers
from orion.mind_atlas.load import previous_for_match
from orion.mind_atlas.measures import link_turnover, node_roles, summarize_series
from orion.mind_atlas.normalize import is_door, normalize_node
from orion.mind_atlas.reduce import build_window
from orion.mind_atlas.replay import blank_share_by_kind, rail_day, rail_window, replay_rollups
from orion.schemas.mind_atlas import MindAtlasBatchV1

T0 = datetime(2026, 12, 11, 2, 0, tzinfo=timezone.utc)


def test_a_catch_up_read_is_primes_not_a_new_organ():
    # experience_shown.reader_organ holds the reader key prime_catchup for Prime's in-order read.
    [c] = contacts_from_shown([{"reader_organ": "prime_catchup", "shown_at": T0}, {"reader_organ": "prime", "shown_at": T0}])
    assert c.src == "prime" and c.count == 2


def _hop(src, dst, count=1, latency=1.0):
    return {"from_organ": src, "to_organ": dst, "count": count, "latency_mean_sec": latency}


def _pub(organ, channel, count):
    return {"organ": organ, "channel": channel, "count": count}


def _bucket(start, hops, publishes=None, partial=False):
    return {"bucket_start": start, "hops": hops, "publishes": publishes or [], "partial": partial}


def _call(at, holder, tokens, cid="", model="claude"):
    return {
        "call_id": f"call-{cid or holder}-{tokens}",
        "recorded_at": at,
        "holder": holder,
        "model": model,
        "correlation_id": cid,
        "prompt_tokens": tokens // 2,
        "completion_tokens": tokens - tokens // 2,
    }


def test_doors_are_not_nodes_and_service_names_collapse():
    assert normalize_node("orion-hub") == normalize_node("hub") == "hub"
    assert is_door("http:anthropic") and is_door("orion-llm-gateway")
    contacts, skipped = contacts_from_rollups([
        _bucket(T0, [
            _hop("http:anthropic", "orion-hub"),
            _hop("orion-hub", "mind", count=2),
            _hop("hub", "orion-mind", count=3),
        ]),
    ])
    assert skipped == 0
    hops = [c for c in contacts if c.rail == "bus_hop"]
    assert len(hops) == 1
    assert hops[0].src == "hub" and hops[0].dst == "mind" and hops[0].count == 5
    assert is_door("http:openai/ai-town")
    prefixed, _ = contacts_from_rollups([_bucket(T0, [_hop("http:openai/ai-town", "hub")])])
    assert prefixed == []


def test_a_door_shaped_caller_does_not_become_a_node():
    contacts, mass, _channels = contacts_from_calls(
        [_call(T0, "http:openai/ai-town", 10, "cid")],
        {"cid": ("orion-llm-gateway", "orion:llm:request")},
    )
    assert contacts == []
    assert mass.http_door_tokens == 10
    assert mass.service_tokens == 0
    assert mass.unmatched_share == 1
    attributed, _mass, _channels = contacts_from_calls(
        [_call(T0, "http:openai/ai-town", 10, "cid")],
        {"cid": ("orion-hub", "orion:mind:run")},
    )
    assert attributed[0].src == "hub"
    assert "http:openai/ai-town" not in {c.src for c in attributed}


def test_concept_mass_counts_each_token_once():
    contacts, _mass, _channels = contacts_from_calls([_call(T0, "hub", 10, "c", model="local")], {})
    parts, _q = parts_from_graph(graph_from_contacts(contacts, token_weight))
    level0 = [part for part in parts if part.level == 0]
    assert sum(part.mass for part in level0) == 10


def test_a_partial_window_is_not_the_next_parent():
    concepts, edges = previous_for_match(True, [{"concept_id": "old"}], {("a", "b")})
    assert concepts == [] and edges is None
    kept, kept_edges = previous_for_match(False, [{"concept_id": "old"}], {("a", "b")})
    assert kept_edges == {("a", "b")} and kept[0]["concept_id"] == "old"


def test_replay_does_not_pair_across_a_partial_or_missing_hour():
    start = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)

    def hour(n, hops, partial=False):
        at = start + timedelta(hours=n)
        return [
            _bucket(at, hops, partial=partial),
            _bucket(at + timedelta(minutes=5), hops),
        ]

    pair = [_hop("a", "b", 4), _hop("c", "d", 4)]
    other = [_hop("e", "f", 4), _hop("g", "h", 4)]
    partial = replay_rollups(hour(0, pair) + hour(1, pair, partial=True) + hour(2, other))
    missing = replay_rollups(hour(0, pair) + hour(2, other))
    for report in (partial, missing):
        events = report["grains"]["1h"]["variants"]["hops"]["events"]
        assert events["born"] == 0
        assert events["died"] == 0


def test_partial_buckets_are_skipped_and_flagged():
    built = build_window(
        window_start=T0,
        window_end=T0 + timedelta(hours=1),
        grain="1h",
        rollups=[_bucket(T0, [_hop("hub", "mind")], partial=True)],
    )
    assert built["window"]["partial"] is True
    assert built["window"]["measures"]["skipped_partial_buckets"] == 1
    assert built["window"]["contacts"] == []


def test_model_call_tokens_balance_and_doors_are_attributed():
    publishers = {"cid-1": ("orion-durable-runs", "orion:reading:turn:request")}
    contacts, mass, channels = contacts_from_calls([
        _call(T0, "http:anthropic", 10, "cid-1"),
        _call(T0, "http:openai", 5, ""),
        _call(T0, "orion-hub", 7, "cid-2", model="local") | {"duration_ms": 1500},
        _call(T0, "http:anthropic", 4, "missing"),
    ], publishers)
    assert mass.tokens == 26
    assert abs(mass.unattributed_share - 9 / 26) < 1e-9
    assert mass.no_correlation_share == 5 / 26
    assert mass.unmatched_share == 4 / 26
    assert sum(c.work_tokens for c in contacts) == 17
    sources = {(c.src, c.dst) for c in contacts}
    assert ("durable-runs", "claude") in sources
    assert ("hub", "local") in sources
    assert "http:anthropic" not in {c.src for c in contacts}
    assert channels["durable-runs"]["orion:reading:turn:request"] == 10
    hub = next(c for c in contacts if c.src == "hub")
    assert hub.latency_mean_sec == 1.5


def test_blank_holder_is_not_a_service():
    _contacts, mass, _channels = contacts_from_calls([_call(T0, "", 8, "")], {})
    assert mass.tokens == 8
    assert mass.service_tokens == 0
    assert mass.http_door_tokens == 0
    assert mass.no_correlation_share == 1


def test_rail_day_accounts_for_every_token_and_hides_doors():
    report = rail_day(
        [_call(T0, "http:anthropic", 10, "cid-1"), _call(T0, "http:openai", 5, "")],
        [{
            "correlation_id": "cid-1",
            "segment_started_at": T0,
            "steps": [{"organ": "orion-hub", "channel": "orion:mind:run", "offset_ms": 0}],
        }],
    )
    assert report["accounted"] is True
    assert report["llm_tokens"] == 15
    assert report["contact_tokens"] == 10
    assert report["door_nodes"] == []
    assert report["http_door_share"] == 1


def test_rail_window_starts_when_paths_start():
    now = datetime(2026, 12, 11, 19, 35, tzinfo=timezone.utc)
    start, end = rail_window(now, now - timedelta(hours=3), now - timedelta(minutes=1))
    assert start == now - timedelta(hours=3)
    assert end == now - timedelta(minutes=1)
    full_start, full_end = rail_window(now, now - timedelta(days=3), now - timedelta(days=1))
    assert full_end - full_start == timedelta(days=1)


def test_gpu_seconds_come_from_released_holds_only():
    rows = contacts_from_gpu([
        {"event": "acquired", "holder": "hub", "role": "chat", "held_ms": 0, "generated_at": T0},
        {"event": "released", "holder": "orion-hub", "role": "chat", "held_ms": 14000, "generated_at": T0},
    ])
    assert len(rows) == 1
    assert rows[0].src == "hub" and rows[0].dst == "chat"
    assert rows[0].work_gpu_sec == 14
    assert rows[0].work_tokens == 0


def test_same_window_twice_is_continued_not_born():
    rollups = [_bucket(T0, [_hop("a", "b", 5), _hop("c", "d", 5)]), _bucket(T0 + timedelta(minutes=5), [_hop("a", "b", 5), _hop("c", "d", 5)])]
    first = build_window(window_start=T0, window_end=T0 + timedelta(hours=1), grain="1h", rollups=rollups)
    # Token lens has no tokens, so the concept list is empty. The family matcher
    # is what says continued. Feed it the hop graph's parts directly.
    from orion.mind_atlas.concepts import graph_from_contacts
    from orion.mind_atlas.contacts import contacts_from_rollups as from_rollups
    contacts, _ = from_rollups(rollups)
    parts, q = parts_from_graph(graph_from_contacts(contacts, lambda c: float(c.count) if c.rail == "bus_hop" else 0))
    assert q is not None and q > 0
    assert len(parts) == 2
    previous = [
        {"concept_id": f"p{i}", "level": 0, "members": dict(part.members), "mass": part.mass, "event": "born"}
        for i, part in enumerate(parts)
    ]
    family = match_family(previous, parts, grain="1h", window_start_iso="t")
    living = [c for c in family.concepts if c.level == 0 and c.event != "died"]
    assert living
    assert all(c.event == "continued" for c in living)
    assert family.events.get("born", 0) == 0
    assert first["window"]["concepts"] == []


def test_a_new_community_beats_a_zero_noise_floor():
    start = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)

    def hour(at, extra=False):
        hops = [_hop("a", "b", 4), _hop("c", "d", 4)]
        if extra:
            hops.append(_hop("e", "f", 4))
        return [_bucket(at, hops), _bucket(at + timedelta(minutes=5), hops)]

    rows = []
    for n in range(8):
        rows.extend(hour(start + timedelta(hours=n), extra=n >= 6))
    report = replay_rollups(rows)
    hops = report["grains"]["1h"]["variants"]["hops"]
    six_hops = report["grains"]["6h"]["variants"]["hops"]
    one_hour = hops["born_died"]
    six_hour = six_hops["born_died"]
    assert one_hour["floor"] == 0 and one_hour["above"] is True
    assert six_hour["floor"] == 0 and six_hour["above"] is True
    assert report["formation_above_noise"] is True
    assert hops["same_size"]["pairs"] > 0
    assert six_hops["same_size"]["pairs"] >= 0


def test_scaled_publish_weight_matches_hop_weight():
    from orion.mind_atlas.replay import _variant_graph

    rows = [_bucket(T0, [_hop("a", "b", 4)], [_pub("health", "orion:system:health", 10000)])]
    raw = _variant_graph(rows, "hops_plus_raw_publishes")
    scaled = _variant_graph(rows, "hops_plus_scaled_publishes")
    assert raw["health"]["orion:system:health"] == 10000
    assert scaled["health"]["orion:system:health"] == 4


def test_turnover_zero_is_frozen_and_a_flat_series_is_marked_drop():
    assert link_turnover({("a", "b")}, {("a", "b")}) == 0
    assert link_turnover({("a", "b")}, {("c", "d")}) == 1
    flat = summarize_series([0.2, 0.2, 0.2, 0.2], at_rest=lambda v: 0.05 <= v <= 0.5)
    assert flat["pinned"] and flat["drop"]
    short = summarize_series([0.2, 0.2], at_rest=lambda v: True)
    assert short["drop"] is False


def test_lonely_island_is_one_neighbor():
    adj = {"solo": {"hub": 1.0}, "hub": {"solo": 1.0, "other": 1.0}, "other": {"hub": 1.0}}
    partition = {"solo": 0, "hub": 0, "other": 0}
    roles = node_roles(adj, partition)
    assert roles["solo"] == "lonely_island"


def test_enrichment_keeps_calls_and_gpu_and_skips_a_stamped_path():
    tracts = [
        {
            "correlation_id": "cid",
            "segment_started_at": T0,
            "ended_at": T0 + timedelta(seconds=5),
            "enriched_at": None,
            "steps": [{"organ": "durable-runs", "channel": "orion:reading:turn:request", "offset_ms": 0}],
        },
        {"correlation_id": "done", "segment_started_at": T0, "enriched_at": T0, "steps": []},
    ]
    updates = enrich_tracts(
        tracts,
        [{"call_id": "c1", "correlation_id": "cid", "recorded_at": T0, "model": "claude", "prompt_tokens": 3, "completion_tokens": 4, "holder": "http:anthropic"}],
        [{"event": "released", "turn_correlation_id": "cid", "generated_at": T0, "held_ms": 2000, "holder": "hub", "role": "chat", "lease_id": "L"}],
    )
    assert len(updates) == 1
    assert updates[0]["calls"][0]["completion_tokens"] == 4
    assert updates[0]["gpu"][0]["held_sec"] == 2
    assert first_publishers(tracts)["cid"][0] == "durable-runs"


def test_enrichment_keeps_work_inside_the_path():
    tracts = [{
        "correlation_id": "cid",
        "segment_started_at": T0,
        "ended_at": T0 + timedelta(seconds=10),
        "enriched_at": None,
        "steps": [{"organ": "hub", "channel": "orion:mind:run", "offset_ms": 0}],
    }]
    updates = enrich_tracts(
        tracts,
        [
            {"call_id": "in", "correlation_id": "cid", "recorded_at": T0 + timedelta(seconds=1),
             "model": "claude", "prompt_tokens": 1, "completion_tokens": 1, "holder": "hub"},
            {"call_id": "out", "correlation_id": "cid", "recorded_at": T0 + timedelta(hours=2),
             "model": "claude", "prompt_tokens": 9, "completion_tokens": 9, "holder": "hub"},
        ],
        [{"event": "released", "turn_correlation_id": "cid", "generated_at": T0 + timedelta(hours=2),
          "held_ms": 9000, "holder": "hub", "role": "chat"}],
    )
    assert [call["call_id"] for call in updates[0]["calls"]] == ["in"]
    assert updates[0]["gpu"] == []
    untimed = enrich_tracts(
        tracts,
        [{"call_id": "notime", "correlation_id": "cid", "model": "claude", "prompt_tokens": 1, "completion_tokens": 1, "holder": "hub"}],
        [{"event": "released", "turn_correlation_id": "cid", "held_ms": 1000, "holder": "hub", "role": "chat"}],
    )
    assert untimed[0]["calls"] == []
    assert untimed[0]["gpu"] == []


def test_blank_correlation_share_is_per_kind():
    share = blank_share_by_kind([
        {"source_kind": "reading", "correlation_id": "x"},
        {"source_kind": "reading", "correlation_id": ""},
        {"source_kind": "dream", "correlation_id": None},
    ])
    assert share["reading"]["blank_share"] == 0.5
    assert share["dream"]["blank"] == 1


def test_cycle_publishes_a_window_and_stays_quiet_when_disabled():
    captured = {}

    def loader(start, end):
        return {
            "rollups": [_bucket(start, [_hop("hub", "mind")]), _bucket(start + timedelta(minutes=5), [_hop("hub", "mind")])],
            "calls": [_call(start, "http:anthropic", 8, "cid")],
            "gpu_events": [],
            "shown": [],
            "cites": [],
            "notifies": [],
            "mind_runs": [],
            "durable": [],
            "tracts": [{
                "correlation_id": "cid",
                "segment_started_at": start,
                "ended_at": start + timedelta(seconds=2),
                "organ_count": 2,
                "enriched_at": None,
                "steps": [
                    {"organ": "durable-runs", "channel": "orion:reading:turn:request", "offset_ms": 0},
                    {"organ": "mind", "channel": "orion:mind:run", "offset_ms": 10},
                ],
            }],
            "failures": [],
        }

    def publish(batches):
        captured["batches"] = batches
        return {"ok": True, "published": len(batches), "error": None}

    quiet = run_mind_atlas_cycle(enabled=False, now=T0 + timedelta(hours=1))
    assert quiet["stage"] == "disabled"
    result = run_mind_atlas_cycle(
        enabled=True,
        now=T0 + timedelta(hours=1, minutes=3),
        loader=loader,
        previous_loader=lambda grain, start: ([], None),
        publisher=publish,
    )
    assert result["ok"] is True
    assert result["published"] >= 1
    windows = [b for b in captured["batches"] if b.get("window")]
    assert len(windows) == 1
    MindAtlasBatchV1.model_validate(windows[0])
    window = windows[0]["window"]
    assert window["rail_share"]["model_tokens"] == 8
    assert window["rail_share"]["contact_model_tokens"] == 8
    assert window["concepts"]
    assert "http:anthropic" not in {c["src"] for c in window["contacts"]}
    enrich = [b for b in captured["batches"] if b.get("enrichment")]
    assert enrich and enrich[0]["enrichment"]["updates"][0]["calls"]


def test_a_batch_refuses_two_bodies():
    try:
        MindAtlasBatchV1.model_validate({
            "batch_id": "b",
            "node": "athena",
            "window": {"schema_version": "mind.atlas.window.v1"},
            "contact_batch": {"schema_version": "mind.atlas.contact_batch.v1"},
        })
    except Exception:
        return
    raise AssertionError("two bodies were accepted")
