"""Mind Atlas read API. The picture rules live in the shaping, not in the paint."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import mind_atlas_routes as atlas  # noqa: E402

T0 = datetime(2026, 12, 12, 0, tzinfo=timezone.utc)
T6 = datetime(2026, 12, 12, 6, tzinfo=timezone.utc)
T12 = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
INDEX = (HUB_ROOT / "templates" / "index.html").read_text()


def _window(start, *, partial=False, unattributed=0.026, no_corr=0.01, unmatched=0.016, measures=None, dark=None):
    return {
        "window_start": start,
        "window_end": start,
        "grain": "6h",
        "partial": partial,
        "unattributed_share": unattributed,
        "measures": measures if measures is not None else {
            "lens": "tokens",
            "contact_q": 0.4,
            "link_turnover": 0.2,
            "roles": {"hub": 1, "connector": 2, "peripheral": 3, "lonely_island": 4},
            "events": {"born": 1, "died": 0, "split": 1, "merged": 0},
        },
        "rail_share": {
            "no_correlation_share": no_corr,
            "unmatched_share": unmatched,
            "http_door_share": 0.88,
            "service_share": 0.12,
            "model_tokens": 100.0,
            "gpu_sec": 3.0,
            "message_count": 9,
        },
        "dark_rails": dark if dark is not None else [
            {"rail": "embeddings_chroma", "producer": "vector-host", "note": "no row"},
        ],
    }


def _concept(concept_id, level, event, *, mass=10, members=None, name="", start=T0):
    return {
        "window_start": start,
        "grain": "6h",
        "concept_id": concept_id,
        "level": level,
        "name_terms": name,
        "members": members or {"hub": 1.0},
        "mass": mass,
        "parent_ids": [],
        "event": event,
        "above_floor": True,
    }


def test_door_names_are_not_nodes_and_a_bare_openai_is_not_a_door():
    dropped = atlas.shape_contact(
        {"src": "http:openai/ai-town", "dst": "hub", "rail": "model_call", "count": 1,
         "work_tokens": 5, "work_gpu_sec": 0},
        "tokens",
    )
    exact = atlas.shape_contact(
        {"src": "http:openai", "dst": "hub", "rail": "model_call", "count": 1,
         "work_tokens": 5, "work_gpu_sec": 0},
        "tokens",
    )
    kept = atlas.shape_contact(
        {"src": "openai", "dst": "hub", "rail": "model_call", "count": 1,
         "work_tokens": 5, "work_gpu_sec": 0},
        "tokens",
    )
    prefixed = atlas.shape_contact(
        {"src": "orion-hub", "dst": "llm-gateway", "rail": "model_call", "count": 1,
         "work_tokens": 5, "work_gpu_sec": 0},
        "tokens",
    )
    assert dropped is None
    assert exact is None
    assert kept is not None and kept["src"] == "openai"
    assert prefixed is None
    step = atlas.shape_step({"organ": "http:anthropic", "channel": "orion:x", "offset_ms": 0})
    assert step["node"] is False and step["organ"] is None
    assert "http:anthropic" not in json.dumps(step)
    gate = atlas.shape_step({"organ": "orion-llm-gateway", "channel": "orion:x", "offset_ms": 1})
    assert gate["door"] is True and gate["node"] is False and gate["organ"] is None
    assert "llm-gateway" not in json.dumps(gate)
    blank = atlas.shape_step({"organ": None, "channel": "orion:mind:run", "offset_ms": 2})
    assert blank["door"] is False and blank["node"] is False
    calls = atlas.shape_work_list([
        {"holder": "http:anthropic", "model": "claude", "prompt_tokens": 3, "completion_tokens": 1},
        {"holder": "cortex-exec", "model": "local", "prompt_tokens": 2, "completion_tokens": 2},
    ])
    dumped = json.dumps(calls)
    assert "http:anthropic" not in dumped
    assert calls[0]["door"] is True and "holder" not in calls[0]
    assert calls[1]["holder"] == "cortex-exec"


def test_two_unattributed_numbers_stay_apart():
    shaped = atlas.shape_window(_window(T0), [], [], "tokens")
    assert shaped["no_correlation_share"] == 0.01
    assert shaped["no_correlation_label"] == atlas.NO_CORRELATION_LABEL
    assert shaped["unmatched_share"] == 0.016
    assert shaped["unmatched_label"] == atlas.UNMATCHED_LABEL
    assert shaped["unattributed_share"] == 0.026
    assert shaped["no_correlation_share"] != shaped["unmatched_share"]


def test_a_partial_window_is_an_undercount_and_a_gap_is_not_a_quiet_hour():
    body = atlas.assemble_windows(
        [_window(T0, partial=True), _window(T12, partial=False)],
        [],
        [],
        grain="6h",
        lens="tokens",
    )
    windows = body["windows"]
    assert [item["window_start"] for item in windows] == [
        "2026-12-12T00:00:00Z",
        "2026-12-12T06:00:00Z",
        "2026-12-12T12:00:00Z",
    ]
    assert windows[0]["partial"] is True
    assert windows[0]["partial_label"] == atlas.PARTIAL_LABEL
    assert "undercount" in windows[0]["partial_label"]
    gap = windows[1]
    assert gap["gap"] is True and gap["quiet"] is False
    assert gap["label"] == atlas.GAP_LABEL
    assert "quiet hour" in gap["label"]
    assert gap["concepts"] == [] and gap["contacts"] == []


def test_no_model_work_is_not_said_before_the_reducer_has_looked():
    unseen = atlas.model_work(None, None)
    assert unseen["looked"] is False and unseen["say_no_model_work"] is False
    empty = atlas.model_work([], datetime(2026, 12, 12, tzinfo=timezone.utc))
    assert empty["looked"] is True and empty["say_no_model_work"] is True
    assert empty["text"] == atlas.LOOKED_EMPTY
    present = atlas.model_work([{"call_id": "a"}], datetime(2026, 12, 12, tzinfo=timezone.utc))
    assert present["say_no_model_work"] is False


def test_cite_age_is_not_a_call_duration():
    cite = atlas.shape_contact(
        {"src": "hub", "dst": "chat_turn", "rail": "cite", "count": 2,
         "work_tokens": 0, "work_gpu_sec": 0, "latency_mean_sec": 40},
        "messages",
    )
    hop = atlas.shape_contact(
        {"src": "hub", "dst": "mind", "rail": "bus_hop", "count": 2,
         "work_tokens": 0, "work_gpu_sec": 0, "latency_mean_sec": 0.2},
        "messages",
    )
    assert cite["latency_means"] == atlas.CITE_AGE_LABEL
    assert "duration" in cite["latency_means"]
    assert hop["latency_means"] is None
    assert cite["count"] == 2
    assert cite["weight"] == 0
    assert cite["work_tokens"] == 0
    assert hop["weight"] == 2


def test_a_cite_kind_with_no_correlation_id_is_a_labelled_gap():
    gaps = atlas.cite_gaps(
        [
            {"source_kind": "curiosity_run", "correlation_id": None, "event_id": "curiosity_run:1",
             "cited_at": T0},
            {"source_kind": "chat_turn", "correlation_id": "abc", "event_id": "chat_turn:1",
             "cited_at": T0},
        ],
        [{"event_id": "chat_turn:9", "source_kind": "chat_turn", "occurred_at": T0}],
    )
    assert len(gaps) == 1
    assert gaps[0]["kind"] == "curiosity_run"
    assert gaps[0]["label"] == atlas.CITE_GAP_LABEL
    assert gaps[0]["near"][0]["label"] == atlas.NEAR_LABEL
    assert "4566" in gaps[0]["label"]
    missed = atlas.cite_gaps(
        [{"source_kind": None, "correlation_id": None, "event_id": None, "cited_at": T0}],
        [],
    )
    assert missed[0]["label"] == atlas.JOIN_MISS_LABEL
    assert "4566" not in missed[0]["label"]
    groups = atlas.blank_groups([
        {"source_kind": "day_letter", "correlation_id": None, "cited_at": T0, "event_id": "day_letter:1"},
        {"source_kind": "curiosity_run", "correlation_id": None, "cited_at": T12, "event_id": "curiosity_run:1"},
        {"source_kind": "chat_turn", "correlation_id": "abc", "cited_at": T6, "event_id": "chat_turn:1"},
    ])
    assert [group["kind"] for group in groups] == ["curiosity_run", "day_letter"]
    assert groups[0]["when"] == T12
    assert groups[1]["when"] == T0
    two = atlas.blank_groups([
        {"source_kind": "day_letter", "correlation_id": None, "cited_at": T0, "event_id": "day_letter:1"},
        {"source_kind": "day_letter", "correlation_id": None, "cited_at": T12, "event_id": "day_letter:2"},
    ])
    assert [group["when"] for group in two] == [T0, T12]
    assert atlas.sibling_names(["hub", "hub.retro_commentary", "hub:watch", "mind"], "hub") == [
        "hub.retro_commentary", "hub:watch",
    ]


def test_dark_rails_are_unlit_and_grow_no_edges():
    shaped = atlas.shape_window(_window(T0), [], [], "tokens")
    assert shaped["dark_rails"] == [{
        "rail": "embeddings_chroma",
        "producer": "vector-host",
        "note": "no row",
        "label": "no row",
        "lit": False,
    }]
    assert "edges" not in shaped["dark_rails"][0]
    dumped = json.dumps(shaped["dark_rails"])
    assert "edges" not in dumped


def test_rest_share_is_not_calm_and_the_other_measures_keep_their_words():
    notes = atlas.measure_notes({"contact_q": 0.04, "link_turnover": 0, "rest_share": 1.0})
    assert notes["contact_q"] == "no regions"
    assert notes["link_turnover"] == "frozen"
    assert notes["rest_share"] == "not a calm state"
    quiet = atlas.measure_notes({"contact_q": 0.4, "link_turnover": 0.2})
    assert "contact_q" not in quiet and "link_turnover" not in quiet
    assert "rest_share" not in quiet


def test_concepts_have_no_floor_badge_and_a_cloud_born_is_not_a_family_birth():
    cloud = atlas.shape_concept(_concept("cloud:6h:2026-12-12T00:00:00Z:0", 1, "born", members={"agent": 0.5, "http:openai": 0.5}))
    family = atlas.shape_concept(_concept("ma:6h:2026-12-12T00:00:00Z:0", 0, "born", name="request · turn"))
    dumped = json.dumps({"cloud": cloud, "family": family})
    assert "above_floor" not in dumped
    assert "http:openai" not in dumped
    assert cloud["family_event"] is False
    assert cloud["event_note"] == atlas.CLOUD_BORN_NOTE
    assert cloud["members"] == {"agent": 0.5}
    assert family["family_event"] is True
    assert family["event_note"] is None
    assert family["event"] == "born"
    assert family["name"] == "request · turn"
    assert cloud["name_is_id"] is False
    bare = atlas.shape_concept(_concept("cloud:6h:x:9", 1, "born", name="", members={"http:openai": 1}))
    assert bare["name_is_id"] is True
    assert bare["members"] == {}


def test_roles_are_counts_on_the_window_and_concepts_have_no_role():
    shaped = atlas.shape_window(
        _window(T0),
        [_concept("ma:1", 0, "split")],
        [],
        "tokens",
    )
    assert shaped["roles"]["lonely_island"] == 4
    assert "role" not in shaped["concepts"][0]


def test_lenses_are_never_added_together():
    row = {"src": "hub", "dst": "mind", "rail": "model_call", "count": 4, "work_tokens": 10, "work_gpu_sec": 7}
    assert atlas.lens_weight(row, "tokens") == 10
    assert atlas.lens_weight(row, "gpu") == 0
    assert atlas.lens_weight(row, "messages") == 0
    bus = {"src": "hub", "dst": "mind", "rail": "bus_hop", "count": 4, "work_tokens": 10, "work_gpu_sec": 7}
    hold = {"src": "hub", "dst": "lane", "rail": "gpu_hold", "count": 4, "work_tokens": 10, "work_gpu_sec": 7}
    assert atlas.lens_weight(bus, "messages") == 4
    assert atlas.lens_weight(bus, "tokens") == 0
    assert atlas.lens_weight(hold, "gpu") == 7
    token = atlas.shape_contact(row, "tokens")
    assert token["weight"] == 10
    assert token["weight"] != 10 + 7 + 4


def test_the_family_tree_stays_on_the_picture():
    body = atlas.assemble_windows([_window(T0, partial=True)], [_concept("ma:1", 0, "born")], [], grain="6h", lens="tokens")
    dumped = json.dumps(body)
    assert body["family_tree"] is True
    assert "no formation above noise" not in dumped
    assert body["windows"][0]["concepts"][0]["event"] == "born"


def test_windows_carry_one_message_grouping_for_the_whole_record():
    def sent(start, src, channel):
        return {"bucket_start": start, "rail": "bus_publish", "src_kind": "organ", "src": src, "dst_kind": "channel", "dst": channel, "count": 5}

    later = datetime(2026, 12, 13, tzinfo=timezone.utc)
    body = atlas.assemble_windows(
        [_window(T0, partial=False), _window(later, partial=False)],
        [],
        [sent(T0, "orion-vision-host", "orion:vision:frames"), sent(later, "bus", "orion:grammar:event"), sent(T0, "http:openai", "orion:door:x")],
        grain="6h",
        lens="tokens",
    )
    groups = body["message_groups"]
    assert {c["name"] for c in groups["clouds"]} == {"frames · vision", "event · grammar"}
    assert {o for c in groups["concepts"] for o in c["organs"]} == {"vision-host", "bus"}


def test_a_tract_says_order_of_arrival_not_cause():
    shaped = atlas.shape_tract(
        "cid-1",
        [{
            "segment_started_at": T0,
            "ended_at": T6,
            "steps": [{"organ": "orion-hub", "channel": "orion:chat", "offset_ms": 0}],
            "calls": None,
            "gpu": None,
            "enriched_at": None,
        }],
        [{"event_id": "chat_turn:1", "source_kind": "chat_turn", "occurred_at": T0}],
    )
    assert shaped["order_note"] == "order of arrival, not cause"
    assert shaped["segments"][0]["model_work"]["say_no_model_work"] is False
    assert shaped["segments"][0]["steps"][0]["organ"] == "hub"
    assert shaped["source_rows"][0]["ref"] == "experience:chat_turn:1"


def _client():
    app = FastAPI()
    app.include_router(atlas.router)
    return TestClient(app)


def test_windows_route_defaults_to_six_hours_and_one_hour_is_only_a_zoom(monkeypatch):
    monkeypatch.setattr(atlas, "fetch_windows", lambda grain, start, end: ([], [], []))
    client = _client()
    body = client.get(
        "/api/mind-atlas/windows",
        params={"from": "2026-12-12T00:00:00Z", "to": "2026-12-12T12:00:00Z"},
    ).json()
    assert body["grain"] == "6h"
    assert body["lens"] == "tokens"
    assert body["zoom_grain"] == "1h"
    assert body["default_grain"] == "6h"
    zoom = client.get(
        "/api/mind-atlas/windows",
        params={"grain": "1h", "lens": "gpu", "from": "2026-12-12T00:00:00Z", "to": "2026-12-12T06:00:00Z"},
    ).json()
    assert zoom["grain"] == "1h" and zoom["lens"] == "gpu"
    assert client.get("/api/mind-atlas/windows", params={"grain": "5m", "from": "2026-12-12T00:00:00Z", "to": "2026-12-12T06:00:00Z"}).status_code == 400


def test_the_windows_answer_carries_message_groups_the_card_can_open(monkeypatch):
    contact = {"bucket_start": T0, "rail": "bus_publish", "src_kind": "organ", "src": "orion-vision-host", "dst_kind": "channel", "dst": "orion:vision:frames", "count": 5}
    monkeypatch.setattr(atlas, "fetch_windows", lambda grain, start, end: ([_window(T0, partial=False)], [], [contact]))
    answer = _client().get("/api/mind-atlas/windows", params={"from": "2026-12-12T00:00:00Z", "to": "2026-12-13T00:00:00Z"})
    assert answer.status_code == 200
    groups = answer.json()["message_groups"]
    known = {c["id"]: c for c in groups["concepts"]}
    assert groups["clouds"] and all(i in known for cloud in groups["clouds"] for i in cloud["concepts"])
    assert known["mg:0"]["channels"] == ["orion:vision:frames"]
    assert known["mg:0"]["organs"] == ["vision-host"]


def test_concept_organ_and_tract_routes(monkeypatch):
    monkeypatch.setattr(atlas, "fetch_concept", lambda concept_id: {"concept_id": concept_id, "rows": [], "inside": []})
    monkeypatch.setattr(
        atlas, "fetch_organ",
        lambda organ, start, end, grain, lens: {"organ": organ, "contacts": [], "tracts": [], "cite_gaps": []},
    )
    monkeypatch.setattr(atlas, "fetch_tract", lambda correlation_id: atlas.shape_tract(correlation_id, [], []))
    client = _client()
    concept = client.get("/api/mind-atlas/concept/cloud:6h:2026-12-12T18:00:00Z:1")
    assert concept.status_code == 200
    assert concept.json()["concept_id"].endswith(":1")
    organ = client.get(
        "/api/mind-atlas/organ/vision-council",
        params={"from": "2026-12-12T18:00:00Z", "to": "2026-12-13T00:00:00Z"},
    )
    assert organ.status_code == 200
    assert organ.json()["organ"] == "vision-council"
    assert client.get("/api/mind-atlas/organ/http:openai/ai-town").status_code == 404
    tract = client.get("/api/mind-atlas/tract/e18f48fc-7d75-4b76-98d9-e9d67705c61d")
    assert tract.status_code == 200
    assert tract.json()["order_note"] == atlas.ORDER_LABEL


def test_a_path_with_a_source_row_is_listed_before_one_without(monkeypatch):
    def fake_rows(sql, params):
        assert params["organ"] == "durable-runs"
        if "temporal_self_event" not in sql:
            return []
        return [{
            "correlation_id": "no-row" if "NOT EXISTS" in sql else "has-row",
            "segment_started_at": T0,
            "ended_at": T6,
            "step_count": 2,
            "organ_count": 2,
        }]

    monkeypatch.setattr(atlas, "_rows", fake_rows)
    body = atlas.fetch_organ("durable-runs", T0, T6, "6h", "tokens")
    assert [item["correlation_id"] for item in body["tracts"]] == ["has-row", "no-row"]
    assert body["tracts"][0]["has_source"] is True
    assert body["tracts"][1]["has_source"] is False
    assert body["tracts_capped"] is False


def test_the_inner_sky_card_has_the_five_tabs_and_keeps_the_sky():
    for label in ("Inner Sky", "Clouds", "Mesh", "Block", "Cites"):
        assert f">{label}</button>" in INDEX
    assert 'id="ekgAtlasTabs"' in INDEX
    assert 'id="ekgDrawer"' in INDEX
    assert 'id="stateVisualizerContainer"' in INDEX
    assert 'src="/static/inner-sky.html?v={{HUB_UI_ASSET_VERSION}}"' in INDEX
    assert 'id="ekgViewToggle"' in INDEX
    assert 'id="mindAtlas"' in INDEX
    assert 'src="/static/js/mind-atlas.js?v={{HUB_UI_ASSET_VERSION}}"' in INDEX
    assert "Oríon + Juniper" in INDEX
    assert "app.include_router(mind_atlas_router)" in (HUB_ROOT / "scripts" / "main.py").read_text()
    js = (HUB_ROOT / "static" / "js" / "mind-atlas.js").read_text()
    assert "no formation above noise" not in js
    assert atlas.ORDER_LABEL in js
    assert "/api/mind-atlas/windows" in js
    assert "/api/inner-sky/explain" in js
