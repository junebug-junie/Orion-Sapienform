"""Inner Sky Body tab: cache-only routes, interactive lens endpoint, 36h staleness, no ledger names."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.body_atlas.cache import BodyLensCacheV1, CachedSnapshotV1  # noqa: E402
from orion.body_atlas.model import (  # noqa: E402
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganV1, PartV1,
)
from scripts import body_voyage_routes as bvr  # noqa: E402

PAGE = (HUB_ROOT / "static" / "inner-sky.html").read_text()
ROUTE = (HUB_ROOT / "scripts" / "body_voyage_routes.py").read_text()
MAIN = (HUB_ROOT / "scripts" / "main.py").read_text()
JS = (HUB_ROOT / "static" / "js" / "body-voyage.js").read_text()

# Built from parts so this test file itself never trips the repo-wide ledger grep partition gate.
LEDGER_STEMS = (
    ("organ", "_names.jsonl"), ("organ", "_ids.jsonl"), ("capacit", "ies.jsonl"),
    ("capacity", "_claims.jsonl"), ("portr", "ait.jsonl"), ("reminisc", "ence.jsonl"),
    ("reminiscence", "_body.jsonl"), ("reminiscence", "_gaps.jsonl"),
    ("pr_field", "_notes.jsonl"), ("pr_review", "_briefs.jsonl"),
)
LEDGER_NAMES = tuple(a + b for a, b in LEDGER_STEMS)


def _live_atlas(as_of: str = "2026-12-26T07:14:05+00:00") -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
        PartV1(part_id="part:live-pool", name="live-pool", kind="service", status="live", declared=True),
        PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
    ]
    return BodyAtlasV1(
        as_of=as_of,
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=parts,
        flows=[
            FlowV1(source="part:live-pool", target="part:host:athena", weight=1.0,
                   evidence=["observed_placement"], relation="runs_on"),
            FlowV1(source="part:live-pool", target="part:orion-bus", weight=4.0,
                   evidence=["observed_publish"], relation="signals"),
        ],
        organs=[OrganV1(organ_id="organ:dddddddddd", members=["part:live-pool", "part:orion-bus"],
                        hub="part:live-pool", internal_weight=1.0, external_weight=1.0,
                        name="must-never-leak")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=2,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(bvr.router)
    return TestClient(app)


def test_tab_is_registered_on_inner_sky():
    assert 'id="viewBody"' in PAGE
    assert ">Body<" in PAGE
    assert "body-voyage.js" in PAGE
    assert "body_voyage_router" in MAIN
    assert "app.include_router(body_voyage_router)" in MAIN


def test_hub_route_source_names_no_ledger_file():
    for name in LEDGER_NAMES:
        assert name not in ROUTE
        assert name not in JS
        assert name not in PAGE
    assert "build_atlas" not in ROUTE
    assert "_live_atlas" not in ROUTE


def test_js_wires_voyage_interactive_lens_and_stale_banner():
    assert "/api/inner-sky/body-voyage" in JS
    assert "/api/inner-sky/body-lens" in JS
    assert "UNREAD" in JS
    assert "method:" not in JS
    assert "organ:3e15fef5d3" not in JS
    assert "part:orion-gpu-pool" not in JS
    assert "three@0.160.0" in JS
    assert "EffectComposer" in JS
    for n in range(1, 9):
        assert f"renderFrame{n}(" in JS
    assert "bav-scrub-stop" in JS
    assert "openLens" in JS and "goBack" in JS and "updateStaleBanner" in JS
    assert 'type="module" src="/static/js/body-voyage.js' in PAGE
    for el_id in ("bavBackBtn", "bavLensBtn", "bavLensBar", "bavStaleBanner"):
        assert f'id="{el_id}"' in PAGE


def test_voyage_and_lens_routes_read_only_cache_and_flag_staleness(monkeypatch, tmp_path: Path):
    cache_file = tmp_path / "body_lens" / "atlas_latest.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    old_as_of = (datetime.now(timezone.utc) - timedelta(hours=40)).isoformat()
    atlas = _live_atlas(as_of=old_as_of)
    # Strip names the same way write_cache does; Hub tests never import ledger modules.
    clean_atlas = atlas.model_copy(update={
        "organs": [o.model_copy(update={"name": None, "named_by": None}) for o in atlas.organs],
    })
    cache_obj = BodyLensCacheV1(
        written_at=old_as_of,
        status="ok",
        atlas_as_of=old_as_of,
        id_space="carried",
        atlas=clean_atlas,
        snapshots=[
            CachedSnapshotV1(
                episode="2026-11-10", taken_at="2026-11-10T12:00:00+00:00", atlas_as_of="2026-11-10T12:00:00+00:00",
                id_space="member_hash", parts={"part:live-pool": "live"},
                organs=[{"organ_id": "organ:0000000001", "members": ["part:live-pool", "part:orion-bus"]}],
            ),
            CachedSnapshotV1(
                episode="2026-12-25", taken_at="2026-12-25T12:00:00+00:00", atlas_as_of="2026-12-25T12:00:00+00:00",
                id_space="carried", parts={"part:live-pool": "live"},
                organs=[{"organ_id": "organ:dddddddddd", "members": ["part:live-pool", "part:orion-bus"]}],
            ),
        ],
    )
    cache_file.write_text(cache_obj.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(bvr.settings, "HUB_BODY_LENS_CACHE_PATH", str(cache_file), raising=False)

    client = _client()
    data = client.get("/api/inner-sky/body-voyage").json()
    assert data["source"] == "cache"
    assert data["cache_stale"] is True
    assert data["cache_age_hours"] >= 39.0
    assert len(data["frames"]) == 8
    assert "must-never-leak" not in str(data)
    assert "secret-new" not in str(data)

    # Interactive lens query for one focused organ
    lens = client.get("/api/inner-sky/body-lens", params={
        "rung": "organs", "projection": "structure", "focus_id": "organ:dddddddddd",
    })
    assert lens.status_code == 200
    lj = lens.json()
    assert lj["schema_version"] == "body_lens.v1"
    assert lj["cache_stale"] is True
    assert "organ:dddddddddd" in {n["id"] for n in lj["nodes"]}

    # Refused pair returns HTTP 400
    bad = client.get("/api/inner-sky/body-lens", params={"rung": "portrait", "projection": "vsm"})
    assert bad.status_code == 400
    assert "vsm on rung portrait" in bad.json()["detail"]

    # Mixed id_space time join (pre-cutover member_hash vs carried now) returns HTTP 400 naming both dates
    mixed = client.get("/api/inner-sky/body-lens", params={
        "rung": "organs", "projection": "time", "focus_id": "organ:dddddddddd", "join_at": "2026-11-10",
    })
    assert mixed.status_code == 400
    assert "mixed id_space" in mixed.json()["detail"]
    assert "2026-11-10" in mixed.json()["detail"]


def test_missing_cache_is_unread_not_an_empty_body(monkeypatch, tmp_path: Path):
    missing = tmp_path / "body_lens" / "does_not_exist.json"
    monkeypatch.setattr(bvr.settings, "HUB_BODY_LENS_CACHE_PATH", str(missing), raising=False)

    client = _client()
    data = client.get("/api/inner-sky/body-voyage").json()
    assert data["source"] == "unread"
    assert data["frames"] == []
    assert data["unread"][0]["status"] == "unread"

    lens = client.get("/api/inner-sky/body-lens", params={"rung": "organs"})
    assert lens.status_code == 503
    assert lens.json()["source"] == "unread"
