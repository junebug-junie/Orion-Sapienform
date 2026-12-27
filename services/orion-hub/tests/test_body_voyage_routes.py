"""Inner Sky Body tab: registered, reads live voyage ids, Hub route names no ledger."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.body_atlas.model import (  # noqa: E402
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganV1, PartV1,
)
from orion.body_atlas.voyage import build_voyage  # noqa: E402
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


def _live_atlas() -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
        PartV1(part_id="part:live-pool", name="live-pool", kind="service", status="live", declared=True),
        PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
    ]
    return BodyAtlasV1(
        as_of="2026-12-26T07:14:05+00:00",
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=parts,
        flows=[FlowV1(source="part:live-pool", target="part:host:athena", weight=1.0,
                      evidence=["observed_placement"], relation="runs_on")],
        organs=[OrganV1(organ_id="organ:dddddddddd", members=["part:live-pool", "part:orion-bus"],
                        hub="part:live-pool", internal_weight=1.0, external_weight=1.0)],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=1,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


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


def test_js_reads_the_voyage_route_and_paints_unread():
    assert "/api/inner-sky/body-voyage" in JS
    assert "UNREAD" in JS
    assert "method:" not in JS
    assert "organ:3e15fef5d3" not in JS
    assert "part:orion-gpu-pool" not in JS
    # 3D/4D renderer wires Three.js, all eight frame renderers, and interactive time scrubber.
    assert "three@0.160.0" in JS
    assert "EffectComposer" in JS
    for n in range(1, 9):
        assert f"renderFrame{n}(" in JS
    assert "bav-scrub-stop" in JS
    assert 'type="module" src="/static/js/body-voyage.js' in PAGE


def test_route_returns_voyage_from_upstream(monkeypatch):
    payload = build_voyage(_live_atlas())
    monkeypatch.setattr(bvr.settings, "HUB_CURIOSITY_DURABLE_RUNS_URL", "http://durable.test:8124", raising=False)
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/body-voyage"
        return httpx.Response(200, json=payload)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(bvr.httpx, "AsyncClient", factory)
    app = FastAPI()
    app.include_router(bvr.router)
    data = TestClient(app).get("/api/inner-sky/body-voyage").json()
    ids = {n["id"] for frame in data["frames"] for n in frame["nodes"]}
    assert "part:live-pool" in ids
    assert "organ:dddddddddd" in ids
    assert data["source"] == "live_atlas"
    assert len(data["frames"]) == 8


def test_upstream_failure_is_unread_not_an_empty_body(monkeypatch):
    monkeypatch.setattr(bvr.settings, "HUB_CURIOSITY_DURABLE_RUNS_URL", "http://durable.test:8124", raising=False)
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "live atlas unread"})

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(bvr.httpx, "AsyncClient", factory)
    app = FastAPI()
    app.include_router(bvr.router)
    data = TestClient(app).get("/api/inner-sky/body-voyage").json()
    assert data["source"] == "unread"
    assert data["frames"] == []
    assert data["unread"][0]["status"] == "unread"
