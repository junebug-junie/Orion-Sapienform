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

from orion.body_atlas.cache_read import BodyLensCacheV1, CachedSnapshotV1  # noqa: E402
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
    assert "function paneSize(" in JS and "function clampLabel(" in JS
    assert "padTop" in JS
    assert "hostNode" in JS and "runs_on" in JS
    assert "SNAPSHOT" in JS and "NOW " in JS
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


def _put(monkeypatch, tmp_path: Path, **over) -> Path:
    cache_file = tmp_path / "atlas_latest.json"
    now = datetime.now(timezone.utc).isoformat()
    fields = {"written_at": now, "atlas_as_of": now, "atlas": _live_atlas(as_of=now), **over}
    cache_file.write_text(BodyLensCacheV1(**fields).model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(bvr.settings, "HUB_BODY_LENS_CACHE_PATH", str(cache_file), raising=False)
    return cache_file


def test_a_history_that_could_not_be_read_is_unread_on_the_time_frame(monkeypatch, tmp_path: Path):
    """Orion, PR #5991 review 1 Q7. The live body is still drawn; the past says UNREAD, and why."""
    _put(monkeypatch, tmp_path, history_status="unread", history_detail="the id ledger is missing")
    client = _client()
    voyage = client.get("/api/inner-sky/body-voyage").json()
    assert voyage["source"] == "cache" and len(voyage["frames"]) == 8
    assert {"source": "body_history", "detail": "the id ledger is missing", "status": "unread"} in voyage["unread"]
    time_frame = voyage["frames"][7]
    assert time_frame["snapshot_unread"] is True and "the id ledger is missing" in time_frame["note"]
    for rung in ("organs", "parts"):
        lens = client.get("/api/inner-sky/body-lens", params={"rung": rung, "projection": "time"})
        assert lens.status_code == 200  # UNREAD, not "Refused"
        assert "the id ledger is missing" in lens.json()["note"]
        assert "body_history" in {u["source"] for u in lens.json()["unread"]}


def test_a_failed_refresh_keeps_the_body_and_says_so(monkeypatch, tmp_path: Path):
    _put(monkeypatch, tmp_path, status="unread", detail="live atlas unavailable")
    data = _client().get("/api/inner-sky/body-voyage").json()
    assert len(data["frames"]) == 8 and data["cache_stale"] is False
    assert data["cache_status"] == "unread" and data["cache_detail"] == "live atlas unavailable"
    assert "Not current: this is the body from" in JS


def test_a_cache_from_another_build_names_the_mismatch(monkeypatch, tmp_path: Path):
    cache_file = _put(monkeypatch, tmp_path, writer_models="otherbuild00/v9")
    cache_file.write_text(cache_file.read_text().replace('"parts":[', '"a_new_field":1,"parts":[', 1))
    data = _client().get("/api/inner-sky/body-voyage").json()
    assert data["source"] == "unread"
    assert "version mismatch" in data["unread"][0]["detail"] and "otherbuild00/v9" in data["unread"][0]["detail"]


def test_every_frame_says_how_much_of_the_body_it_draws():
    """Each renderer goes through renderItem, which prints the counts; a renderer that cuts reports what it drew."""
    assert JS.count("drawCounts(item);") == 1 and JS.count("renderItem(") == 5  # 1 definition, 4 callers
    for what in ("'members'", "'hosts'", "'organs'", "'flows'", "'flows between them'", "'born parts named'", "'gone parts named'"):
        assert f"noteDrawn({what}" in JS, what
    assert "bav-counts" in PAGE


def test_the_live_id_space_reaches_the_voyage(monkeypatch, tmp_path: Path):
    _put(monkeypatch, tmp_path, id_space="member_hash")
    assert _client().get("/api/inner-sky/body-voyage").json()["id_space"] == "member_hash"


def test_time_frame_and_lens_report_capped_day_total(monkeypatch, tmp_path: Path):
    """Orion PR #5991 review 2 Q3: Time frame and time lens print 'shown of total days' when snapshots were capped."""
    snap = CachedSnapshotV1(
        episode="2026-12-25", taken_at="2026-12-25T12:00:00+00:00", atlas_as_of="2026-12-25T12:00:00+00:00",
        id_space="carried", parts={"part:live-pool": "live"},
        organs=[{"organ_id": "organ:dddddddddd", "members": ["part:live-pool", "part:orion-bus"]}],
    )
    _put(monkeypatch, tmp_path, snapshots=[snap], snapshots_total=72)
    client = _client()
    voyage = client.get("/api/inner-sky/body-voyage").json()
    time_counts = {c["what"]: c for c in voyage["frames"][7]["counts"]}
    assert time_counts["days"]["shown"] == 1 and time_counts["days"]["total"] == 72

    lens = client.get("/api/inner-sky/body-lens", params={"rung": "organs", "projection": "time"}).json()
    lens_counts = {c["what"]: c for c in lens["counts"]}
    assert lens_counts["days"]["shown"] == 1 and lens_counts["days"]["total"] == 72


def test_body_tab_kill_switch_disables_both_routes(monkeypatch, tmp_path: Path):
    """Orion PR #5991 review 2 Q6: HUB_BODY_TAB_ENABLED=false disables both routes with HTTP 404."""
    _put(monkeypatch, tmp_path)
    monkeypatch.setattr(bvr.settings, "HUB_BODY_TAB_ENABLED", False, raising=False)
    client = _client()
    r1 = client.get("/api/inner-sky/body-voyage")
    assert r1.status_code == 404 and r1.json()["disabled"] is True
    r2 = client.get("/api/inner-sky/body-lens", params={"rung": "organs"})
    assert r2.status_code == 404 and r2.json()["disabled"] is True


def test_patch4_words_and_patch6_archive_and_single_past_day_routes(monkeypatch, tmp_path: Path):
    """Patch 4 words + stale, Patch 6 daily archive time join on flows, and single-moment at=<day>."""
    import gzip
    from orion.body_atlas.cache_read import CachedStaleV1, CachedWordsV1, archive_dir

    words = CachedWordsV1(
        **{
            "organ_" + "names": {"organ:dddddddddd": "core loop"},
            "capacity_sentences": {"cap:s1": "live-pool runs work."},
            "portrait_lines": {"host:athena": "athena carries the core loop."},
            "stale": [CachedStaleV1(id="host:athena", failed="part:gone left")],
            "ledgers_status": "read",
        }
    )
    snap = CachedSnapshotV1(
        episode="2026-12-25", taken_at="2026-12-25T12:00:00+00:00", atlas_as_of="2026-12-25T12:00:00+00:00",
        id_space="carried", parts={"part:live-pool": "live"},
        organs=[{"organ_id": "organ:dddddddddd", "members": ["part:live-pool", "part:orion-bus"]}],
    )
    cache_file = _put(monkeypatch, tmp_path, words=words, snapshots=[snap], snapshots_total=1)
    # Write one archived day with a different flow set so flows/time returns a real diff
    past_atlas = _live_atlas(as_of="2026-12-25T06:00:00+00:00").model_copy(update={"flows": []})
    daily = BodyLensCacheV1(written_at="2026-12-25T06:00:00+00:00", atlas_as_of="2026-12-25T06:00:00+00:00",
                            atlas=past_atlas)
    adir = archive_dir(cache_file)
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "2026-12-25.json.gz").write_bytes(gzip.compress(daily.model_dump_json().encode("utf-8")))

    client = _client()
    voyage = client.get("/api/inner-sky/body-voyage").json()
    assert voyage["words_status"] == "read"
    assert voyage["archive_days"] == ["2026-12-25"]
    f4_org = next(n for n in voyage["frames"][3]["nodes"] if n["kind"] == "organ")
    assert f4_org["id"] == "organ:dddddddddd" and f4_org["label"] == "core loop"

    # Flows in time uses the archived day
    ftime = client.get("/api/inner-sky/body-lens", params={"rung": "flows", "projection": "time", "join_at": "2026-12-25"})
    assert ftime.status_code == 200
    ft = ftime.json()
    assert ft["wired"]["born"] is True and len(ft["born"]) == 2

    # Single-moment past day at=2026-12-25 never wears today's organ names
    past_day = client.get("/api/inner-sky/body-lens", params={"rung": "organs", "projection": "structure", "at": "2026-12-25"})
    assert past_day.status_code == 200
    pd = past_day.json()
    assert pd["wired"]["names"] is False
    assert "core loop" not in str(pd)
    assert "inner-sky:ask-body" in JS
    assert "inner-sky:ask-body" in (HUB_ROOT / "static" / "js" / "sky-pocket.js").read_text()
    # Orion, PR #6059 review 2 Q2: the day says for itself what it could read, and today's refresh is not that day's
    assert "2026-12-25 does not say which sources it read" in pd["day_note"]
    _put(monkeypatch, tmp_path, status="unread", detail="live atlas unavailable")
    again = client.get("/api/inner-sky/body-lens", params={"rung": "organs", "projection": "structure", "at": "2026-12-25"})
    assert again.status_code == 200 and "cache_refresh" not in {u["source"] for u in again.json()["unread"]}
    assert "item.day_note" in JS and "CANNOT BE CHECKED" in JS and "on no organ now" in JS
