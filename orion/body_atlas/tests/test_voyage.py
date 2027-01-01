"""Voyage frames take ids from the atlas. They do not invent labels."""
from __future__ import annotations

from orion.body_atlas.capacities import read_capacities
from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganFlowV1, OrganV1, PartV1,
    SourceReadV1,
)
from orion.body_atlas.voyage import build_voyage, flow_id, portrait_id


def _part(name: str, kind: str, status: str = "live") -> PartV1:
    return PartV1(part_id=f"part:{name}", name=name, kind=kind, status=status, declared=True)


def _atlas(*, holder: str = "orion-gpu-pool", organ_id: str = "organ:aaaaaaaaaa",
           member_hash: str = "bbbbbbbbbb", unread: bool = True) -> BodyAtlasV1:
    parts = [
        _part("host:athena", "host", "live"),
        _part("host:circe", "host", "live"),
        _part("host:pan-1", "host", "declared_only"),
        _part(holder, "service", "live"),
        _part("orion-hub", "service", "live"),
        _part("orion-bus", "service", "live"),
        _part("camera:cam0", "sensor", "live"),
        _part("atlas-worker-2", "service", "dormant"),
        _part("smoke-probe", "service", "transient"),
        _part("pg:gpu_pool_events", "store", "live"),
    ]
    members = [f"part:{holder}", "part:orion-hub", "part:orion-bus", "part:atlas-worker-2",
               "part:smoke-probe", "part:pg:gpu_pool_events"]
    reads = [SourceReadV1(name="live:chroma", origin="live", status="unread", detail="refused")] if unread else []
    return BodyAtlasV1(
        as_of="2026-12-26T06:05:37+00:00",
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True, reads=reads),
        parts=parts,
        flows=[
            FlowV1(source=f"part:{holder}", target="part:host:athena", weight=1.0,
                   evidence=["observed_placement"], relation="runs_on"),
            FlowV1(source="part:orion-hub", target=f"part:{holder}", weight=15.6,
                   evidence=["observed_publish"], relation="signals"),
            FlowV1(source=f"part:{holder}", target="part:pg:gpu_pool_events", weight=2.0,
                   evidence=["declared_route"], relation="writes"),
        ],
        organs=[OrganV1(organ_id=organ_id, member_hash=member_hash, members=members,
                        hub=f"part:{holder}", internal_weight=1.0, external_weight=0.2,
                        name="should-not-appear")],
        organ_flows=[OrganFlowV1(source=organ_id, target=organ_id, weight=1.0)],
        stats=AtlasStatsV1(parts_total=len(parts), parts_in_organs=len(members), hosts=3,
                           transient_parts=1, flows=3, organs=1, singleton_organs=0,
                           modularity=0.35, largest_organ_share=1.0),
    )


def test_eight_frames_in_voyage_order():
    voyage = build_voyage(_atlas())
    assert [f["n"] for f in voyage["frames"]] == list(range(1, 9))
    assert [(f["rung"], f["projection"]) for f in voyage["frames"]] == [
        ("portrait", "placement"),
        ("capacities", "vsm"),
        ("parts", "placement"),
        ("organs", "structure"),
        ("parts", "status"),
        ("flows", "structure"),
        ("organs", "placement"),
        ("organs", "time"),
    ]


def test_labels_are_live_ids_not_invented_names():
    atlas = _atlas(organ_id="organ:cccccccccc", member_hash="dddddddddd")
    voyage = build_voyage(atlas)
    blob = str(voyage)
    assert "should-not-appear" not in blob
    assert "inference" not in blob
    ids = {n["id"] for f in voyage["frames"] for n in f["nodes"]}
    atlas_ids = {p.part_id for p in atlas.parts} | {o.organ_id for o in atlas.organs}
    atlas_ids |= {portrait_id(p) for p in atlas.parts if p.kind == "host"}
    atlas_ids |= {"whole", "cap:s1", "cap:s2", "cap:s3", "cap:s4", "cap:s5", "cap:metabolism"}
    extra = ids - atlas_ids
    assert extra == set(), extra
    for frame in voyage["frames"]:
        for node in frame["nodes"]:
            assert node["label"] == node["id"]


def test_carried_organ_id_is_kept_when_it_differs_from_member_hash():
    voyage = build_voyage(_atlas(organ_id="organ:eeeeeeeeee", member_hash="ffffffffffff"))
    organ_nodes = [n for f in voyage["frames"] for n in f["nodes"] if n["kind"] == "organ"]
    assert organ_nodes
    assert all(n["id"] == "organ:eeeeeeeeee" for n in organ_nodes)
    assert voyage["focus"]["organ"] == "organ:eeeeeeeeee"


def test_hosts_never_sit_inside_organs():
    voyage = build_voyage(_atlas())
    organ_frame = voyage["frames"][3]
    members = [n["id"] for n in organ_frame["nodes"] if n["kind"] != "host" and n["kind"] != "organ"]
    assert all(not mid.startswith("part:host:") and not mid.startswith("host:") for mid in members)
    hosts = [n for n in organ_frame["nodes"] if n["kind"] == "host"]
    assert hosts
    assert all(n["facts"].get("not_a_member") for n in hosts)
    member_frame = voyage["frames"][4]
    assert all(n["kind"] != "host" for n in member_frame["nodes"])


def test_unread_is_listed_not_dropped():
    voyage = build_voyage(_atlas(unread=True))
    assert voyage["unread"] == [{"source": "live:chroma", "detail": "refused", "status": "unread"}]
    assert voyage["frames"][5]["unread"][0]["source"] == "live:chroma"


def test_transient_members_stay_off_the_default_members_lens():
    voyage = build_voyage(_atlas())
    ids = [n["id"] for n in voyage["frames"][4]["nodes"]]
    assert "part:smoke-probe" not in ids
    assert "part:orion-gpu-pool" in ids


def test_focus_follows_the_live_s2_holder_not_a_frozen_id():
    voyage = build_voyage(_atlas(holder="orion-gpu-pool"))
    reading = read_capacities(_atlas(holder="orion-gpu-pool"))
    # The fixture may or may not satisfy R-matchmaker. The voyage must still
    # pick a holder from this atlas, never from a hardcoded organ id.
    assert voyage["focus"]["organ"] in (None, "organ:aaaaaaaaaa")
    if voyage["focus"]["holder"]:
        assert voyage["focus"]["holder"].startswith("part:")
        assert voyage["focus"]["holder"] in {p.part_id for p in _atlas().parts}
    other = build_voyage(_atlas(holder="other-pool", organ_id="organ:1212121212"))
    if other["focus"]["holder"]:
        assert other["focus"]["holder"] != "part:orion-gpu-pool" or other["focus"]["holder"] == "part:other-pool"
    assert "organ:3e15fef5d3" not in str(voyage)
    assert reading.atlas_as_of == "2026-12-26T06:05:37+00:00"


def test_flow_ids_are_stable_triples():
    voyage = build_voyage(_atlas())
    edges = voyage["frames"][5]["edges"]
    assert edges
    for edge in edges:
        assert edge["id"] == flow_id(edge["source"], edge["target"], edge["relation"])


def test_time_join_reports_born_and_gone_by_carried_id():
    atlas = _atlas()
    snap = {
        "taken_at": "2026-12-25T12:00:32Z",
        "organs": [{"organ_id": "organ:aaaaaaaaaa", "name": "ledger-name",
                    "members": ["part:orion-gpu-pool", "part:orion-bus", "part:gone-part"]}],
        "parts": {"part:orion-gpu-pool": "live"},
    }
    voyage = build_voyage(atlas, snapshot=snap)
    time_frame = voyage["frames"][7]
    assert "ledger-name" not in str(time_frame)
    assert "part:gone-part" in time_frame["gone"]
    assert time_frame["snapshot_unread"] is False
    empty = build_voyage(atlas, snapshot=None)
    assert empty["frames"][7]["snapshot_unread"] is True
    assert "UNREAD" in empty["frames"][7]["note"]


def test_capacity_cites_parts_never_an_organ():
    voyage = build_voyage(_atlas())
    for node in voyage["frames"][1]["nodes"]:
        if node["kind"] == "capacity":
            assert all(not c.startswith("organ:") for c in node["cites"])


def test_frame5_carries_intra_organ_edges_and_frame8_carries_multi_day_timeline():
    atlas = _atlas()
    snaps = [
        {
            "taken_at": "2026-12-24T12:00:32Z",
            "organs": [{"organ_id": "organ:aaaaaaaaaa", "name": "secret-day1",
                        "members": ["part:orion-gpu-pool", "part:orion-bus"]}],
            "parts": {"part:orion-gpu-pool": "live"},
        },
        {
            "taken_at": "2026-12-25T12:00:32Z",
            "organs": [{"organ_id": "organ:aaaaaaaaaa", "name": "secret-day2",
                        "members": ["part:orion-gpu-pool", "part:orion-bus", "part:orion-hub"]}],
            "parts": {"part:orion-gpu-pool": "live"},
        },
    ]
    voyage = build_voyage(atlas, snapshots=snaps)
    # Frame 5 carries real intra-organ flow edges (e.g. orion-hub -> orion-gpu-pool)
    f5_edges = voyage["frames"][4]["edges"]
    assert any(e["source"] == "part:orion-hub" and e["target"] == "part:orion-gpu-pool" for e in f5_edges)
    # Frame 8 carries multi-day timeline with names stripped
    f8 = voyage["frames"][7]
    assert "secret-day1" not in str(f8)
    assert "secret-day2" not in str(f8)
    assert [t["date"] for t in f8["timeline"]] == ["2026-12-24", "2026-12-25"]
    assert "part:orion-hub" in f8["timeline"][0]["born"]
    assert "part:orion-hub" not in f8["timeline"][1]["born"]


def test_frame5_picks_connected_members_on_an_88_member_organ_and_frame8_reports_capped_days():
    """Orion PR #5991 review 2 Q3 & Q4: an 88-member organ must draw connected wiring, and Time prints capped days."""
    # 80 alphabetically early isolated parts + hub + 7 strongly wired late-alphabet parts.
    parts = [_part("host:athena", "host", "live")]
    members = []
    for i in range(80):
        name = f"a-leaf-{i:02d}"
        parts.append(_part(name, "service", "live"))
        members.append(f"part:{name}")
    wired = ["z-hub", "z-w1", "z-w2", "z-w3", "z-w4", "z-w5", "z-w6", "z-dim-wired"]
    for idx, name in enumerate(wired):
        parts.append(_part(name, "service", "dormant" if idx == 7 else "live"))
        members.append(f"part:{name}")
    flows = [
        FlowV1(source="part:z-hub", target="part:host:athena", weight=1.0,
               evidence=["observed_placement"], relation="runs_on"),
        FlowV1(source="part:z-hub", target="part:z-w1", weight=12.0, evidence=["observed_publish"], relation="signals"),
        FlowV1(source="part:z-w1", target="part:z-w2", weight=10.0, evidence=["observed_publish"], relation="signals"),
        FlowV1(source="part:z-w2", target="part:z-w3", weight=9.0, evidence=["observed_publish"], relation="signals"),
        FlowV1(source="part:z-w3", target="part:z-w4", weight=8.0, evidence=["observed_publish"], relation="signals"),
        FlowV1(source="part:z-hub", target="part:z-dim-wired", weight=7.0, evidence=["observed_publish"], relation="signals"),
    ]
    atlas = BodyAtlasV1(
        as_of="2026-12-26T06:05:37+00:00",
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=parts,
        flows=flows,
        organs=[OrganV1(organ_id="organ:8888888888", member_hash="organ:0000000000", members=members,
                        hub="part:z-hub", internal_weight=46.0, external_weight=0.0)],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=len(parts), parts_in_organs=len(members), hosts=1,
                           transient_parts=0, flows=len(flows), organs=1, singleton_organs=0,
                           modularity=0.5, largest_organ_share=1.0),
    )
    snap = {
        "taken_at": "2026-12-25T12:00:32Z",
        "organs": [{"organ_id": "organ:8888888888", "members": members}],
        "parts": {"part:z-hub": "live"},
    }
    voyage = build_voyage(atlas, snapshots=[snap], snapshots_total=72)
    f5 = voyage["frames"][4]
    f5_ids = {n["id"] for n in f5["nodes"]}
    assert {"part:z-hub", "part:z-w1", "part:z-w2", "part:z-w3", "part:z-w4", "part:z-dim-wired"} <= f5_ids
    assert len(f5["edges"]) >= 5
    f8_counts = {c["what"]: c for c in voyage["frames"][7]["counts"]}
    assert f8_counts["days"]["shown"] == 1 and f8_counts["days"]["total"] == 72


def test_holder_frame_includes_host_block_when_placement_is_known():
    """JPG frame 3: the holding part sits on a host plinth with a runs_on edge."""
    frame = build_voyage(_atlas())["frames"][2]
    ids = {n["id"] for n in frame["nodes"]}
    assert "part:orion-gpu-pool" in ids
    assert "part:host:athena" in ids
    assert any(e["relation"] == "runs_on" and e["source"] == "part:orion-gpu-pool"
               and e["target"] == "part:host:athena" for e in frame["edges"])
    host = next(n for n in frame["nodes"] if n["kind"] == "host")
    assert host["facts"]["host_id"] == "host:athena"


def test_holder_frame_does_not_invent_a_host_when_placement_is_unread():
    atlas = _atlas()
    blind = atlas.model_copy(update={"flows": [f for f in atlas.flows if f.relation != "runs_on"]})
    frame = build_voyage(blind)["frames"][2]
    assert [n["id"] for n in frame["nodes"]] == ["part:orion-gpu-pool"]
    assert frame["edges"] == []


def test_time_frame_carries_snapshot_and_now_moments():
    snap = {
        "taken_at": "2026-12-25T12:00:32Z",
        "organs": [{"organ_id": "organ:aaaaaaaaaa", "members": ["part:orion-gpu-pool", "part:orion-hub"]}],
        "parts": {"part:orion-gpu-pool": "live", "part:orion-hub": "live"},
    }
    frame = build_voyage(_atlas(), snapshot=snap, snapshots=[snap])["frames"][7]
    assert frame["rung"] == "organs" and frame["projection"] == "time"
    assert frame["join_at"]
    assert any(n["kind"] == "organ" for n in frame["nodes"])


def test_frame4_draws_declared_hosts_when_no_host_is_live():
    """When docker ps is UNREAD so no host reads as live, Frame 4 still draws declared hosts instead of 0 of N."""
    atlas = _atlas()
    dim_parts = [p.model_copy(update={"status": "declared_only"}) if p.kind == "host" else p for p in atlas.parts]
    voyage = build_voyage(atlas.model_copy(update={"parts": dim_parts}))
    f4 = voyage["frames"][3]
    host_nodes = [n for n in f4["nodes"] if n["kind"] == "host"]
    assert len(host_nodes) == 3
    assert all(n["status"] == "declared_only" for n in host_nodes)
    counts = {c["what"]: c for c in f4["counts"]}
    assert counts["hosts"]["shown"] == 3 and "declared hosts" in counts["hosts"]["picked_by"]


def test_frame_4_says_declared_not_observed_when_no_host_read_live():
    """Orion, PR #6059 review 1 Q9: a missing reader must not look like quiet machines."""
    atlas = _atlas()
    seen = build_voyage(atlas)["frames"][3]
    assert seen["hosts_observed"] is True and "not observed" not in seen["note"]
    blind = atlas.model_copy(update={"parts": [
        p.model_copy(update={"status": "declared_only"}) if p.kind == "host" else p for p in atlas.parts]})
    frame = build_voyage(blind)["frames"][3]
    assert frame["hosts_observed"] is False and "declared, not observed" in frame["note"]


def test_a_frame_without_words_is_not_marked_as_wired():
    from orion.body_atlas.cache_read import CachedWordsV1

    frames = build_voyage(_atlas(), words=CachedWordsV1(ledgers_status="read"))["frames"]
    assert not any(f["wired_words"] for f in frames)
