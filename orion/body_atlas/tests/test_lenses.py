"""Lens JSON: ids from the source atlas, refused pairs, unread kept, hosts never in organs."""
from __future__ import annotations

import pytest

from orion.body_atlas.capacities import read_capacities
from orion.body_atlas.lenses import LensError, LensSpecV1, build_lens, flow_id
from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganFlowV1, OrganV1, PartV1, SourceReadV1,
)
from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1
from orion.body_atlas.voyage import build_voyage


def _atlas(*, s2_part: str = "gpu-pool", organ_id: str = "organ:aaaaaaaaaa") -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True,
               facts={"services_observed": "12"}),
        PartV1(part_id="part:host:circe", name="host:circe", kind="host", status="live", declared=True),
        PartV1(part_id="part:host:pan-1", name="host:pan-1", kind="host", status="declared_only", declared=True),
        PartV1(part_id=f"part:{s2_part}", name=s2_part, kind="service", status="live", declared=True),
        PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
        PartV1(part_id="part:worker-a", name="worker-a", kind="service", status="live", declared=True),
        PartV1(part_id="part:worker-b", name="worker-b", kind="service", status="dormant", declared=True),
        PartV1(part_id="part:camera:cam0", name="camera:cam0", kind="sensor", status="live", declared=True),
        PartV1(part_id="part:http:openai", name="http:openai", kind="endpoint", status="live", declared=True),
        PartV1(part_id="part:smoke:probe", name="smoke:probe", kind="endpoint", status="transient", declared=False),
        PartV1(part_id="part:r0", name="r0", kind="service", status="live", declared=True),
        PartV1(part_id="part:r1", name="r1", kind="service", status="live", declared=True),
        PartV1(part_id="part:r2", name="r2", kind="service", status="live", declared=True),
        PartV1(part_id="part:r3", name="r3", kind="service", status="live", declared=True),
        PartV1(part_id="part:r4", name="r4", kind="service", status="live", declared=True),
        PartV1(part_id="part:r5", name="r5", kind="service", status="live", declared=True),
    ]
    flows = [
        FlowV1(source=f"part:{s2_part}", target="part:host:athena", weight=1.0,
               evidence=["observed_placement"], relation="runs_on"),
        FlowV1(source="part:orion-bus", target=f"part:{s2_part}", weight=15.6,
               evidence=["observed_publish"], relation="signals", channels=["lease:request"]),
        FlowV1(source=f"part:{s2_part}", target="part:orion-bus", weight=2.0,
               evidence=["observed_publish"], relation="signals", channels=["lease:reply"]),
    ]
    for i in range(6):
        flows.append(FlowV1(source=f"part:r{i}", target=f"part:{s2_part}", weight=1.0,
                            evidence=["observed_publish"], relation="signals", channels=["lease:request"]))
        if i < 2:
            flows.append(FlowV1(source=f"part:{s2_part}", target=f"part:r{i}", weight=1.0,
                                evidence=["observed_publish"], relation="signals", channels=["lease:reply"]))
    for w in ("worker-a", "worker-b"):
        flows.append(FlowV1(source=f"part:{w}", target=f"part:{s2_part}", weight=1.0,
                            evidence=["observed_publish"], relation="signals", channels=["worker:announce"]))
    members = [f"part:{s2_part}", "part:orion-bus", "part:worker-a", "part:worker-b",
               "part:r0", "part:r1", "part:r2"]
    return BodyAtlasV1(
        as_of="2026-12-26T07:14:05+00:00",
        sources=AtlasSourcesV1(
            catalog_path="x", catalog_channels=1, live=True,
            reads=[
                SourceReadV1(name="live:chroma", origin="live", status="unread", detail="timeout"),
                SourceReadV1(name="live:redis", origin="live", status="unread", detail="refused"),
                SourceReadV1(name="catalog", origin="declared", status="read"),
            ],
        ),
        parts=parts,
        flows=flows,
        organs=[OrganV1(organ_id=organ_id, member_hash="organ:bbbbbbbbbb", members=members,
                        hub=f"part:{s2_part}", placement={"athena": 5},
                        internal_weight=1.0, external_weight=1.0)],
        organ_flows=[OrganFlowV1(source=organ_id, target=organ_id, weight=1.0)],
        stats=AtlasStatsV1(parts_total=len(parts), parts_in_organs=len(members), hosts=3,
                           transient_parts=1, flows=len(flows), organs=1, singleton_organs=0,
                           modularity=0.4, largest_organ_share=1.0),
    )


def test_unknown_rung_and_vsm_on_portrait_and_time_without_join_are_refused():
    atlas = _atlas()
    with pytest.raises(LensError, match="unknown rung"):
        build_lens(atlas, LensSpecV1.model_construct(rung="nope", projection="structure"))
    with pytest.raises(LensError, match="vsm on rung portrait"):
        build_lens(atlas, LensSpecV1(rung="portrait", projection="vsm"))
    with pytest.raises(LensError, match="time without join_at"):
        build_lens(atlas, LensSpecV1(rung="organs", projection="time"))


def test_every_node_id_comes_from_the_atlas_or_capacity_ids():
    atlas = _atlas()
    reading = read_capacities(atlas)
    allowed = {p.part_id for p in atlas.parts} | {o.organ_id for o in atlas.organs} | {
        "whole", "host:athena", "host:circe", "host:pan-1",
        "cap:s1", "cap:s2", "cap:s3", "cap:s4", "cap:s5", "cap:metabolism",
    }
    for spec in (
        LensSpecV1(rung="portrait", projection="placement"),
        LensSpecV1(rung="capacities", projection="vsm", focus_id="cap:s2"),
        LensSpecV1(rung="parts", projection="placement", focus_id="part:gpu-pool"),
        LensSpecV1(rung="organs", projection="structure", focus_id="organ:aaaaaaaaaa"),
        LensSpecV1(rung="flows", projection="structure", focus_id="part:gpu-pool"),
    ):
        lens = build_lens(atlas, spec, capacities=reading)
        for node in lens.nodes:
            assert node.id in allowed, node.id
            assert node.label == node.id
            for cite in node.cites:
                assert cite in allowed or cite.startswith("part:"), cite


def test_live_ids_are_not_invented_labels():
    atlas = _atlas(s2_part="orion-gpu-pool", organ_id="organ:3e15fef5d3")
    voyage = build_voyage(atlas)
    ids = {n["id"] for frame in voyage["frames"] for n in frame["nodes"]}
    assert "part:orion-gpu-pool" in ids
    assert "organ:3e15fef5d3" in ids
    assert "host:athena" in ids
    assert "Invented Hub" not in ids
    assert voyage["holder_part"] in (None, "part:orion-gpu-pool") or voyage["holder_part"].startswith("part:")
    # A different live holder must change the voyage: ids follow the atlas, not a frozen storyboard.
    other = build_voyage(_atlas(s2_part="other-pool", organ_id="organ:cccccccccc"))
    other_ids = {n["id"] for frame in other["frames"] for n in frame["nodes"]}
    assert "part:other-pool" in other_ids
    assert "organ:cccccccccc" in other_ids
    assert "part:orion-gpu-pool" not in other_ids


def test_unread_sources_stay_unread_and_are_not_dropped():
    lens = build_lens(_atlas(), LensSpecV1(rung="portrait", projection="placement"))
    names = {u.source for u in lens.unread}
    assert names == {"live:chroma", "live:redis"}


def test_hosts_never_sit_inside_organs():
    voyage = build_voyage(_atlas())
    organ_frame = voyage["frames"][3]
    members = [n["id"] for n in organ_frame["nodes"] if n["kind"] not in ("host", "organ")]
    assert all(not mid.startswith("part:host:") for mid in members)
    host_nodes = [n for n in organ_frame["nodes"] if n["kind"] == "host"]
    assert host_nodes
    assert all(n["id"].startswith("host:") for n in host_nodes)


def test_transient_parts_stay_out_of_the_default_parts_lens():
    lens = build_lens(_atlas(), LensSpecV1(rung="parts", projection="structure"))
    assert "part:smoke:probe" not in {n.id for n in lens.nodes}
    focused = build_lens(_atlas(), LensSpecV1(rung="parts", projection="placement", focus_id="part:smoke:probe"))
    assert "part:smoke:probe" in {n.id for n in focused.nodes}


def test_flow_ids_are_stable_and_a_duplicate_triple_fails():
    atlas = _atlas()
    lens = build_lens(atlas, LensSpecV1(rung="flows", projection="structure", focus_id="part:gpu-pool"))
    assert flow_id("part:orion-bus", "part:gpu-pool", "signals") in {e.id for e in lens.edges}
    atlas.flows.append(atlas.flows[1].model_copy())
    with pytest.raises(LensError, match="duplicate flow"):
        build_lens(atlas, LensSpecV1(rung="flows", projection="structure", focus_id="part:gpu-pool"))


def test_time_join_reports_born_and_gone_members():
    atlas = _atlas()
    past = BodySnapshotV1(
        episode="e1", taken_at="2026-12-25T12:00:32+00:00", atlas_as_of="2026-12-25T12:00:32+00:00",
        parts={"part:gpu-pool": "live", "part:orion-bus": "live", "part:old-only": "live"},
        organs=[OrganSnapV1(organ_id="organ:aaaaaaaaaa", name="secret name",
                            members=["part:gpu-pool", "part:orion-bus", "part:old-only"])],
    )
    lens = build_lens(
        atlas, LensSpecV1(rung="organs", projection="time", focus_id="organ:aaaaaaaaaa",
                          join_at=past.taken_at),
        past=past,
    )
    assert "part:old-only" in lens.gone
    assert "secret name" not in lens.model_dump_json()
    assert lens.wired["born"] is True and lens.wired["gone"] is True


def test_same_atlas_same_spec_same_bytes():
    atlas = _atlas()
    spec = LensSpecV1(rung="portrait", projection="placement")
    a = build_lens(atlas, spec).model_dump_json()
    b = build_lens(atlas, spec).model_dump_json()
    assert a == b


def test_voyage_has_eight_frames_in_storyboard_order():
    voyage = build_voyage(_atlas())
    assert [f["title"] for f in voyage["frames"]] == [
        "Portrait", "Capacity", "Holder", "Organ", "Members", "Flows", "Placement", "Time",
    ]
    assert voyage["frames"][0]["rung"] == "portrait"
    assert voyage["frames"][1]["projection"] == "vsm"
    assert voyage["frames"][7]["projection"] == "time"


def test_moment_id_space_uses_ledger_as_of_that_moment_and_refuses_mixed_join():
    from orion.body_atlas.lenses import moment_id_space
    from orion.body_atlas.organ_ids import OrganIdV1

    atlas = _atlas(organ_id="organ:11040dada2")
    members = atlas.organs[0].members
    records = [
        OrganIdV1(organ_id="organ:d31dd0433c", member_hash="organ:0000000001", members=sorted(members),
                  as_of="2026-11-25T12:00:00+00:00"),
        OrganIdV1(organ_id="organ:11040dada2", member_hash="organ:0000000002", members=sorted(members),
                  as_of="2026-12-20T12:00:00+00:00"),
    ]
    pre_cutover = BodySnapshotV1(
        episode="2026-11-10", taken_at="2026-11-10T12:00:00+00:00", atlas_as_of="2026-11-10T12:00:00+00:00",
        parts={}, organs=[OrganSnapV1(organ_id="organ:0000000001", members=members)],
    )
    dec18 = BodySnapshotV1(
        episode="2026-12-18", taken_at="2026-12-18T12:00:00+00:00", atlas_as_of="2026-12-18T12:00:00+00:00",
        parts={}, organs=[OrganSnapV1(organ_id="organ:d31dd0433c", name="secret", members=members)],
    )
    assert moment_id_space(pre_cutover, records) == "member_hash"
    assert moment_id_space(dec18, records) == "carried"

    with pytest.raises(LensError, match="mixed id_space"):
        build_lens(
            atlas,
            LensSpecV1(rung="organs", projection="time", focus_id="organ:11040dada2", join_at=pre_cutover.taken_at),
            past=pre_cutover, id_space="carried", organ_id_records=records,
        )

    # Both carried, organ id changed -> labeled inferred match (Jaccard >= 0.5), names stripped
    lens = build_lens(
        atlas,
        LensSpecV1(rung="organs", projection="time", focus_id="organ:11040dada2", join_at=dec18.taken_at),
        past=dec18, id_space="carried", organ_id_records=records,
    )
    assert "secret" not in lens.model_dump_json()
    assert len(lens.inferred_matches) == 1
    assert lens.inferred_matches[0].past_id == "organ:d31dd0433c"
    assert lens.inferred_matches[0].now_id == "organ:11040dada2"
    assert lens.inferred_matches[0].jaccard == 1.0


def test_flows_rung_in_time_reports_no_history_yet():
    lens = build_lens(
        _atlas(),
        LensSpecV1(rung="flows", projection="time", join_at="2026-12-25T12:00:00Z"),
    )
    assert "no history yet" in lens.note
    assert lens.nodes == [] and lens.edges == []


def test_a_cut_frame_says_how_much_it_shows_and_who_picked_it():
    """Orion, PR #5991 review 1 Q1: 24 of 1,171 flows must not look like all of them."""
    from orion.body_atlas import lenses as L

    atlas = _atlas()
    many = [PartV1(part_id=f"part:m{i:03}", name=f"m{i:03}", kind="service", status="live", declared=True) for i in range(88)]
    atlas.parts.extend(many)
    atlas.organs[0].members = [p.part_id for p in many]
    atlas.organs[0].hub = many[0].part_id
    atlas.flows.extend(FlowV1(source=p.part_id, target="part:orion-bus", weight=float(i), evidence=["observed_publish"])
                       for i, p in enumerate(many))

    def counts(**spec):
        lens = build_lens(atlas, LensSpecV1(**spec), capacities=read_capacities(atlas))
        return {c.what: (c.shown, c.total, c.picked_by) for c in lens.counts}, lens

    flows, lens = counts(rung="flows", projection="structure")
    assert flows["flows"] == (L.MAX_FLOW_EDGES, len(atlas.flows), "highest weight") and len(lens.edges) == L.MAX_FLOW_EDGES
    assert min(e.weight for e in lens.edges) == 64.0  # weights run 0..87: the 24 heaviest
    organ, _ = counts(rung="organs", projection="structure", focus_id="organ:aaaaaaaaaa")
    assert organ["members"][:2] == (L.MAX_MEMBER_NODES, 88) and "strongest first" in organ["members"][2]
    members, _ = counts(rung="parts", projection="status", focus_id="organ:aaaaaaaaaa")
    assert members["members"][:2] == (L.MAX_MEMBER_NODES, 88)
    for rung, projection in (("portrait", "placement"), ("capacities", "vsm"), ("organs", "placement"), ("parts", "structure")):
        assert counts(rung=rung, projection=projection)[0], rung  # every frame says it
    voyage = build_voyage(atlas)
    assert all("counts" in f for f in voyage["frames"][:7])
    assert voyage["frames"][0]["counts"] == [{"what": "hosts", "shown": 3, "total": 3, "picked_by": ""}]


def test_a_focus_that_matches_nothing_is_not_called_in_focus():
    def organs(focus):
        lens = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure", focus_id=focus))
        return next(c for c in lens.counts if c.what == "organs").picked_by

    assert organs("organ:aaaaaaaaaa") == "in focus"
    assert organs("organ:ffffffffff") == "organs of two or more parts"
    assert organs("part:no-such-part") == "organs of two or more parts"


def test_the_organ_frames_name_the_part_they_moved_up():
    lens = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure", focus_id="part:r2"))
    members = next(c for c in lens.counts if c.what == "members")
    assert members.picked_by.startswith("hub, then the focused part, then strongest first")
    hub = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure", focus_id="part:gpu-pool"))
    assert "focused part" not in next(c for c in hub.counts if c.what == "members").picked_by


def test_the_time_lens_counts_every_member_it_draws():
    """Members past the cap are still drawn when they are newly born, so the count is taken after them."""
    atlas = _atlas()
    extra = [PartV1(part_id=f"part:x{i:02d}", name=f"x{i:02d}", kind="service", status="live", declared=True) for i in range(60)]
    organ = atlas.organs[0]
    atlas = atlas.model_copy(update={
        "parts": [*atlas.parts, *extra],
        "organs": [organ.model_copy(update={"members": [*organ.members, *(p.part_id for p in extra)]})],
    })
    members = atlas.organs[0].members
    past = BodySnapshotV1(
        episode="2026-12-25", taken_at="2026-12-25T06:00:00+00:00", atlas_as_of="2026-12-25T06:00:00+00:00", parts={},
        organs=[OrganSnapV1(organ_id=organ.organ_id, members=members[:-5])],
    )
    lens = build_lens(atlas, LensSpecV1(rung="organs", projection="time", join_at="2026-12-25"), past=past)
    count = next(c for c in lens.counts if c.what == "members")
    drawn = [n for n in lens.nodes if n.id in set(members)]
    assert count.total == len(members) and count.shown == len(drawn) == 36 + 5


def test_the_time_frame_refuses_a_day_from_another_id_space_whichever_side_it_is_on():
    def day(date, space):
        return {"taken_at": f"{date}T06:00:00+00:00", "id_space": space,
                "organs": [{"organ_id": "organ:aaaaaaaaaa", "members": ["part:gpu-pool", "part:gone"]}]}

    days = [day("2026-12-24", "member_hash"), day("2026-12-25", "carried")]
    carried = build_voyage(_atlas(), snapshots=days, id_space="carried")
    hashed = build_voyage(_atlas(), snapshots=days, id_space="member_hash")
    assert [t["mixed_with_now"] for t in carried["frames"][7]["timeline"]] == [True, False]
    assert [t["mixed_with_now"] for t in hashed["frames"][7]["timeline"]] == [False, True]
    assert hashed["id_space"] == "member_hash" and hashed["frames"][7]["join_at"].startswith("2026-12-24")
    only_mixed = build_voyage(_atlas(), snapshots=days[1:], id_space="member_hash")["frames"][7]
    assert "2026-12-25T06:00:00+00:00 is carried" in only_mixed["note"] and only_mixed["gone"] == []


def test_patch4_words_wire_labels_names_and_stale_without_changing_ids():
    from orion.body_atlas.cache_read import CachedStaleV1, CachedWordsV1

    words = CachedWordsV1(
        organ_names={"organ:aaaaaaaaaa": "turn spine"},
        capacity_sentences={"cap:s1": "openai handles operations."},
        portrait_lines={"whole": "I am a wired body.", "host:athena": "athena is home."},
        stale=[CachedStaleV1(id="host:athena", failed="part:old gone")],
        written_at={"organ:aaaaaaaaaa": "2026-11-29T10:00:00+00:00", "host:athena": "2026-11-18T10:00:00+00:00"},
        ledgers_status="read",
    )
    org_lens = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure"), words=words)
    assert org_lens.patch_level == 4
    assert org_lens.wired["labels"] and org_lens.wired["names"] and org_lens.wired["stale"]
    org_node = next(n for n in org_lens.nodes if n.id == "organ:aaaaaaaaaa")
    assert org_node.label == "turn spine"
    assert org_node.facts["written_at"].startswith("2026-11-29")  # an old name does not read as today's
    assert org_lens.stale == [{"id": "host:athena", "failed": "part:old gone",
                               "written_at": "2026-11-18T10:00:00+00:00"}]

    port_lens = build_lens(_atlas(), LensSpecV1(rung="portrait", projection="structure"), words=words)
    whole = next(n for n in port_lens.nodes if n.id == "whole")
    athena = next(n for n in port_lens.nodes if n.id == "host:athena")
    assert whole.label == "I am a wired body." and athena.label == "athena is home."


# --- Orion, PR #6059 review 1 -------------------------------------------------------------------

def test_words_that_match_nothing_are_not_wired():
    """Q6: ``wired`` means something of Orion's is on this lens, not that the switch is on."""
    from orion.body_atlas.cache_read import CachedWordsV1

    empty = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure"),
                       words=CachedWordsV1(ledgers_status="read"))
    assert empty.patch_level == 1
    assert not (empty.wired["labels"] or empty.wired["names"] or empty.wired["stale"])
    elsewhere = build_lens(_atlas(), LensSpecV1(rung="organs", projection="structure"),
                           words=CachedWordsV1(ledgers_status="read", organ_names={"organ:0000000000": "gone name"}))
    assert elsewhere.patch_level == 1 and not elsewhere.wired["names"]


def _reading(*roles, ledgers_read=True):
    from orion.body_atlas.cache_read import CachedCapacitiesV1, CachedRoleV1

    return CachedCapacitiesV1(atlas_as_of="x", rules_version="v3", ledgers_read=ledgers_read,
                              roles=[CachedRoleV1(part_id=p, role=r, strength=s) for p, r, s in roles])


def test_a_holder_says_who_says_so_and_a_candidate_holds_nothing():
    """Q5: the same rule as the portrait and ``capacities.holders``: a rule's candidate is named, never a holder."""
    part = next(p.part_id for p in _atlas().parts if p.kind == "service")
    lens = build_lens(_atlas(), LensSpecV1(rung="capacities", projection="vsm"),
                      capacities=_reading((part, "S2", "claimed"), (part, "S4", "confirmed"), (part, "S3*", "candidate")))
    by_id = {n.id: n for n in lens.nodes}
    assert by_id[part].facts["held_by"] == "S2 by Orion's checked claim, S4 confirmed by Juniper"
    assert by_id["cap:s3"].cites == [] and by_id["cap:s3"].facts["candidates"] == f"{part} (S3*)"
    assert {e.target for e in lens.edges} == {"cap:s2", "cap:s4"}


def test_a_wrong_shaped_reading_is_refused_not_drawn_as_nobody():
    with pytest.raises(LensError, match="not a capacity reading: dict"):
        build_lens(_atlas(), LensSpecV1(rung="capacities", projection="vsm"), capacities={"roles": []})
