"""Frozen-atlas eval for ``orion/body_atlas/lenses.py`` (PR #5952 acceptance check #10).

Builds ``BodyAtlasV1`` from the frozen 2026-10-31 gather-body wires fixture (NOT treating
the fixture as an atlas dump), runs ``build_lens`` across all rungs, checks node/edge
counts against independent counts, verifies Patch 1 ``facts`` & ``wired`` contracts, and
runs planted mutations that must each be caught.

    .venv/bin/python orion/body_atlas/evals/run_lens_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO))

from orion.body_atlas import capacities as cap_mod  # noqa: E402
from orion.body_atlas import lenses as L  # noqa: E402
from orion.body_atlas.build import build_atlas  # noqa: E402
from orion.body_atlas.model import BodyAtlasV1, SourceReadV1  # noqa: E402
from orion.body_atlas.organ_ids import OrganIdV1  # noqa: E402
from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1  # noqa: E402

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
import run_organ_structure_eval as _structure  # noqa: E402

FIXTURE = _HERE / "fixtures" / "whole_body_2026-10-31_wires.json"


def _load_frozen_atlas() -> BodyAtlasV1:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # Verify this really is a gather-body export, not an atlas dump.
    assert "parts" not in raw and "organs" not in raw, "fixture must be a gather-body export, not an atlas dump"
    catalog, observed, now, body = _structure._fixture_inputs(FIXTURE)
    return build_atlas(catalog, observed, now=now, body=body)


def evaluate() -> dict[str, object]:
    atlas = _load_frozen_atlas()
    reading = cap_mod.read_capacities(atlas)

    # 1. Independent counts vs lens outputs
    non_transient_non_host = [p for p in atlas.parts if p.kind != "host" and p.status != "transient"]
    multi_organs = [o for o in atlas.organs if len(o.members) >= 2]
    hosts = [p for p in atlas.parts if p.kind == "host"]

    parts_lens = L.build_lens(atlas, L.LensSpecV1(rung="parts", projection="structure"))
    assert len(parts_lens.nodes) == min(len(non_transient_non_host), L.MAX_MEMBER_NODES)
    assert all(n.status != "transient" for n in parts_lens.nodes)

    organs_lens = L.build_lens(atlas, L.LensSpecV1(rung="organs", projection="structure"))
    lens_organ_ids = {n.id for n in organs_lens.nodes if n.kind == "organ"}
    lens_host_ids = {n.id for n in organs_lens.nodes if n.kind == "host"}
    assert lens_organ_ids == {o.organ_id for o in multi_organs}
    assert lens_host_ids == {L.host_portrait_id(h) for h in hosts}

    flows_lens = L.build_lens(atlas, L.LensSpecV1(rung="flows", projection="structure"))
    assert len(flows_lens.edges) == min(len(atlas.flows), L.MAX_FLOW_EDGES)
    assert len({e.id for e in flows_lens.edges}) == len(flows_lens.edges)

    caps_lens = L.build_lens(atlas, L.LensSpecV1(rung="capacities", projection="vsm"), capacities=reading)
    assert {n.id for n in caps_lens.nodes if n.kind == "capacity"} == set(L.CAP_IDS)
    for n in caps_lens.nodes:
        if n.kind == "capacity":
            assert all(not c.startswith("organ:") for c in n.cites)

    portrait_lens = L.build_lens(atlas, L.LensSpecV1(rung="portrait", projection="placement"))
    assert "whole" in {n.id for n in portrait_lens.nodes}

    # 2. Patch 1 wired flags & facts allowlist (no filesystem paths, no ledger sentences)
    for lens in (parts_lens, organs_lens, flows_lens, caps_lens, portrait_lens):
        assert lens.wired == {"labels": False, "stale": False, "born": False, "gone": False, "names": False}
        for node in lens.nodes:
            assert set(node.facts) <= L.ALLOWED_FACT_KEYS, f"disallowed fact key in {node.facts}"
            for val in node.facts.values():
                assert not val.startswith("/"), f"filesystem path leaked in fact: {val}"

    # 3. Deterministic bytes
    again = L.build_lens(atlas, L.LensSpecV1(rung="organs", projection="structure"))
    assert organs_lens.model_dump_json() == again.model_dump_json()

    # 4. Planted mutation checks
    # Mutation A: carried organ_id != member_hash must survive in build_lens; emitting member_hash is caught.
    target = multi_organs[0]
    carried_id = "organ:1122334455"
    carried_atlas = atlas.model_copy(deep=True)
    for o in carried_atlas.organs:
        if o.organ_id == target.organ_id:
            o.member_hash = target.organ_id
            o.organ_id = carried_id
    def _check_carried_preserved(lens_obj: L.BodyLensV1, expected: str, hash_id: str) -> None:
        out_ids = {n.id for n in lens_obj.nodes if n.kind == "organ"}
        if expected not in out_ids or hash_id in out_ids:
            raise AssertionError(f"carried id {expected} missing or member_hash {hash_id} leaked")

    carried_lens = L.build_lens(carried_atlas, L.LensSpecV1(rung="organs", projection="structure"))
    _check_carried_preserved(carried_lens, carried_id, target.organ_id)
    # Planted mutation: swap carried_id back to member_hash on the emitted lens; checker MUST fail.
    mutated_lens = carried_lens.model_copy(update={
        "nodes": [
            n.model_copy(update={"id": target.organ_id, "label": target.organ_id}) if n.id == carried_id else n
            for n in carried_lens.nodes
        ],
    })
    caught_a = False
    try:
        _check_carried_preserved(mutated_lens, carried_id, target.organ_id)
    except AssertionError:
        caught_a = True
    assert caught_a, "mutation A guard failed"

    # Mutation B: unread source planted on atlas must appear in lens.unread
    unread_atlas = atlas.model_copy(deep=True)
    unread_atlas.sources.reads.append(SourceReadV1(name="live:chroma", origin="live", status="unread", detail="planted"))
    u_lens = L.build_lens(unread_atlas, L.LensSpecV1(rung="organs", projection="structure"))
    assert any(u.source == "live:chroma" for u in u_lens.unread)

    # Mutation C: mixed carried + member_hash time join must be refused
    snap_pre = BodySnapshotV1(
        episode="2026-11-10",
        taken_at="2026-11-10T12:00:00Z",
        atlas_as_of="2026-11-10T12:00:00Z",
        parts={p.part_id: p.status for p in atlas.parts[:5]},
        organs=[OrganSnapV1(organ_id=target.organ_id, name="SECRET-NAME", members=list(target.members))],
    )
    ledger_after = [
        OrganIdV1(organ_id=carried_id, member_hash=target.organ_id, members=sorted(target.members), as_of="2026-11-15T19:12:00Z"),
    ]
    assert L.moment_id_space(snap_pre, ledger_after) == "member_hash"
    refused = False
    try:
        L.build_lens(
            carried_atlas,
            L.LensSpecV1(rung="organs", projection="time", focus_id=carried_id, join_at=snap_pre.taken_at),
            past=snap_pre,
            id_space="carried",
            organ_id_records=ledger_after,
        )
    except L.LensError as exc:
        refused = "mixed id_space" in str(exc) and "2026-11-10" in str(exc)
    assert refused, "mixed carried + member_hash time join must be refused"

    # Mutation D: carried snapshot with secret organ name must strip the name AND label Jaccard match
    snap_carried = BodySnapshotV1(
        episode="2026-12-18",
        taken_at="2026-12-18T12:00:00Z",
        atlas_as_of="2026-12-18T12:00:00Z",
        parts={p.part_id: p.status for p in atlas.parts[:5]},
        organs=[OrganSnapV1(organ_id="organ:9988776655", name="SECRET-NAME", members=list(target.members))],
    )
    ledger_both = [
        OrganIdV1(organ_id="organ:9988776655", member_hash=target.organ_id, members=sorted(target.members), as_of="2026-11-25T12:00:00Z"),
        OrganIdV1(organ_id=carried_id, member_hash=target.organ_id, members=sorted(target.members), as_of="2026-12-20T12:00:00Z"),
    ]
    assert L.moment_id_space(snap_carried, ledger_both) == "carried"
    t_lens = L.build_lens(
        carried_atlas,
        L.LensSpecV1(rung="organs", projection="time", focus_id=carried_id, join_at=snap_carried.taken_at),
        past=snap_carried,
        id_space="carried",
        organ_id_records=ledger_both,
    )
    assert "SECRET-NAME" not in t_lens.model_dump_json()
    assert len(t_lens.inferred_matches) == 1
    assert t_lens.inferred_matches[0].past_id == "organ:9988776655"
    assert t_lens.inferred_matches[0].now_id == carried_id

    return {
        "fixture": FIXTURE.name,
        "parts_total": len(atlas.parts),
        "organs_multi": len(multi_organs),
        "flows_total": len(atlas.flows),
        "hosts_total": len(hosts),
        "mutations_caught": 4,
        "status": "PASS",
    }


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
