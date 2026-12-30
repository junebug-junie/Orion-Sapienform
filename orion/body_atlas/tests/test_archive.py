"""Patch 6 of the body atlas visualizer (spec 2026-12-25): one structure-only atlas per day, so the flows and
capacities rungs can say what changed across days. Also the single earlier day (``at=<day>``) and the ``related``
links on a gone organ."""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.body_atlas import cache as C
from orion.body_atlas import cache_read as CR
from orion.body_atlas.lenses import LensError, LensSpecV1, build_lens, build_past_lens
from orion.body_atlas.model import BodyAtlasV1, FlowV1, OrganV1
from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1
from orion.body_atlas.tests.test_lenses import _atlas


def _on(day: str, atlas: BodyAtlasV1 | None = None) -> BodyAtlasV1:
    return (atlas or _atlas()).model_copy(update={"as_of": f"{day}T06:00:00+00:00"})


def _with_flow(atlas: BodyAtlasV1, source: str, target: str, weight: float = 3.0) -> BodyAtlasV1:
    flow = FlowV1(source=source, target=target, weight=weight, evidence=["observed_publish"], relation="signals")
    return atlas.model_copy(update={"flows": [*atlas.flows, flow]})


def _write(tmp_path: Path, day: str, atlas: BodyAtlasV1) -> Path:
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(atlas, target, snapshots=[], now=datetime.fromisoformat(f"{day}T07:00:00+00:00"), writer="a test")
    return target


def test_every_good_publish_keeps_that_days_atlas_and_a_failed_one_does_not(tmp_path: Path):
    target = _write(tmp_path, "2026-12-26", _on("2026-12-26"))
    assert CR.archive_days(target) == ["2026-12-26"]
    got, why = CR.read_archive_day(target, "2026-12-26")
    assert why == "" and got is not None and got.atlas is not None and got.snapshots == []
    assert len(got.atlas.flows) == len(_atlas().flows)
    C.write_unread_receipt("timeout", target, writer="a test")
    assert CR.archive_days(target) == ["2026-12-26"]  # a failed refresh adds no day
    line = C.last_publish(target.parent)
    assert line is not None and line["archived_day"] == ""
    _write(tmp_path, "2026-12-27", _on("2026-12-27"))
    assert CR.archive_days(target) == ["2026-12-26", "2026-12-27"]
    assert C.last_publish(target.parent)["archived_day"] == "2026-12-27"


def test_the_archive_is_names_free_and_is_kept_only_so_long(tmp_path: Path, monkeypatch):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    base = datetime(2026, 12, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(C, "ARCHIVE_KEEP_DAYS", 3)
    for i in range(5):
        day = (base + timedelta(days=i)).strftime("%Y-%m-%d")
        C.write_cache(_on(day), target, snapshots=[], now=base + timedelta(days=i), writer="a test")
    assert CR.archive_days(target) == ["2026-12-03", "2026-12-04", "2026-12-05"]
    raw = gzip.decompress((CR.archive_dir(target) / "2026-12-05.json.gz").read_bytes()).decode()
    assert json.loads(raw)["atlas"]["organs"][0]["name"] is None


def test_a_missing_or_corrupt_day_is_named_not_empty(tmp_path: Path):
    target = _write(tmp_path, "2026-12-26", _on("2026-12-26"))
    assert "no archived atlas for 2026-12-20" in CR.read_archive_day(target, "2026-12-20")[1]
    assert "not a day" in CR.read_archive_day(target, "../etc")[1]
    (CR.archive_dir(target) / "2026-12-25.json.gz").write_bytes(b"not gzip")
    got, why = CR.read_archive_day(target, "2026-12-25")
    assert got is None and "could not be read" in why


def test_flows_in_time_lists_the_flows_born_and_gone_between_two_days():
    then = _on("2026-12-26")
    now = _with_flow(_on("2026-12-27"), "part:worker-a", "part:orion-bus")
    now = now.model_copy(update={"flows": [f for f in now.flows if f.source != "part:r5"]})
    then = _with_flow(then, "part:r5", "part:gpu-pool", 9.0)
    lens = build_lens(now, LensSpecV1(rung="flows", projection="time", join_at="2026-12-26"), past_atlas=then)
    assert lens.wired["born"] and lens.wired["gone"]
    assert lens.born == ["flow:part:worker-a|part:orion-bus|signals"]
    assert "flow:part:r5|part:gpu-pool|signals" in lens.gone
    assert {e.id for e in lens.edges} == set(lens.born) | set(lens.gone)
    assert {n.id for n in lens.nodes} >= {"part:worker-a", "part:orion-bus", "part:r5", "part:gpu-pool"}
    assert [c.what for c in lens.counts] == ["changed flows"]
    assert "2026-12-26" in lens.note and [m["at"][:10] for m in lens.moments] == ["2026-12-26", "2026-12-27"]


def test_an_atlas_joined_to_itself_has_no_flows_born_or_gone():
    atlas = _atlas()
    lens = build_lens(atlas, LensSpecV1(rung="flows", projection="time", join_at="2026-12-26"), past_atlas=atlas)
    assert lens.born == [] and lens.gone == [] and lens.edges == []


def test_capacities_in_time_lists_the_holders_born_and_gone():
    from orion.body_atlas.cache import strip_capacities
    from orion.body_atlas.capacities import read_capacities

    atlas = _atlas()
    now_r = strip_capacities(read_capacities(atlas))
    past_r = now_r.model_copy(update={"roles": [r for r in now_r.roles if r.role != "S1"]})
    spec = LensSpecV1(rung="capacities", projection="time", join_at="2026-12-26")
    lens = build_lens(atlas, spec, capacities=now_r, past_atlas=atlas, past_capacities=past_r)
    assert lens.born and all(b.startswith("holds:") and b.endswith("|cap:s1") for b in lens.born)
    assert lens.gone == []
    assert {e.relation for e in lens.edges} == {"holds"}
    unread = build_lens(atlas, spec, capacities=now_r, past_atlas=atlas, past_capacities=None)
    assert "capacities" in {u.source for u in unread.unread} and "not an empty history" in unread.note
    assert unread.wired["born"] is False and unread.wired["gone"] is False


def test_without_an_archived_day_the_rung_still_says_it_has_no_history_yet():
    for rung in ("flows", "capacities", "portrait"):
        lens = build_lens(_atlas(), LensSpecV1(rung=rung, projection="time", join_at="none"))
        assert "no history yet" in lens.note and lens.nodes == []


def test_a_gone_organ_names_the_organs_its_parts_went_to():
    atlas = _atlas()
    live = atlas.organs[0]
    past_organ = OrganSnapV1(organ_id="organ:9999999999", members=[*live.members[:2], "part:old-a", "part:old-b",
                                                                    "part:old-c", "part:old-d"])
    past = BodySnapshotV1(episode="2026-12-20", taken_at="2026-12-20T12:00:00+00:00",
                          atlas_as_of="2026-12-20T12:00:00+00:00", parts={}, organs=[past_organ])
    lens = build_lens(atlas, LensSpecV1(rung="organs", projection="time", focus_id=live.organ_id,
                                        join_at="2026-12-20"), past=past, past_id_space="carried")
    assert lens.gone and lens.related == {"organ:9999999999": [live.organ_id]}


def test_one_earlier_day_from_a_snapshot_draws_parts_and_organs_and_refuses_the_rest():
    snap = {"episode": "2026-12-20", "taken_at": "2026-12-20T12:00:00+00:00", "atlas_as_of": "2026-12-20T12:00:00+00:00",
            "parts": {"part:a": "live", "part:b": "dormant", "part:t": "transient", "part:host:athena": "live"},
            "organs": [{"organ_id": "organ:1111111111", "name": "secret", "members": ["part:a", "part:b"]},
                       {"organ_id": "organ:2222222222", "members": ["part:t"]}]}
    parts = build_past_lens(snap, LensSpecV1(rung="parts", projection="structure", at="2026-12-20"), id_space="carried")
    assert [n.id for n in parts.nodes] == ["part:a", "part:b"] and parts.moments[0]["at"].startswith("2026-12-20")
    organs = build_past_lens(snap, LensSpecV1(rung="organs", projection="structure", at="2026-12-20"),
                             id_space="member_hash")
    assert [n.id for n in organs.nodes] == ["organ:1111111111"] and organs.id_space == "member_hash"
    assert "secret" not in organs.model_dump_json()
    with pytest.raises(LensError, match="no flows.*daily archive"):
        build_past_lens(snap, LensSpecV1(rung="flows", projection="structure", at="2026-12-20"), id_space="carried")


# --- Orion, PR #6059 review 1 Q2: what a day could read --------------------------------------------

def _reads(atlas: BodyAtlasV1, **status: str) -> BodyAtlasV1:
    from orion.body_atlas.model import SourceReadV1

    reads = [SourceReadV1(name=f"live:{n}", origin="live", status=s) for n, s in sorted(status.items())]
    return atlas.model_copy(update={"sources": atlas.sources.model_copy(update={"reads": reads})})


def test_a_narrower_read_never_replaces_the_days_wider_atlas(tmp_path: Path):
    wide = _reads(_with_flow(_on("2026-12-26"), "part:worker-a", "part:orion-bus"), bus="read", postgres="read")
    target = _write(tmp_path, "2026-12-26", wide)
    _write(tmp_path, "2026-12-26", _reads(_on("2026-12-26"), bus="read", postgres="unread"))
    kept, _ = CR.read_archive_day(target, "2026-12-26")
    assert kept is not None and len(kept.atlas.flows) == len(wide.flows)
    line = C.last_publish(target.parent)
    assert line["archived_day"] == "" and "did not read live:postgres" in line["archive_detail"]
    assert line["sources_not_read"] == ["live:postgres"]
    # as wide or wider: the later one wins, as before
    _write(tmp_path, "2026-12-26", _reads(_on("2026-12-26"), bus="read", postgres="read"))
    kept, _ = CR.read_archive_day(target, "2026-12-26")
    assert len(kept.atlas.flows) == len(_atlas().flows)
    assert C.last_publish(target.parent)["archived_day"] == "2026-12-26"


def test_a_diff_across_a_change_in_readers_says_so_first():
    then = _reads(_on("2026-12-26"), bus="read", postgres="unread")
    now = _reads(_with_flow(_on("2026-12-27"), "part:worker-a", "part:orion-bus"), bus="read", postgres="read")
    spec = LensSpecV1(rung="flows", projection="time", join_at="2026-12-26")
    lens = build_lens(now, spec, past_atlas=then)
    assert [(c.source, c.detail) for c in lens.reader_change] == [
        ("live:postgres", "unread on 2026-12-26, read on 2026-12-27")]
    assert lens.note.startswith("What could be read changed") and "the reader, not the body" in lens.note
    same = build_lens(now, spec, past_atlas=_reads(_on("2026-12-26"), bus="read", postgres="read"))
    assert same.reader_change == [] and same.note.startswith("Flows joined by id")


def test_a_claim_read_on_one_day_only_is_not_a_new_holder():
    """Turning the words on also reads the claims; that must not look like a part taking up a job overnight."""
    from orion.body_atlas.cache_read import CachedRoleV1
    from orion.body_atlas.capacities import read_capacities

    atlas = _atlas()
    rules = C.strip_capacities(read_capacities(atlas))
    assert rules.ledgers_read is False
    claim = CachedRoleV1(part_id="part:r5", role="S4", strength="claimed")
    full = rules.model_copy(update={"ledgers_read": True, "roles": [*rules.roles, claim]})
    spec = LensSpecV1(rung="capacities", projection="time", join_at="2026-12-26")
    lens = build_lens(atlas, spec, capacities=full, past_atlas=atlas, past_capacities=rules)
    assert lens.born == [] and "only rule-held jobs are compared" in lens.note
    both = build_lens(atlas, spec, capacities=full, past_atlas=atlas,
                      past_capacities=rules.model_copy(update={"ledgers_read": True}))
    assert both.born == ["holds:part:r5|cap:s4"]


def test_a_corrupt_day_is_replaced_by_the_next_good_atlas(tmp_path: Path):
    """The next publish of the day reads the kept file first; a damaged one must not stop it."""
    target = _write(tmp_path, "2026-12-26", _on("2026-12-26"))
    day = CR.archive_dir(target) / "2026-12-26.json.gz"
    raw = bytearray(day.read_bytes())
    raw[20:60] = b"\xff" * 40  # a good gzip header over damaged data: zlib.error, not OSError
    day.write_bytes(bytes(raw))
    assert "could not be read" in CR.read_archive_day(target, "2026-12-26")[1]
    _write(tmp_path, "2026-12-26", _on("2026-12-26"))
    assert CR.read_archive_day(target, "2026-12-26")[0] is not None
    assert C.last_publish(target.parent)["archived_day"] == "2026-12-26"


# --- Orion, PR #6059 review 2 Q2 ------------------------------------------------------------------

def test_an_atlas_with_a_different_blind_spot_never_replaces_the_day(tmp_path: Path):
    """Neither read is a subset of the other, so the later writer used to win the day."""
    first = _reads(_with_flow(_on("2026-12-26"), "part:worker-a", "part:orion-bus"), postgres="read", redis="unread")
    target = _write(tmp_path, "2026-12-26", first)
    _write(tmp_path, "2026-12-26", _reads(_on("2026-12-26"), postgres="unread", redis="read"))
    kept, _ = CR.read_archive_day(target, "2026-12-26")
    assert len(kept.atlas.flows) == len(first.flows)
    assert "did not read live:postgres" in C.last_publish(target.parent)["archive_detail"]
    # a source that was never tried is as lost as one that failed; a wider read still replaces the day
    _write(tmp_path, "2026-12-26", _reads(_on("2026-12-26"), redis="read"))
    assert C.last_publish(target.parent)["archived_day"] == ""
    _write(tmp_path, "2026-12-26", _reads(_on("2026-12-26"), postgres="read", redis="read"))
    assert C.last_publish(target.parent)["archived_day"] == "2026-12-26"


def test_one_earlier_day_says_what_it_could_not_read():
    spec = LensSpecV1(rung="parts", projection="structure", at="2026-12-26")
    thin = build_lens(_reads(_on("2026-12-26"), docker="unread", postgres="read"), spec)
    assert "On 2026-12-26, 1 source(s) could not be read: live:docker" in thin.day_note
    assert "may be the reader, not the body" in thin.day_note
    assert "every source" in build_lens(_reads(_on("2026-12-26"), postgres="read"), spec).day_note
    assert build_lens(_on("2026-12-26"), LensSpecV1(rung="parts", projection="structure")).day_note == ""
