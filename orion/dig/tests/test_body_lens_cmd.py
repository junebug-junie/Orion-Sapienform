"""Tests for ``dig body lens`` (PR #5952 Patch 1 acceptance check #13)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganV1, PartV1, SourceReadV1,
)
from orion.dig import __main__ as dig


def _atlas() -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
        PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
        PartV1(part_id="part:orion-hub", name="orion-hub", kind="service", status="live", declared=True),
    ]
    return BodyAtlasV1(
        as_of="2026-12-26T07:00:00+00:00",
        sources=AtlasSourcesV1(
            catalog_path="x", catalog_channels=1, live=True,
            reads=[SourceReadV1(name="live:chroma", origin="live", status="unread", detail="refused")],
        ),
        parts=parts,
        flows=[
            FlowV1(source="part:orion-hub", target="part:orion-bus", weight=5.0,
                   evidence=["observed_publish"], relation="signals"),
            FlowV1(source="part:orion-bus", target="part:host:athena", weight=1.0,
                   evidence=["observed_placement"], relation="runs_on"),
        ],
        organs=[OrganV1(organ_id="organ:1234567890", member_hash="organ:0000000000",
                        members=["part:orion-bus", "part:orion-hub"], hub="part:orion-bus",
                        internal_weight=1.0, external_weight=0.2, name="should-stay-hidden")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=2,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def test_dig_body_lens_writes_json_and_caps_printout(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: _atlas())
    out = dig.Out("2026-12-26")

    text = dig.cmd_body_lens(["organs", "structure"], out)
    assert len(text.splitlines()) <= 40
    assert len(text) <= 4000
    assert "organ:1234567890" in text
    assert "UNREAD: live:chroma" in text
    assert "should-stay-hidden" not in text
    assert "full json:" in text
    assert "organs: 1 of 1" in text
    assert "last published to Hub's Body tab: no publish recorded" in text

    json_path = Path(text.splitlines()[-1].split("full json:", 1)[1].strip())
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "body_lens.v1"
    assert payload["id_space"] == "carried"
    assert "should-stay-hidden" not in json.dumps(payload)


def test_dig_body_lens_refuses_invalid_pair(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: _atlas())
    out = dig.Out("2026-12-26")

    with pytest.raises(dig.DigError, match="vsm on rung portrait"):
        dig.cmd_body_lens(["portrait", "vsm"], out)
    with pytest.raises(dig.DigError, match="unknown rung"):
        dig.cmd_body_lens(["bogus"], out)


def test_dig_body_lens_says_unread_when_the_ledgers_are_missing_and_names_the_last_publish(monkeypatch, tmp_path: Path):
    from orion.body_atlas import cache

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: _atlas())
    out = dig.Out("2026-12-26")
    with pytest.raises(dig.DigError, match="UNREAD.*missing"):
        dig.cmd_body_lens(["organs", "time"], out)
    cache.write_unread_receipt("timeout", cache.default_cache_path(tmp_path), writer="a test")
    assert "(unread)" in dig.cmd_body_lens(["organs"], out)


def test_dig_body_lens_checks_the_live_ids_against_the_ledger(monkeypatch, tmp_path: Path):
    """Live ids the carry ledger has never seen are plain member hashes. They are not joined to a carried day."""
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: _atlas())
    organ = {"organ_id": "organ:9999999999", "members": ["part:orion-bus", "part:orion-hub"]}
    snap = {"episode": "2026-12-25", "taken_at": "2026-12-25T12:00:00+00:00", "atlas_as_of": "2026-12-25T12:00:00+00:00",
            "parts": {}, "organs": [organ]}
    self_dir = tmp_path / "self"
    self_dir.mkdir()
    (self_dir / "reminiscence_body.jsonl").write_text(json.dumps(snap) + "\n")
    (self_dir / "organ_ids.jsonl").write_text(
        json.dumps({**organ, "member_hash": "organ:0000000000", "as_of": "2026-11-15T00:00:00+00:00"}) + "\n")
    out = dig.Out("2026-12-26")
    assert "(id_space=member_hash" in dig.cmd_body_lens(["organs"], out)
    with pytest.raises(dig.DigError, match="mixed id_space.*carried.*member_hash"):
        dig.cmd_body_lens(["organs", "time"], out)


def test_dig_body_lens_from_cache_reads_hub_file_without_live_rebuild(monkeypatch, tmp_path: Path):
    """Orion PR #5991 review 2 Q5: --from-cache reads the exact cache Hub serves without calling _live_atlas()."""
    from orion.body_atlas import cache
    from orion.body_atlas.organ_ids import OrganIdV1
    from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: (_ for _ in ()).throw(AssertionError("must not rebuild live")))
    out = dig.Out("2026-12-26")

    with pytest.raises(dig.DigError, match="UNREAD.*missing"):
        dig.cmd_body_lens(["organs", "--from-cache"], out)

    snap = BodySnapshotV1(
        episode="2026-12-25", taken_at="2026-12-25T12:00:00+00:00", atlas_as_of="2026-12-25T12:00:00+00:00",
        parts={"part:orion-bus": "live"},
        organs=[OrganSnapV1(organ_id="organ:1234567890", members=["part:orion-bus", "part:orion-hub"])],
    )
    oid = OrganIdV1(
        organ_id="organ:1234567890", member_hash="organ:0000000000",
        members=["part:orion-bus", "part:orion-hub"], as_of="2026-11-15T00:00:00+00:00",
    )
    cache.write_cache(_atlas(), cache.default_cache_path(tmp_path), snapshots=[snap], organ_id_records=[oid], writer="test")

    text = dig.cmd_body_lens(["organs", "--from-cache"], out)
    assert "source: cache" in text
    assert "as_of=2026-12-26T07:00:00+00:00" in text
    assert "organ:1234567890" in text

    t_text = dig.cmd_body_lens(["organs", "time", "--from-cache"], out)
    assert "source: cache" in t_text
    assert "days: 1 of 1" in t_text


def test_dig_body_lens_supports_at_past_day_and_words_flag(monkeypatch, tmp_path: Path):
    from orion.body_atlas import cache

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_live_atlas", lambda: _atlas())
    self_dir = tmp_path / "self"
    self_dir.mkdir()
    (self_dir / "organ_names.jsonl").write_text(json.dumps({
        "organ_id": "organ:1234567890",
        "members": ["part:orion-bus", "part:orion-hub"],
        "name": "bus heart",
        "because": "orion-bus and orion-hub carry the main bus traffic",
        "cites": ["orion-bus"],
        "named_at": "2026-12-25T00:00:00+00:00",
        "dig": "2026-12-25",
    }) + "\n", encoding="utf-8")
    cache.write_cache(_atlas(), cache.default_cache_path(tmp_path), self_dir=self_dir, include_words=True,
                      now_root=tmp_path, writer="test")
    out = dig.Out("2026-12-26")

    with_words = dig.cmd_body_lens(["organs", "--from-cache", "--words"], out)
    assert 'organ:1234567890 "bus heart"' in with_words

    past_day = dig.cmd_body_lens(["organs", "--at", "2026-12-26"], out)
    assert "source: daily archive (2026-12-26)" in past_day
    assert "bus heart" not in past_day
