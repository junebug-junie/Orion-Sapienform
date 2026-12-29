"""Body lens structure-only cache: atomic write, name stripping, as-of id_space, 36 h staleness."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.body_atlas import cache as C
from orion.body_atlas import cache_read as CR
from orion.body_atlas import capacities as cap
from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganV1, PartV1,
)
from orion.body_atlas.organ_ids import OrganIdV1
from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1


def _atlas(as_of: str = "2026-12-26T06:00:00+00:00") -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
        PartV1(part_id="part:svc-a", name="svc-a", kind="service", status="live", declared=True),
        PartV1(part_id="part:svc-b", name="svc-b", kind="service", status="live", declared=True),
    ]
    return BodyAtlasV1(
        as_of=as_of,
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=parts,
        flows=[FlowV1(source="part:svc-a", target="part:host:athena", weight=1.0,
                      evidence=["observed_placement"], relation="runs_on")],
        organs=[OrganV1(organ_id="organ:1111111111", member_hash="organ:0000000000",
                        members=["part:svc-a", "part:svc-b"], hub="part:svc-a",
                        internal_weight=1.0, external_weight=0.2, name="secret-organ-name")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=1,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def test_write_and_read_cache_strips_names_and_labels_snapshot_id_space(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    snaps = [
        BodySnapshotV1(
            episode="2026-11-10",
            taken_at="2026-11-10T12:00:00+00:00",
            atlas_as_of="2026-11-10T12:00:00+00:00",
            parts={"part:svc-a": "live"},
            organs=[OrganSnapV1(organ_id="organ:0000000000", name="secret-pre", members=["part:svc-a", "part:svc-b"])],
        ),
        BodySnapshotV1(
            episode="2026-12-25",
            taken_at="2026-12-25T12:00:00+00:00",
            atlas_as_of="2026-12-25T12:00:00+00:00",
            parts={"part:svc-a": "live"},
            organs=[OrganSnapV1(organ_id="organ:1111111111", name="secret-post", members=["part:svc-a", "part:svc-b"])],
        ),
    ]
    records = [
        OrganIdV1(organ_id="organ:1111111111", member_hash="organ:0000000000",
                  members=["part:svc-a", "part:svc-b"], as_of="2026-11-15T19:12:00+00:00"),
    ]
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    C.write_cache(_atlas(), target, snapshots=snaps, organ_id_records=records, now=now)

    raw = target.read_text(encoding="utf-8")
    assert "secret-organ-name" not in raw
    assert "secret-pre" not in raw
    assert "secret-post" not in raw

    loaded, age_h, is_stale = C.read_cache(target, now=now)
    assert loaded is not None
    assert loaded.status == "ok"
    assert age_h == 6.0
    assert is_stale is False
    assert [s.id_space for s in loaded.snapshots] == ["member_hash", "carried"]

    # After 37 hours -> still readable, flagged is_stale=True
    later = datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc) + timedelta(hours=37)
    loaded2, age_h2, is_stale2 = C.read_cache(target, now=later)
    assert loaded2 is not None and loaded2.atlas is not None
    assert age_h2 == 37.0
    assert is_stale2 is True


def test_unread_receipt_preserves_prior_atlas_or_writes_unread_only(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    # Missing cache reads cleanly as None
    assert C.read_cache(target) == (None, None, False)

    # First failure with no prior atlas -> unread-only receipt
    r1 = C.write_unread_receipt("bus unreachable", target)
    assert r1.status == "unread" and r1.atlas is None

    # Valid write followed by failed refresh -> preserves prior atlas with unread status
    C.write_cache(_atlas(), target, snapshots=[])
    r2 = C.write_unread_receipt("timeout", target)
    assert r2.status == "unread"
    assert r2.atlas is not None
    assert r2.detail == "timeout"


SNAP = {"episode": "2026-12-25", "taken_at": "2026-12-25T12:00:00+00:00", "atlas_as_of": "2026-12-25T12:00:00+00:00",
        "parts": {"part:svc-a": "live"},
        "organs": [{"organ_id": "organ:1111111111", "name": "secret", "members": ["part:svc-a", "part:svc-b"]}]}
ID_LINE = {"organ_id": "organ:1111111111", "member_hash": "organ:0000000000", "members": ["part:svc-a", "part:svc-b"],
           "as_of": "2026-11-15T19:12:00+00:00"}


def _ledgers(tmp_path: Path, *, body=(SNAP,), ids=(ID_LINE,)) -> Path:
    self_dir = tmp_path / "self"
    self_dir.mkdir()
    for name, rows in (("reminiscence_body.jsonl", body), ("organ_ids.jsonl", ids)):
        if rows is not None:
            (self_dir / name).write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return self_dir


def _strings(value) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_strings(v) for v in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_strings(v) for v in value), set())
    return {value} if isinstance(value, str) else set()


def test_no_word_of_orions_reaches_the_file_even_when_a_caller_passes_the_whole_ledger_reading(tmp_path: Path):
    """Orion, PR #5991 review 1 Q2: the promise is held by the types, not by how today's callers call it."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    word = "MY-OWN-WORDS"
    reading = cap.read_capacities(_atlas()).model_copy(update={
        "roles": [cap.RoleEvidenceV1(part_id="part:svc-a", role="S2", rule="r", strength="claimed", evidence=[word])],
        "claims": [cap.ClaimViewV1(part_id="part:svc-a", role="S2", kind="claim", status="evidence-checked",
                                   because=word, at="2026-12-26")],
        "capacities": [cap.CapacityViewV1(cap_id="cap:s2", status="written", holders=["part:svc-a"], sentence=word, text=word)],
        "organ_mixes": [cap.OrganMixV1(organ_id="organ:1111111111", name=word, size=2)],
        "gaps": [cap.GapV1(gap_id="gap:s4-to-s3", job="S4", text=word)],
        "jobs": [cap.JobLineV1(job="S2", status="CONFIRMED", text=word)],
        "notes": [word], "declared": [word],
    })
    assert word in reading.model_dump_json()  # the plant is real
    C.write_cache(_atlas(), target, self_dir=_ledgers(tmp_path), capacities=reading)
    raw = target.read_text(encoding="utf-8")
    assert word not in raw and "secret" not in raw
    got = json.loads(raw)["capacities"]
    assert got["roles"] == [{"part_id": "part:svc-a", "role": "S2", "strength": "claimed"}]
    assert got["gaps"] == [{"gap_id": "gap:s4-to-s3", "job": "S4"}]
    assert _strings(got) == {"part:svc-a", "S2", "claimed", "gap:s4-to-s3", "S4", reading.atlas_as_of, reading.rules_version}


@pytest.mark.parametrize("body, ids, said", [
    ((SNAP,), None, "organ_ids.jsonl is missing"),
    (None, (ID_LINE,), "reminiscence_body.jsonl is missing"),
    ((SNAP,), ("{half a line",), "organ_ids.jsonl has no readable line"),
    (("{half a line",), (ID_LINE,), "reminiscence_body.jsonl has no readable line"),
])
def test_a_ledger_that_cannot_be_read_is_unread_history_not_no_history(tmp_path: Path, body, ids, said):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    got = C.write_cache(_atlas(), target, self_dir=_ledgers(tmp_path, body=body, ids=ids))
    assert got.status == "ok" and got.atlas is not None  # the live body is still good
    assert got.history_status == "unread" and said in got.history_detail
    assert got.snapshots == []  # never a day labelled member_hash because the ledger would not open


def test_a_refused_organ_id_ledger_is_unread_history(tmp_path: Path, monkeypatch):
    """``organ_ids.load`` turns an OSError into an empty list, so the writer has to ask before it loads."""
    self_dir = _ledgers(tmp_path)
    real = Path.open

    def refuse(self, *a, **k):
        if self.name == "organ_ids.jsonl":
            raise PermissionError("no")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "open", refuse)
    got = C.read_history(self_dir)
    assert got.status == "unread" and "PermissionError" in got.detail


def test_a_readable_ledger_gives_read_or_partial_history(tmp_path: Path):
    ok = C.read_history(_ledgers(tmp_path))
    assert (ok.status, len(ok.snapshots), len(ok.organ_ids)) == ("read", 1, 1)
    (tmp_path / "self" / "organ_ids.jsonl").open("a").write("{half\n")
    part = C.read_history(tmp_path / "self")
    assert part.status == "partial" and "1 organ-id" in part.detail and len(part.snapshots) == 1


def test_the_live_id_space_is_checked_against_the_ledger_not_assumed():
    known = [OrganIdV1(**ID_LINE)]
    assert C.live_id_space(_atlas(), known) == "carried"
    assert C.live_id_space(_atlas(), [OrganIdV1(**{**ID_LINE, "organ_id": "organ:9999999999"})]) == "member_hash"


def test_a_reader_from_another_build_names_the_mismatch(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, snapshots=[])
    raw = json.loads(target.read_text())
    assert raw["writer_models"] == CR.models_stamp()
    raw["atlas"]["a_field_main_added"] = 1
    raw["writer_models"] = "newerbuild00/v9"
    target.write_text(json.dumps(raw))
    got = CR.read_cache_why(target)
    assert got.cache is None
    assert "version mismatch" in got.why and "newerbuild00/v9" in got.why and "a_field_main_added" in got.why
    raw["writer_models"] = CR.models_stamp()  # same build: then the file itself is bad
    target.write_text(json.dumps(raw))
    assert "malformed" in CR.read_cache_why(target).why
    target.write_text("{")
    assert "not JSON" in CR.read_cache_why(target).why
    target.unlink()
    assert "missing" in CR.read_cache_why(target).why


def test_the_models_stamp_moves_when_a_nested_model_changes(monkeypatch):
    before = CR.models_stamp()
    assert CR.models_stamp() == before
    field = PartV1.model_fields.pop("publish_count")
    try:
        assert CR.models_stamp() != before
    finally:
        PartV1.model_fields["publish_count"] = field


def test_reuse_parses_once_and_sees_the_next_publish(tmp_path: Path, monkeypatch):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, snapshots=[])
    calls = []
    real = CR._validate
    monkeypatch.setattr(CR, "_validate", lambda raw: calls.append(1) or real(raw))
    first = CR.read_cache_why(target, reuse=True)
    assert CR.read_cache_why(target, reuse=True).cache is first.cache and len(calls) == 1
    C.write_cache(_atlas("2026-12-27T06:00:00+00:00"), target, snapshots=[], include_words=False)
    assert CR.read_cache_why(target, reuse=True).cache.atlas_as_of == "2026-12-27T06:00:00+00:00"
    assert len(calls) == 2


def test_every_publish_leaves_one_line_orion_can_read(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    assert C.last_publish(target.parent) is None
    C.write_cache(_atlas(), target, self_dir=_ledgers(tmp_path), writer="a test")
    C.write_unread_receipt("timeout", target, writer="a test")
    lines = [json.loads(x) for x in (target.parent / "publishes.jsonl").read_text().splitlines()]
    assert [(x["status"], x["detail"], x["parts"], x["organs"], x["snapshots"], x["writer"]) for x in lines] == [
        ("ok", "", 3, 1, 1, "a test"), ("unread", "timeout", 3, 1, 1, "a test")]
    assert lines[0]["bytes"] > 0 and C.last_publish(target.parent) == lines[1]


def test_a_file_that_could_not_be_opened_once_is_tried_again(tmp_path: Path, monkeypatch):
    """One refused open must not leave Hub UNREAD until the next publish, 12 hours later."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, snapshots=[])

    def refused(self):
        raise PermissionError("busy")

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", refused)
        got = CR.read_cache_why(target, reuse=True)
        assert got.cache is None and "could not be opened (PermissionError)" in got.why
    assert CR.read_cache_why(target, reuse=True).cache is not None


def test_a_failed_refresh_stamps_the_code_that_wrote_the_file(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, snapshots=[])
    raw = json.loads(target.read_text())
    target.write_text(json.dumps({**raw, "writer_models": "olderbuild00/v1"}))
    receipt = C.write_unread_receipt("timeout", target)
    assert receipt.atlas is not None and receipt.writer_models == CR.models_stamp()


def test_the_stamp_skips_a_generic_that_looks_like_a_class(monkeypatch):
    """On Python 3.10 ``isinstance(dict[str, int], type)`` is true and issubclass then raises. No image may crash on it."""
    real = isinstance
    monkeypatch.setattr(CR, "isinstance", lambda t, k: True if k is type and "[" in repr(t) else real(t, k), raising=False)
    assert CR.models_stamp()


def test_unread_receipt_leaves_unreadable_skewed_cache_untouched(tmp_path: Path):
    """Orion PR #5991 review 2 Q1: a failed refresh must not blank a prior skewed cache file on disk."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, snapshots=[])
    raw = json.loads(target.read_text())
    raw["atlas"]["field_from_another_build"] = 1
    raw["writer_models"] = "olderbuild00/v1"
    skewed_bytes = json.dumps(raw)
    target.write_text(skewed_bytes, encoding="utf-8")

    receipt = C.write_unread_receipt("live atlas unavailable", target, writer="a test")
    assert receipt.status == "unread"
    assert target.read_text(encoding="utf-8") == skewed_bytes  # prior file preserved byte-for-byte
    got = CR.read_cache_why(target)
    assert got.cache is None and "version mismatch" in got.why and "olderbuild00/v1" in got.why
    pub = C.last_publish(target.parent)
    assert pub is not None and pub["status"] == "unread" and pub["kept_existing"] is True


def test_zero_line_ledgers_are_unread_when_atlas_has_multi_member_organs(tmp_path: Path):
    """Orion PR #5991 review 2 Q2: zero-byte ledgers must read as UNREAD, never as 'no history'."""
    self_dir = tmp_path / "self"
    self_dir.mkdir()
    (self_dir / "reminiscence_body.jsonl").write_text("", encoding="utf-8")
    (self_dir / "organ_ids.jsonl").write_text("", encoding="utf-8")
    target = tmp_path / "body_lens" / "atlas_latest.json"
    got = C.write_cache(_atlas(), target, self_dir=self_dir)
    assert got.status == "ok" and got.atlas is not None
    assert got.history_status == "unread"
    assert "empty" in got.history_detail

    # Non-empty organ_ids + zero-line reminiscence_body is also unread when multi-part organs exist.
    (self_dir / "organ_ids.jsonl").write_text(json.dumps(ID_LINE) + "\n", encoding="utf-8")
    got2 = C.write_cache(_atlas(), target, self_dir=self_dir)
    assert got2.history_status == "unread"
    assert "reminiscence_body.jsonl is empty" in got2.history_detail


def test_snapshot_limit_records_total_days_in_cache_and_publish_log(tmp_path: Path):
    """Orion PR #5991 review 2 Q3: SNAPSHOT_LIMIT capping must record the ledger's day total."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    base = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    snaps = [
        BodySnapshotV1(
            episode=(base + timedelta(days=i)).strftime("%Y-%m-%d"),
            taken_at=(base + timedelta(days=i)).isoformat(),
            atlas_as_of=(base + timedelta(days=i)).isoformat(),
            parts={"part:svc-a": "live"},
            organs=[OrganSnapV1(organ_id="organ:1111111111", members=["part:svc-a", "part:svc-b"])],
        )
        for i in range(65)
    ]
    records = [OrganIdV1(**ID_LINE)]
    written = C.write_cache(_atlas(), target, snapshots=snaps, organ_id_records=records, writer="a test")
    assert len(written.snapshots) == C.SNAPSHOT_LIMIT == 60
    assert written.snapshots_total == 65
    loaded, _, _ = C.read_cache(target)
    assert loaded is not None and loaded.snapshots_total == 65
    pub = C.last_publish(target.parent)
    assert pub is not None and pub["snapshots"] == 60 and pub["snapshots_total"] == 65


def test_source_read_detail_is_single_line_and_capped(tmp_path: Path):
    """Orion PR #5991 review 2 Q6: verbose multiline source failure text is trimmed in the cache copy."""
    from orion.body_atlas.model import SourceReadV1

    atlas = _atlas()
    atlas = atlas.model_copy(update={
        "sources": atlas.sources.model_copy(update={
            "reads": [SourceReadV1(name="live:pg", origin="live", status="unread", detail="line1\nline2 " + "x" * 300)],
        }),
    })
    target = tmp_path / "body_lens" / "atlas_latest.json"
    written = C.write_cache(atlas, target, snapshots=[])
    assert written.atlas is not None
    detail = written.atlas.sources.reads[0].detail
    assert "\n" not in detail and len(detail) <= C.SOURCE_DETAIL_CAP


def test_patch4_include_words_reads_checked_ledgers_without_because_or_hops(tmp_path: Path):
    """Patch 4 (PR #5952): include_words=True puts checked organ names, capacity sentences, portrait lines,
    and STALE checks in cache.words — never ``because`` reasons, reminiscence hops, or daily archive words."""
    self_dir = _ledgers(tmp_path)
    (self_dir / "organ_names.jsonl").write_text(json.dumps({
        "organ_id": "organ:1111111111",
        "members": ["part:svc-a", "part:svc-b"],
        "name": "turn spine",
        "because": "secret-because-organ-svc-a-and-svc-b-wire-together",
        "cites": ["svc-a"],
        "named_at": "2026-12-20T00:00:00+00:00",
        "dig": "2026-12-20",
    }) + "\n", encoding="utf-8")
    (self_dir / "capacities.jsonl").write_text(json.dumps({
        "cap_id": "cap:s1",
        "sentence": "svc-a carries operational work cleanly on athena.",
        "because": "secret-because-capacity-text-must-never-appear",
        "cites": ["svc-a"],
        "at": "2026-12-20T00:00:00+00:00",
        "dig": "2026-12-20",
    }) + "\n", encoding="utf-8")
    (self_dir / "portrait.jsonl").write_text(json.dumps({
        "subject": "host:athena",
        "sentence": "athena runs svc-a and keeps the main bus loop alive.",
        "because": "secret-because-portrait-text-must-never-appear",
        "cites": ["svc-a"],
        "at": "2026-12-20T00:00:00+00:00",
        "dig": "2026-12-20",
    }) + "\n", encoding="utf-8")
    (self_dir / "reminiscence.jsonl").write_text(json.dumps({
        "note": "secret-reminiscence-hop-must-never-appear",
    }) + "\n", encoding="utf-8")

    target = tmp_path / "body_lens" / "atlas_latest.json"
    written = C.write_cache(_atlas(), target, self_dir=self_dir, include_words=True, now_root=tmp_path, writer="test")
    assert written.words is not None
    assert written.words.ledgers_status == "read"
    assert written.words.organ_names == {"organ:1111111111": "turn spine"}
    assert written.words.portrait_lines["host:athena"].startswith("athena runs svc-a")
    assert written.words.capacity_sentences["cap:s1"].startswith("svc-a carries")

    raw = target.read_text(encoding="utf-8")
    assert "turn spine" in raw
    assert "secret-because-organ" not in raw
    assert "secret-because-capacity" not in raw
    assert "secret-because-portrait" not in raw
    assert "secret-reminiscence-hop" not in raw

    # Daily archive stays structure-only (words=None)
    day_cache, why = CR.read_archive_day(target, "2026-12-26")
    assert why == "" and day_cache is not None and day_cache.words is None


# --- Orion, PR #6059 review 1 -------------------------------------------------------------------

def _word_ledgers(tmp_path: Path) -> Path:
    self_dir = _ledgers(tmp_path)
    (self_dir / "organ_names.jsonl").write_text(json.dumps({
        "organ_id": "organ:1111111111", "members": ["part:svc-a", "part:svc-b"], "name": "turn spine",
        "because": "x", "cites": ["svc-a"], "named_at": "2026-11-29T00:00:00+00:00", "dig": "d"}) + "\n")
    (self_dir / "capacities.jsonl").write_text(json.dumps({
        "cap_id": "cap:s1", "sentence": "a sentence of mine.", "because": "x", "cites": ["left-long-ago"],
        "at": "2026-11-17T00:00:00+00:00", "dig": "d"}) + "\n")
    return self_dir


def test_words_do_not_flicker_with_the_writer(tmp_path: Path):
    """Q1: the ticker owns the switch; a writer that says nothing about words follows the file."""
    self_dir = _word_ledgers(tmp_path)
    target = tmp_path / "body_lens" / "atlas_latest.json"

    def dig() -> CR.BodyLensCacheV1:
        return C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, writer="dig reminisce")

    assert dig().words is None  # nothing on disk yet: the ticker decides, not dig
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=True)
    assert dig().words.organ_names == {"organ:1111111111": "turn spine"}
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=False)
    assert dig().words is None  # and the switch stays off


def test_a_failed_rebuild_with_the_switch_off_drops_the_words(tmp_path: Path):
    """Q10: ``BODY_LENS_INCLUDE_WORDS=false`` takes the words down even when the live atlas cannot be built."""
    self_dir = _word_ledgers(tmp_path)
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=True)
    assert C.write_unread_receipt("timeout", target, include_words=True).words is not None
    receipt = C.write_unread_receipt("timeout", target, include_words=False)
    assert receipt.words is None and receipt.atlas is not None
    assert "turn spine" not in target.read_text()


def test_every_published_word_has_its_date_and_a_stale_line_gives_the_reason_only(tmp_path: Path):
    """Q7 and Q8."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    words = C.write_cache(_atlas(), target, self_dir=_word_ledgers(tmp_path), now_root=tmp_path,
                          include_words=True).words
    assert words.written_at == {"organ:1111111111": "2026-11-29T00:00:00+00:00",
                                "cap:s1": "2026-11-17T00:00:00+00:00"}
    assert words.capacity_sentences["cap:s1"] == "a sentence of mine."
    (stale,) = words.stale
    assert stale.id == "cap:s1" and stale.failed == "left-long-ago no longer holds S1"


def test_a_confirmation_outranks_the_rules_candidate_for_the_same_job():
    """Q5: the merge kept the first row, so Juniper's yes on a candidate was published as a bare candidate."""
    from orion.body_atlas.capacities import RoleEvidenceV1, read_capacities

    row = {"part_id": "part:svc-a", "role": "S3*"}
    reading = read_capacities(_atlas()).model_copy(update={
        "roles": [RoleEvidenceV1(**row, rule="R-census-reader", strength="candidate")],
        "confirmed": [RoleEvidenceV1(**row, rule="confirmed", strength="confirmed")]})
    assert [r.strength for r in C.strip_capacities(reading).roles] == ["confirmed"]


# --- the code review of 2026-12-29 ----------------------------------------------------------------

@pytest.mark.parametrize("ledger", ["organ_names.jsonl", "capacities.jsonl", "capacity_claims.jsonl", "portrait.jsonl"])
def test_one_torn_line_in_a_word_ledger_does_not_stop_the_publish(tmp_path: Path, ledger: str):
    self_dir = _word_ledgers(tmp_path)
    with (self_dir / ledger).open("ab") as fh:
        fh.write(b'{"name": "\xe2\x80')  # a write cut in the middle of a character
    target = tmp_path / "body_lens" / "atlas_latest.json"
    got = C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=True)
    assert target.exists() and got.words.ledgers_status == "partial" and ledger in got.words.ledgers_detail
    if ledger.startswith("capac"):  # nothing is called STALE for want of its evidence
        assert got.words.stale == [] and got.words.organ_names and got.capacities.ledgers_read is False


def test_an_unreadable_confirmations_file_never_publishes_a_rejected_claim(tmp_path: Path):
    self_dir = _word_ledgers(tmp_path)
    (tmp_path / "config" / "body_atlas").mkdir(parents=True)
    (tmp_path / "config" / "body_atlas" / "vsm_confirmed.yaml").write_text("rejected: [this is: not, a list of: roles")
    got = C.write_cache(_atlas(), tmp_path / "body_lens" / "atlas_latest.json", self_dir=self_dir, now_root=tmp_path,
                        include_words=True)
    assert got.words.organ_names and got.words.capacity_sentences == {} and got.words.stale == []
    assert "confirmations" in got.words.ledgers_detail
    assert got.capacities.ledgers_read is False
    assert {r.strength for r in got.capacities.roles} <= {"rule", "candidate"}


def test_a_stale_reason_never_quotes_what_only_the_because_said():
    atlas = _atlas()
    part = atlas.parts[0].name
    said = C._public_reason([f"{part}: dormant, not live", "docs/private/note.md: no such file in the repo",
                             "docs/said.md: no such file in the repo"], "I rest on docs/said.md.", atlas)
    assert part in said and "docs/said.md" in said and "private" not in said
    assert "something its reason cites: no such file in the repo" in said


# --- Orion, PR #6059 review 2 ---------------------------------------------------------------------

def _sources(atlas: BodyAtlasV1, **status: str) -> BodyAtlasV1:
    from orion.body_atlas.model import SourceReadV1

    names = {"docker": "live:docker ps (this host)", "postgres": "live:postgres pg_stat_user_tables"}
    reads = [SourceReadV1(name=names[k], origin="live", status=v) for k, v in status.items()]
    return atlas.model_copy(update={"sources": atlas.sources.model_copy(update={"reads": reads})})


def _portrait_line(self_dir: Path) -> None:
    (self_dir / "portrait.jsonl").write_text(json.dumps({
        "subject": "host:athena", "sentence": "athena runs svc-a and keeps the main bus loop alive.", "because": "x",
        "cites": ["svc-a"], "at": "2026-12-20T00:00:00+00:00", "dig": "d"}) + "\n", encoding="utf-8")


def test_a_blind_docker_read_never_calls_a_machine_line_stale(tmp_path: Path):
    """Q1: the ticker's container has no docker, so athena looked empty on every publish."""
    self_dir = _word_ledgers(tmp_path)
    _portrait_line(self_dir)
    unplaced = _atlas().model_copy(update={"flows": []})
    blind, _ = C.read_words(_sources(unplaced, docker="unread", postgres="read"), self_dir, now_root=tmp_path)
    assert blind.portrait_status["host:athena"] == "cannot be checked"
    assert blind.portrait_lines["host:athena"].startswith("athena runs svc-a")  # the sentence stays
    (row,) = blind.unchecked
    assert row.id == "host:athena" and "live:docker ps (this host) was not read" in row.failed
    assert [s.id for s in blind.stale] == ["cap:s1"]  # docker says nothing about a job: this one is really stale
    seen, _ = C.read_words(_sources(_atlas(), docker="read", postgres="read"), self_dir, now_root=tmp_path)
    assert seen.portrait_status["host:athena"] == "holds" and seen.unchecked == []


def test_a_machine_that_was_seen_and_changed_is_still_stale(tmp_path: Path):
    self_dir = _word_ledgers(tmp_path)
    _portrait_line(self_dir)
    atlas = _atlas()
    parts = [p.model_copy(update={"status": "dormant"}) if p.name == "svc-a" else p for p in atlas.parts]
    words, _ = C.read_words(_sources(atlas.model_copy(update={"parts": parts}), docker="read", postgres="read"),
                            self_dir, now_root=tmp_path)
    assert words.portrait_status["host:athena"] == "stale" and words.unchecked == []


def test_a_failed_check_on_a_read_without_postgres_is_not_stale(tmp_path: Path):
    words, _ = C.read_words(_sources(_atlas(), docker="read", postgres="unread"), _word_ledgers(tmp_path),
                            now_root=tmp_path)
    assert words.stale == [] and words.capacity_status["cap:s1"] == "cannot be checked"
    assert [(u.id, u.failed) for u in words.unchecked] == [
        ("cap:s1", "not read this time: live:postgres pg_stat_user_tables")]


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("broken", ["{", '{"schema_version": "from another build"}'])
def test_a_writer_that_cannot_read_the_file_follows_the_publish_log(tmp_path: Path, on: bool, broken: str):
    """Q3: a torn or skewed file made dig publish without the words, and nothing said so."""
    self_dir = _word_ledgers(tmp_path)
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=on)
    target.write_text(broken)
    C.write_unread_receipt("timeout", target, include_words=None)  # leaves the file; its line knows nothing of words
    assert C.last_publish(target.parent)["words_status"] == "unknown"
    got = C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, writer="dig reminisce")
    assert (got.words is not None) is on
    said = C.last_publish(target.parent)["words_detail"]
    assert "could not be read" in said and f"words were {'on' if on else 'off'}" in said


def test_a_switch_turned_off_over_an_unreadable_file_stays_off_for_the_next_writer(tmp_path: Path):
    self_dir = _word_ledgers(tmp_path)
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=True)
    target.write_text("{")
    C.write_unread_receipt("timeout", target, include_words=False)
    assert C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path).words is None


def test_a_name_no_organ_wears_is_listed_with_where_its_parts_went(tmp_path: Path):
    """Q5: the newest names sit on organs that are gone; the page must not look as if naming stopped."""
    self_dir = _word_ledgers(tmp_path)
    with (self_dir / "organ_names.jsonl").open("a") as fh:
        fh.write(json.dumps({"organ_id": "organ:9999999999", "name": "old loop", "because": "x", "cites": ["svc-a"],
                             "members": ["part:svc-a", "part:x", "part:y", "part:z"],
                             "named_at": "2026-12-01T00:00:00+00:00", "dig": "d"}) + "\n")
    words, _ = C.read_words(_atlas(), self_dir, now_root=tmp_path)
    assert words.organ_names == {"organ:1111111111": "turn spine"}
    (gone,) = words.unworn_names
    assert (gone.name, gone.written_at[:10], gone.parts_now_in) == ("old loop", "2026-12-01", ["organ:1111111111"])


def test_the_publish_log_says_what_words_went_up_without_quoting_them(tmp_path: Path):
    """Q6."""
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=_word_ledgers(tmp_path), now_root=tmp_path, include_words=True)
    line = C.last_publish(target.parent)["words_line"]
    assert line == ("1 organ names (0 more that no organ wears now); 1 capacity sentences; 0 portrait lines; "
                    "STALE: cap:s1; cannot be checked: none")
    assert "turn spine" not in (target.parent / "publishes.jsonl").read_text()


# --- the code review of ffcfcd3157 ----------------------------------------------------------------

def test_a_file_left_as_it_is_is_never_logged_as_no_words(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=_word_ledgers(tmp_path), now_root=tmp_path, include_words=True)
    target.write_text("{")
    C.write_unread_receipt("timeout", target, include_words=True)
    assert C.last_publish(target.parent)["words_line"].startswith("unknown")


def test_words_taken_down_while_another_writer_was_reading_stay_down(tmp_path: Path, monkeypatch):
    self_dir = _word_ledgers(tmp_path)
    target = tmp_path / "body_lens" / "atlas_latest.json"
    C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=True)
    real = C.read_words

    def slow(*a, **k):
        got = real(*a, **k)
        C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, include_words=False)  # the ticker
        return got

    monkeypatch.setattr(C, "read_words", slow)
    assert C.write_cache(_atlas(), target, self_dir=self_dir, now_root=tmp_path, writer="dig").words is None
    assert "turn spine" not in target.read_text()


def test_a_name_whose_parts_are_missing_says_when_the_read_was_blind(tmp_path: Path):
    self_dir = _word_ledgers(tmp_path)
    with (self_dir / "organ_names.jsonl").open("a") as fh:
        fh.write(json.dumps({"organ_id": "organ:9999999999", "name": "old loop", "because": "x", "cites": ["q"],
                             "members": ["part:q", "part:x"], "named_at": "2026-12-01T00:00:00+00:00",
                             "dig": "d"}) + "\n")
    blind, _ = C.read_words(_sources(_atlas(), postgres="unread"), self_dir, now_root=tmp_path)
    seen, _ = C.read_words(_sources(_atlas(), postgres="read"), self_dir, now_root=tmp_path)
    assert blind.unworn_names[0].parts_now_in == [] and "live:postgres" in blind.unworn_names[0].blind
    assert seen.unworn_names[0].blind == ""


# --- Orion, PR #6059 review 3 ---------------------------------------------------------------------

def test_a_line_that_cannot_be_checked_says_when_it_was_last_checked_and_by_whom(tmp_path: Path):
    """Q1: dig sees athena once a day, the ticker never does, and the file is whoever wrote last."""
    from orion.body_atlas.lenses import unchecked_rows

    self_dir = _word_ledgers(tmp_path)
    _portrait_line(self_dir)
    target = tmp_path / "body_lens" / "atlas_latest.json"

    def publish(as_of: str, atlas: BodyAtlasV1, writer: str, **reads: str) -> CR.CachedWordsV1:
        return C.write_cache(_sources(atlas.model_copy(update={"as_of": as_of}), **reads), target, self_dir=self_dir,
                             now_root=tmp_path, include_words=True, writer=writer).words

    unplaced = _atlas().model_copy(update={"flows": []})
    first = publish("2026-12-26T01:00:00+00:00", unplaced, "ticker", docker="unread", postgres="read")
    assert unchecked_rows(first)[0]["last_check"] == "no check that could tell is on record"
    publish("2026-12-26T14:28:00+00:00", _atlas(), "dig reminisce", docker="read", postgres="read")
    for hour in ("18", "23"):  # carried over more than one blind publish
        words = publish(f"2026-12-26T{hour}:00:00+00:00", unplaced, "ticker", docker="unread", postgres="read")
        assert unchecked_rows(words)[0]["last_check"] == "it held at 2026-12-26T14:28Z, on the atlas read by dig reminisce"
    rewritten = (self_dir / "portrait.jsonl").read_text().replace("2026-12-20T", "2026-12-26T")
    (self_dir / "portrait.jsonl").write_text(rewritten)
    words = publish("2026-12-26T23:30:00+00:00", unplaced, "ticker", docker="unread", postgres="read")
    assert "no check" in unchecked_rows(words)[0]["last_check"]  # a new line has never been checked here


def test_a_machine_line_that_rests_on_a_declared_list_says_so(tmp_path: Path):
    """Q2: pan-1 and circe hold because a service list says what runs there; nothing saw it."""
    from orion.body_atlas.lenses import LensSpecV1, build_lens

    self_dir = _word_ledgers(tmp_path)
    _portrait_line(self_dir)
    atlas = _atlas()
    declared = atlas.model_copy(update={"flows": [
        atlas.flows[0].model_copy(update={"evidence": ["declared_placement"]})]})
    spec = LensSpecV1(rung="portrait", projection="structure")
    for body, said in ((declared, ["host:athena"]), (atlas, [])):
        words, _ = C.read_words(body, self_dir, now_root=tmp_path)
        assert words.portrait_status["host:athena"] == "holds" and words.declared_only == said
        node = next(n for n in build_lens(body, spec, words=words).nodes if n.id == "host:athena")
        assert ("declared, not observed" in node.facts.get("evidence", "")) is bool(said)
        assert ("not observed: host:athena" in C.words_line(words)) is bool(said)


def test_the_log_the_page_and_the_check_name_the_same_blind_spots(tmp_path: Path):
    """Q3: a declared source that failed was in the log and on the page, but did not stop a STALE."""
    from orion.body_atlas.lenses import unread_of
    from orion.body_atlas.model import SourceReadV1

    reads = [SourceReadV1(name="declared:node_catalog", origin="declared", status="unread"),
             SourceReadV1(name="declared:old", origin="declared", status="absent")]
    atlas = _atlas()
    atlas = atlas.model_copy(update={"sources": atlas.sources.model_copy(update={"reads": reads})})
    target = tmp_path / "body_lens" / "atlas_latest.json"
    words = C.write_cache(atlas, target, self_dir=_word_ledgers(tmp_path), now_root=tmp_path, include_words=True).words
    assert C.last_publish(target.parent)["sources_not_read"] == [u.source for u in unread_of(atlas)] == [
        "declared:node_catalog"]
    assert words.stale == [] and "declared:node_catalog" in words.unchecked[0].failed


def test_a_later_failure_is_not_hidden_and_an_unreadable_ledger_keeps_the_stamps(tmp_path: Path):
    """Code review: the stamp kept only passes, and one unreadable ledger erased them all."""
    from orion.body_atlas.lenses import unchecked_rows

    self_dir = _word_ledgers(tmp_path)
    _portrait_line(self_dir)
    target = tmp_path / "body_lens" / "atlas_latest.json"
    full, blind = {"docker": "read", "postgres": "read"}, {"docker": "unread", "postgres": "read"}
    quiet = [p.model_copy(update={"status": "dormant"}) if p.name == "svc-a" else p for p in _atlas().parts]

    def publish(hour: str, reads: dict, **over) -> CR.CachedWordsV1:
        atlas = _atlas().model_copy(update={"as_of": f"2026-12-26T{hour}:00:00+00:00", **over})
        return C.write_cache(_sources(atlas, **reads), target, self_dir=self_dir, now_root=tmp_path,
                             include_words=True, writer="w").words

    publish("04", full)
    assert publish("05", full, parts=quiet).portrait_status["host:athena"] == "stale"
    good = (self_dir / "capacities.jsonl").read_bytes()
    (self_dir / "capacities.jsonl").write_bytes(b"\xff\xfe\x80")
    assert publish("06", blind, flows=[]).portrait_status == {}
    (self_dir / "capacities.jsonl").write_bytes(good)
    (row,) = unchecked_rows(publish("07", blind, flows=[]))
    assert row["id"] == "host:athena" and row["last_check"].startswith("it failed at 2026-12-26T05:00Z")
