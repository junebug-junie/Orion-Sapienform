"""Recall cites named self ledgers (issue #4546). Query-matched, capped, read-only."""
from __future__ import annotations

import json
from pathlib import Path

from orion.core.contracts.recall import MemoryBundleV1

from app.self_ledger import HEADER, LINE_MAX_CHARS, NAMED_LEDGERS, recall_cites
from app.worker import _add_self_ledger_cites


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _hop(**over) -> dict:
    row = {
        "schema_version": "reminiscence_hop.v1",
        "hop_id": "rm:2026-11-21:what_it_was:aaa111",
        "episode": "2026-11-21",
        "hop": "what_it_was",
        "period_start": "2025-06-24",
        "period_end": "2025-06-30",
        "note": "The first week held a bus and a handful of services, nothing that remembered a day.",
        "because": ["repo"],
        "claims": [],
        "written_at": "2026-11-21T10:00:00+00:00",
    }
    row.update(over)
    return row


def test_named_ledgers_are_an_explicit_list_not_a_glob():
    # Filenames live on the reader and in the partition test, not here: this file
    # must not itself become a grep hit for a ledger name.
    assert len(NAMED_LEDGERS) == 10
    assert len(set(NAMED_LEDGERS)) == 10
    assert all(name.endswith(".jsonl") for name in NAMED_LEDGERS)


def test_a_matching_hop_is_cited_with_its_id(tmp_path: Path):
    ledger = NAMED_LEDGERS[7]
    _write(tmp_path / ledger, [_hop()])
    found = recall_cites("what did the first week of the bus look like", self_dir=tmp_path)
    assert found.chosen, found.debug
    assert found.chosen[0].record_id == "rm:2026-11-21:what_it_was:aaa111"
    assert found.chosen[0].ledger == "reminiscence"
    assert "rm:2026-11-21:what_it_was:aaa111" in found.rendered
    assert HEADER in found.rendered
    assert "stored, not re-checked" in found.rendered
    assert "first week held a bus" in found.rendered


def test_a_query_with_no_shared_word_injects_nothing(tmp_path: Path):
    _write(tmp_path / NAMED_LEDGERS[7], [_hop()])
    found = recall_cites("purple elephants dancing sideways", self_dir=tmp_path)
    assert found.chosen == []
    assert found.rendered == ""
    assert found.debug["matched"] == 0


def test_short_or_empty_query_injects_nothing(tmp_path: Path):
    _write(tmp_path / NAMED_LEDGERS[7], [_hop()])
    assert recall_cites("ok", self_dir=tmp_path).chosen == []
    assert recall_cites("", self_dir=tmp_path).debug["skipped"] == "no_content_tokens"


def test_a_superseded_hop_is_not_cited(tmp_path: Path):
    old = _hop()
    new = _hop(hop_id="rm:2026-11-21:what_it_was:bbb222",
               note="The first week held a bus, a handful of services, and a rewritten look back.",
               supersedes=old["hop_id"], written_at="2026-11-22T10:00:00+00:00")
    _write(tmp_path / NAMED_LEDGERS[7], [old, new])
    found = recall_cites("rewritten look back at the first week", self_dir=tmp_path)
    ids = [c.record_id for c in found.chosen]
    assert "rm:2026-11-21:what_it_was:bbb222" in ids
    assert "rm:2026-11-21:what_it_was:aaa111" not in ids


def test_max_lines_caps_the_dump(tmp_path: Path):
    rows = [
        _hop(hop_id=f"rm:2026-11-21:what_it_was:{i:06x}",
             note=f"Week {i} held a bus and a handful of services that remembered nothing yet.")
        for i in range(6)
    ]
    # live() keys by (episode, hop), so give each row its own episode day
    for i, row in enumerate(rows):
        row["episode"] = f"2026-11-{10+i:02d}"
        row["hop_id"] = f"rm:{row['episode']}:what_it_was:{i:06x}"
    _write(tmp_path / NAMED_LEDGERS[7], rows)
    found = recall_cites("bus handful of services remembered", self_dir=tmp_path, max_lines=3)
    assert len(found.chosen) == 3
    assert found.debug["matched"] >= 3


def test_body_snapshot_cites_counts_not_the_parts_map(tmp_path: Path):
    snap = {
        "schema_version": NAMED_LEDGERS[8].replace(".jsonl", ".v1"),
        "episode": "2026-11-21",
        "taken_at": "2026-11-21T10:00:00+00:00",
        "atlas_as_of": "2026-11-21T09:00:00+00:00",
        "parts": {"part:secret-service-xyz": "live", "part:other": "dormant"},
        "organs": [{"organ_id": "organ:abc", "name": "bus", "members": ["part:secret-service-xyz"]}],
    }
    _write(tmp_path / NAMED_LEDGERS[8], [snap])
    found = recall_cites("body snapshot organs parts", self_dir=tmp_path)
    assert found.chosen
    assert "secret-service-xyz" not in found.rendered
    assert "2 parts" in found.rendered
    assert "1 organs" in found.rendered


def test_missing_dir_is_skipped_not_a_crash(tmp_path: Path):
    found = recall_cites("first week bus", self_dir=tmp_path / "no-such")
    assert found.chosen == []
    assert found.debug["skipped"] == "missing_dir"


def test_reader_does_not_write_the_ledger(tmp_path: Path):
    path = tmp_path / NAMED_LEDGERS[7]
    _write(path, [_hop()])
    before = path.read_bytes()
    recall_cites("first week bus services", self_dir=tmp_path)
    assert path.read_bytes() == before


def test_portrait_line_is_cited_when_the_query_matches(tmp_path: Path):
    _write(tmp_path / NAMED_LEDGERS[4], [{
        "subject": "whole",
        "sentence": "I am a mind whose memory lives in named stores on athena.",
        "because": "capacity sentences hold",
        "cites": ["cap:s1"],
        "at": "2026-11-06T12:00:00+00:00",
        "dig": "portrait",
    }])
    found = recall_cites("whose memory lives in named stores", self_dir=tmp_path)
    assert found.chosen
    assert found.chosen[0].ledger == "portrait"
    assert found.chosen[0].record_id == "whole"


def test_a_long_line_shows_the_word_that_matched(tmp_path: Path):
    # A plain front cap hid the matching word, so the cite did not show why it was chosen.
    long_note = "Plain opening words fill the front of this page. " * 12 + "Then the furnace went quiet at last."
    _write(tmp_path / NAMED_LEDGERS[7], [_hop(note=long_note)])
    for query in ("when did the furnace stop", "last"):
        found = recall_cites(query, self_dir=tmp_path)
        assert len(found.chosen) == 1
        assert "furnace went quiet at last" in found.chosen[0].text
        assert found.chosen[0].text.startswith("…")
        assert len(found.chosen[0].text) <= LINE_MAX_CHARS


def test_an_import_failure_on_an_old_image_does_not_cost_the_turn(monkeypatch):
    import asyncio
    import sys

    monkeypatch.setitem(sys.modules, "app.self_ledger", None)
    bundle = MemoryBundleV1(rendered="thread")
    debug = asyncio.run(_add_self_ledger_cites(bundle, query_text="first week bus", corr_id="t2"))
    assert debug["skipped"].startswith("error:")
    assert bundle.rendered == "thread"


def test_max_lines_zero_silences_the_lane(tmp_path: Path):
    _write(tmp_path / NAMED_LEDGERS[7], [_hop()])
    found = recall_cites("first week bus services", self_dir=tmp_path, max_lines=0)
    assert found.chosen == []
    assert found.rendered == ""


def test_worker_appends_cites_to_the_bundle(tmp_path: Path, monkeypatch):
    import asyncio
    from app import worker

    _write(tmp_path / NAMED_LEDGERS[7], [_hop()])
    monkeypatch.setattr(worker.settings, "RECALL_SELF_LEDGER_DIR", str(tmp_path))
    monkeypatch.setattr(worker.settings, "RECALL_SELF_LEDGER_MAX_LINES", 3)
    bundle = MemoryBundleV1(rendered="thread")
    debug = asyncio.run(_add_self_ledger_cites(bundle, query_text="first week bus services", corr_id="t1"))
    assert debug.get("injected") == 1
    assert HEADER in (bundle.rendered or "")
    assert any(i.source == "self_ledger" for i in bundle.items)
    assert "note" not in debug
    assert all("first week" not in str(v) for v in debug.values())
