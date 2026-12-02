"""The blind-label check: sampling, label validation, freeze-before-detector order, aggregates only.

No DB: reply text is supplied by a monkeypatched ``_texts``. The real private fixture
(``~/.orion/evals/voice_mirror/labels/<hash>.jsonl``) is absent in CI, so that test skips and says so.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_voice_habit_labels as cvl  # noqa: E402
from orion.personality.voice_habits import load_quality  # noqa: E402

MON = datetime(2026, 10, 5, 12, tzinfo=timezone.utc)


def _cands(weeks: int, per_week: int):
    return [
        {"correlation_id": f"w{w}-r{r}", "created_at": MON + timedelta(days=7 * w + r % 6)}
        for w in range(weeks)
        for r in range(per_week)
    ]


def test_select_sample_is_seeded_and_mixes_weeks() -> None:
    cands = _cands(weeks=4, per_week=30)
    a = cvl.select_sample(cands, n=60, seed=4096)
    b = cvl.select_sample(list(reversed(cands)), n=60, seed=4096)
    assert a == b and len(a) == 60 and len(set(a)) == 60
    per_week = {w: sum(1 for x in a if x.startswith(f"w{w}-")) for w in range(4)}
    assert per_week == {0: 15, 1: 15, 2: 15, 3: 15}
    assert cvl.select_sample(cands, n=60, seed=1) != a


def test_select_sample_fills_from_larger_weeks_when_one_is_short() -> None:
    cands = _cands(weeks=1, per_week=3) + [
        {"correlation_id": f"big-{i}", "created_at": MON + timedelta(days=7)} for i in range(100)
    ]
    picked = cvl.select_sample(cands, n=20, seed=4096)
    assert len(picked) == 20 and sum(1 for x in picked if x.startswith("w0-")) == 3


def test_sample_hash_ignores_order() -> None:
    assert cvl.sample_hash(["b", "a"]) == cvl.sample_hash(["a", "b"]) != cvl.sample_hash(["a"])


def _label(cid, value=True, cert=0.9, **extra):
    return {"correlation_id": cid, "contrast_not": value, "contrast_not_certainty": cert, **extra}


@pytest.mark.parametrize(
    "labels, err",
    [
        ([_label("a")], "no label"),
        ([_label("a"), _label("b"), _label("z")], "outside the sample"),
        ([_label("a"), _label("a"), _label("b")], "two labels"),
        ([_label("a", value="yes"), _label("b")], "true or false"),
        ([_label("a", cert=1.5), _label("b")], "certainty"),
        ([_label("a", cert=True), _label("b")], "certainty"),
        ([_label("a", note="x" * 65), _label("b")], "free text"),
        ({"a": 1}, "JSON list"),
    ],
)
def test_validate_labels_rejects(labels, err) -> None:
    with pytest.raises(ValueError, match=err):
        cvl.validate_labels(labels, ["a", "b"])


def test_least_certain_orders_by_certainty_then_id() -> None:
    labels = cvl.validate_labels(
        [_label("c", cert=0.5), _label("a", cert=0.5), _label("b", cert=0.95), _label("d", cert=0.2)],
        ["a", "b", "c", "d"],
    )
    got = [x["correlation_id"] for x in cvl.least_certain(labels, k=3)]
    assert got == ["d", "a", "c"]


@pytest.fixture()
def private_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    texts = {
        "a": "That is a choice, not a rule. More words follow here.",
        "b": "Plain reply with nothing special in it at all.",
        "c": "No, not yet. Later.",
    }
    monkeypatch.setattr(cvl, "_texts", lambda ids: {i: texts[i] for i in ids if i in texts})
    ids = ["a", "b", "c"]
    h = cvl.sample_hash(ids)
    sample = {"sample_hash": h, "rule": "test rule", "seed": 1, "ids": ids}
    cvl._write_private(cvl._sample_path(h), json.dumps(sample))
    labels_file = tmp_path / "in.json"
    labels_file.write_text(
        json.dumps([_label("a", True, 0.95), _label("b", False, 0.9), _label("c", False, 0.4)])
    )
    return tmp_path, h, labels_file


def _ns(**kw):
    import argparse

    return argparse.Namespace(**kw)


def test_freeze_then_check_writes_aggregates_only(private_root, capsys) -> None:
    root, h, labels_file = private_root
    assert cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="blind test")) == 0
    spot = next((root / "voice_mirror").glob("spot_check_*.md"))
    assert "correlation_id `c`" in spot.read_text()  # least certain first
    assert oct(spot.stat().st_mode & 0o777) == "0o600"
    out = root / "quality.json"
    assert cvl.cmd_check(_ns(sample_hash=h, write_quality=str(out), host="testhost")) == 0
    rec = json.loads(out.read_text())
    # "No, not yet." is detected but labeled no: one false positive, by design visible.
    assert rec["habits"]["contrast_not"] == {
        "tp": 1, "fp": 1, "fn": 0, "tn": 1, "precision": 0.5, "recall": 1.0, "passes": False,
    }
    assert rec["sample"]["sample_sha256"] == h and rec["checked_on_host"] == "testhost"
    blob = json.dumps(rec)
    assert "choice" not in blob and "Plain reply" not in blob


def test_freeze_refused_after_a_detector_run(private_root) -> None:
    _, h, labels_file = private_root
    cvl.record_detector_run(h, datetime.now(timezone.utc).isoformat())
    with pytest.raises(SystemExit, match="detector run"):
        cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))


def test_freeze_refuses_overwrite(private_root) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    with pytest.raises(SystemExit, match="already frozen"):
        cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))


def test_check_refuses_labels_finished_after_first_detector_run(private_root) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    # Pretend a detector ran before the labels were finished.
    cvl.record_detector_run(h, "2000-01-01T00:00:00+00:00")
    with pytest.raises(SystemExit, match="after the first detector run"):
        cvl.cmd_check(_ns(sample_hash=h, write_quality=None, host="h"))


def test_first_detector_run_is_kept() -> None:
    assert cvl.labels_frozen_before("2026-12-02T10:00:00+00:00", None)
    assert cvl.labels_frozen_before("2026-12-02T10:00:00+00:00", "2026-12-02T11:00:00+00:00")
    assert not cvl.labels_frozen_before("2026-12-02T12:00:00+00:00", "2026-12-02T11:00:00+00:00")


def test_private_fixture_reproduces_committed_counts() -> None:
    """Runs only on the host that holds the private label fixture; skips (and says so) in CI."""
    record = load_quality()
    if not record:
        pytest.skip("no committed voice_habits_quality.json")
    h = record["sample"]["sample_sha256"]
    if not cvl._labels_path(h).exists():
        pytest.skip(f"private label fixture for {h[:12]} is not on this host (expected in CI)")
    meta, labels = cvl.load_labels(h)
    assert meta["finished_at"] == record["labels"]["finished_at"]
    assert len(labels) == record["sample"]["n"]
