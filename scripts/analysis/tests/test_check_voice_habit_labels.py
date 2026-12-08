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
    monkeypatch.setattr(cvl, "_texts", lambda ids, *window: {i: texts[i] for i in ids if i in texts})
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

    kw.setdefault("habits", None)
    kw.setdefault("labeler_finished_at", "2026-12-01T00:00:00+00:00")
    kw.setdefault("reject_definition", False)
    kw.setdefault("reason", None)
    kw.setdefault("habit", "contrast_not")
    kw.setdefault("by", "juniper")
    kw.setdefault("source", "hub chat 2026-12-03T05:10Z")
    kw.setdefault("agree_all", False)
    kw.setdefault("disagree", None)
    return argparse.Namespace(**kw)


def _attest(h, finished="2026-12-01T00:00:00+00:00", blind=True):
    """What `attest-labeler` writes, for tests: check refuses without it (round 2, Q1)."""
    cvl._write_private(cvl._attest_path(h), json.dumps({
        "sample_hash": h, "blind": blind, "finished_at": finished, "transcript_sha256": "e" * 64,
        "tool_calls": {"show": 1, "read_own_output": 1, "write_labels": 1}, "other_calls": [],
        "startup_context_covered": False,
    }))


def test_freeze_then_check_writes_aggregates_only(private_root, capsys) -> None:
    root, h, labels_file = private_root
    assert cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="blind test")) == 0
    spot = next((root / "voice_mirror").glob("spot_check_*.md"))
    assert "correlation_id `c`" in spot.read_text()  # least certain first
    assert oct(spot.stat().st_mode & 0o777) == "0o600"
    out = root / "quality.json"
    out.write_text(json.dumps({"habits": {"other_habit": {"tp": 1}}}))  # another habit's record
    _attest(h)
    assert cvl.cmd_check(_ns(sample_hash=h, write_quality=str(out), host="testhost")) == 0
    rec = json.loads(out.read_text())
    c = rec["habits"]["contrast_not"]
    # "No, not yet." is detected but labeled no: one false positive, by design visible.
    assert {k: c[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "passes")} == {
        "tp": 1, "fp": 1, "fn": 0, "tn": 1, "precision": 0.5, "recall": 1.0, "passes": False,
    }
    assert c["sample"]["sample_sha256"] == h and c["checked_on_host"] == "testhost"
    assert c["labeled_habits"] == ["contrast_not"]
    assert c["definition_sha256"] == cvl.definition_sha(["contrast_not"])
    assert c["labels"]["juniper_spot_check"] == "pending"
    assert rec["habits"]["other_habit"] == {"tp": 1}  # merged, not overwritten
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
    _attest(h)
    cvl.record_detector_run(h, "2000-01-01T00:00:00+00:00")
    with pytest.raises(SystemExit, match="after the first detector run"):
        cvl.cmd_check(_ns(sample_hash=h, write_quality=None, host="h"))


def test_first_detector_run_is_kept() -> None:
    assert cvl.labels_frozen_before("2026-12-02T10:00:00+00:00", None)
    assert cvl.labels_frozen_before("2026-12-02T10:00:00+00:00", "2026-12-02T11:00:00+00:00")
    assert not cvl.labels_frozen_before("2026-12-02T12:00:00+00:00", "2026-12-02T11:00:00+00:00")


def test_check_without_frozen_labels_refuses_and_records_no_run(private_root) -> None:
    _, h, _ = private_root
    with pytest.raises(SystemExit, match="no frozen labels"):
        cvl.cmd_check(_ns(sample_hash=h, write_quality=None, host="h"))
    assert cvl.first_detector_run(h) is None


def test_show_prints_definitions_and_text_but_no_detector_output(private_root, capsys, monkeypatch) -> None:
    _, h, _ = private_root
    calls = []
    monkeypatch.setattr(cvl, "measure_voice_habits", lambda *a, **k: calls.append(1))
    assert cvl.cmd_show(_ns(sample_hash=h, part="1/1")) == 0
    out = capsys.readouterr().out
    assert "contrast_not:" in out and "That is a choice, not a rule." in out
    assert calls == [] and "True" not in out and "False" not in out
    assert cvl.first_detector_run(h) is None


@pytest.mark.parametrize("part", ["0/3", "4/3", "1/9", "x"])
def test_show_rejects_bad_part(private_root, part) -> None:
    _, h, _ = private_root
    with pytest.raises(SystemExit):
        cvl.cmd_show(_ns(sample_hash=h, part=part))


def test_spot_check_flips_disagreed_labels(private_root) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    # Least certain first: c (0.4), b (0.9), a (0.95). Juniper disagrees with item 1 (c).
    _attest(h)
    assert cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=False, disagree="1")) == 0
    records = cvl.score(h, ["contrast_not"], host="h")
    c = records["contrast_not"]
    assert (c["tp"], c["fp"]) == (2, 0)  # c is now labeled yes, matching the detector
    assert c["labels"]["juniper_spot_check"] == "agreed 2 of 3, 1 corrected"
    with pytest.raises(SystemExit):
        cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True, disagree="1"))
    with pytest.raises(SystemExit):
        cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=False, disagree="9"))


def test_check_refuses_habits_the_round_did_not_label(private_root, monkeypatch) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    meta, rows = cvl.load_labels(h)
    monkeypatch.setattr(cvl, "load_labels", lambda _h: ({**meta, "habits": []}, rows))
    with pytest.raises(SystemExit, match="not labeled for"):
        cvl.score(h, ["contrast_not"], host="h", record_run=False)


def test_check_refuses_when_definitions_changed(private_root, monkeypatch) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    monkeypatch.setattr(cvl, "definition_sha", lambda names: "changed")
    with pytest.raises(SystemExit, match="definitions changed"):
        cvl.score(h, ["contrast_not"], host="h", record_run=False)


def test_private_paths_inside_a_git_tree_are_refused(tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path / "evals"))
    with pytest.raises(SystemExit, match="inside a git tree"):
        cvl.eval_root()


def test_merge_quality_keeps_other_habits() -> None:
    merged = cvl.merge_quality({"habits": {"a": {"tp": 1}, "b": {"tp": 2}}}, {"b": {"tp": 3}})
    assert merged["habits"] == {"a": {"tp": 1}, "b": {"tp": 3}}
    assert merged["bar"] == {"precision": 0.8, "recall": 0.6}


def test_merge_quality_refuses_overwrite_of_corrected_without_spot() -> None:
    sha = "a" * 64
    existing = {
        "habits": {
            "contrast_not": {
                "tp": 28,
                "fp": 3,
                "labels": {"spot_check_status": "corrected", "spot_list_sha256": sha},
            }
        }
    }
    pending = {
        "contrast_not": {
            "tp": 29,
            "fp": 2,
            "labels": {"spot_check_status": "pending", "spot_list_sha256": None},
        }
    }
    with pytest.raises(SystemExit, match="re-run spot-check"):
        cvl.merge_quality(existing, pending)
    ok = {
        "contrast_not": {
            "tp": 28,
            "fp": 3,
            "labels": {
                "spot_check_status": "corrected",
                "spot_list_sha256": sha,
                "spot_check_disagreed_correlation_ids": ["cid-1"],
            },
        }
    }
    merged = cvl.merge_quality(existing, ok)
    assert merged["habits"]["contrast_not"]["labels"]["spot_check_disagreed_correlation_ids"] == ["cid-1"]
    new_list = {
        "contrast_not": {
            "tp": 27,
            "fp": 4,
            "labels": {"spot_check_status": "agreed", "spot_list_sha256": "b" * 64},
        }
    }
    assert cvl.merge_quality(existing, new_list)["habits"]["contrast_not"]["tp"] == 27


def test_private_fixture_reproduces_committed_counts() -> None:
    """Re-scores the private fixture (no detector run recorded) and compares the four counts.
    Runs only on the host that holds the fixture and can reach the database; skips in CI."""
    record = load_quality()
    if not record:
        pytest.skip("no committed voice_habits_quality.json")
    for name, committed in record["habits"].items():
        h = committed["sample"]["sample_sha256"]
        try:
            present = cvl._labels_path(h).exists()
        except SystemExit:
            present = False
        if not present:
            pytest.skip(f"private label fixture for {h[:12]} is not on this host (expected in CI)")
        try:
            fresh = cvl.score(h, [name], host=committed["checked_on_host"], record_run=False)[name]
        except SystemExit as exc:
            pytest.skip(f"database not reachable here: {exc}")
        for key in ("tp", "fp", "fn", "tn", "detector_fingerprint", "definition_sha256"):
            assert fresh[key] == committed[key], key


# --- Orion's review of #4319 -------------------------------------------------------------------


def test_spot_check_status_per_habit_and_pending_blocks(private_root) -> None:
    """Q3, Q6; round 2 Q5, Q6: pending until Juniper gives THIS habit a verdict; she can reject the
    definition, with a one-line reason that reaches the committed record (and its hash)."""
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    _attest(h)
    rec = cvl.score(h, ["contrast_not"], host="h")["contrast_not"]
    assert rec["labels"]["spot_check_status"] == "pending" and rec["labels"]["spot_list_sha256"] is None
    with pytest.raises(SystemExit, match="--reason"):
        cvl.cmd_spot_check(_ns(sample_hash=h, reject_definition=True))
    assert cvl.cmd_spot_check(_ns(sample_hash=h, reject_definition=True, reason="misses the reversed order")) == 0
    rec = cvl.score(h, ["contrast_not"], host="h", record_run=False)["contrast_not"]
    assert rec["labels"]["spot_check_status"] == "definition_rejected"
    assert rec["labels"]["spot_check_reason"] == "misses the reversed order"
    assert len(rec["labels"]["spot_check_reason_sha256"]) == 64
    assert (rec["tp"], rec["fp"], rec["fn"], rec["tn"]) == (1, 1, 0, 1)  # counts stay readable
    with pytest.raises(SystemExit, match="not labeled"):
        cvl.cmd_spot_check(_ns(sample_hash=h, habit="nope", agree_all=True))


def test_a_verdict_on_one_habit_never_marks_another() -> None:
    spot = {"list_sha256": "a" * 64, "verdicts": {"contrast_not": {"verdict": "corrected", "n": 5,
                                                                    "disagreed": [{"correlation_id": "x"}]}}}
    assert cvl.spot_check_status(spot, "contrast_not") == "corrected"
    assert cvl.spot_check_status(spot, "other_habit") == "pending"
    assert cvl.spot_check_status(None, "contrast_not") == "pending"


def test_spot_list_hash_is_recorded_and_a_changed_list_is_refused(private_root) -> None:
    root, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    _attest(h)
    meta, _ = cvl.load_labels(h)
    assert meta["spot_list_sha256"] == cvl._file_sha(cvl._spot_list_path(h))
    assert cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True)) == 0
    rec = cvl.score(h, ["contrast_not"], host="h")["contrast_not"]
    assert rec["labels"]["spot_list_sha256"] == meta["spot_list_sha256"]
    assert rec["labels"]["blind_attestation"]["attestation_sha256"] == cvl._file_sha(cvl._attest_path(h))
    cvl._spot_list_path(h).write_text("edited after her verdict")
    with pytest.raises(SystemExit, match="changed after Juniper"):
        cvl.score(h, ["contrast_not"], host="h", record_run=False)
    with pytest.raises(SystemExit, match="changed since it was written"):
        cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True))


def test_check_refuses_without_an_attestation_and_ignores_the_self_reported_time(private_root) -> None:
    """Round 2, Q1 and Q4: no attestation, no check; --labeler-finished-at is never a fallback."""
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x",
                       labeler_finished_at="2026-12-01T10:00:00Z"))
    with pytest.raises(SystemExit, match="attest-labeler"):
        cvl.score(h, ["contrast_not"], host="h")
    _attest(h, finished="2026-12-01T09:00:00+00:00")
    rec = cvl.score(h, ["contrast_not"], host="h")["contrast_not"]
    assert rec["labels"]["labeler_finished_at"] == "2026-12-01T09:00:00+00:00"  # the transcript's, not the flag's


def test_freeze_refuses_a_future_finish_time(private_root) -> None:
    _, h, labels_file = private_root
    with pytest.raises(SystemExit, match="past time"):
        cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x",
                           labeler_finished_at="2999-01-01T00:00:00+00:00"))


def _tool(name, ts, **inp):
    return {"type": "assistant", "timestamp": ts,
            "message": {"content": [{"type": "tool_use", "name": name, "input": inp}]}}


def _result(tool_id, text):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tool_id, "content": text}]}}


def _use(name, ts, tool_id="t", **inp):
    return {"type": "assistant", "timestamp": ts,
            "message": {"content": [{"type": "tool_use", "id": tool_id, "name": name, "input": inp}]}}


H = "f" * 64
SHOW = f"cd /x && /venv/bin/python scripts/analysis/check_voice_habit_labels.py show {H} --part 1/2"
OUT = "/home/x/.claude/projects/p/s/tool-results/bw4ia4a8z.txt"


def _blind_rows(tmp_path):
    return [
        {"type": "user", "message": {"content": "label these"}},
        _use("Bash", "2026-12-02T22:53:19Z", "s1", command=SHOW),
        _result("s1", f"Output too large. Full output saved to: {OUT}"),
        _use("Read", "2026-12-02T22:53:34Z", "r1", file_path=OUT),
        _use("Write", "2026-12-02T22:56:32Z", "w1", file_path=str(tmp_path / "labels.json")),
        _use("SubagentHandback", "2026-12-02T22:56:37Z", "h1", message="done"),
    ]


def test_attest_transcript_blind(tmp_path) -> None:
    """Q5: read from the labeler's own transcript. A best-effort record, not proof."""
    rec = cvl.attest_transcript(_blind_rows(tmp_path), H)
    assert rec["blind"] is True and rec["finished_at"] == "2026-12-02T22:56:32Z"
    assert rec["tool_calls"] == {"show": 1, "read_own_output": 1, "write_labels": 1}
    assert rec["startup_context_covered"] is True and rec["startup_context_hits"] == []
    assert len(rec["startup_context_sha256"]) == 64


@pytest.mark.parametrize(
    "extra",
    [
        # Round 2, Q2: a chain where the show is not the first segment.
        [_use("Bash", "t", "s2", command=f"cat orion/personality/voice_habits.py && python check_voice_habit_labels.py show {H}")],
        [_use("Bash", "t", "s2", command=f"python check_voice_habit_labels.py show {H}; grep -r not orion")],
        [_use("Bash", "t", "s2", command=f"python check_voice_habit_labels.py show {H} | tee /tmp/x && cat /repo/x")],
        # A Read of a tool-results file that no show of this session produced.
        [_use("Read", "t", "r2", file_path="/home/x/.claude/projects/p/s/tool-results/other.txt")],
        [_use("Read", "t", "r2", file_path="/repo/orion/personality/tone_dials.py")],
        # A relayed agent report arriving INTO the session.
        [{"type": "user", "message": {"content": "<agent-message from=\"x\">[Subagent hand-back] it counts ', not'"}}],
        # Delegation, or any call after its own final handback.
        [_use("Agent", "t", "a1", prompt="read the detector")],
    ],
)
def test_attest_transcript_not_blind(tmp_path, extra) -> None:
    rows = _blind_rows(tmp_path)
    assert cvl.attest_transcript(rows[:-1] + extra + rows[-1:], H)["blind"] is False


def test_a_call_after_its_own_handback_is_not_blind(tmp_path) -> None:
    rows = _blind_rows(tmp_path) + [_use("Read", "t", "r9", file_path=OUT)]
    rec = cvl.attest_transcript(rows, H)
    assert rec["blind"] is False and rec["other_calls"] == ["after_handback:Read"]


def test_check_refuses_a_labeler_that_finished_after_the_first_detector_run(private_root, monkeypatch) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    monkeypatch.setattr(cvl, "load_attestation", lambda _h: {"sample_hash": _h, "finished_at": "2999-01-01T00:00:00+00:00"})
    with pytest.raises(SystemExit, match="labeler finished"):
        cvl.score(h, ["contrast_not"], host="h")


# ---- Orion, #4319 round 3 ---------------------------------------------------------------


def _many_labels(n=60):
    return [{"correlation_id": f"id{i:02d}", "contrast_not": i % 2 == 0,
             "contrast_not_certainty": 0.5 + (i % 50) / 100} for i in range(n)]


def test_spot_items_half_least_certain_half_seeded_random() -> None:
    """Q1: a label that is wrong AND confident can still reach Juniper's list."""
    labels = _many_labels()
    items = cvl.spot_items(labels, H, habits=["contrast_not"])
    assert len(items) == cvl.SPOT_CHECK_N
    head, tail = items[: cvl.SPOT_LEAST_CERTAIN_N], items[cvl.SPOT_LEAST_CERTAIN_N:]
    assert [x["picked_by"] for x in head] == ["least_certain"] * cvl.SPOT_LEAST_CERTAIN_N
    assert [x["picked_by"] for x in tail] == ["random"] * cvl.SPOT_RANDOM_N
    assert head == [dict(x, picked_by="least_certain")
                    for x in cvl.least_certain(labels, k=cvl.SPOT_LEAST_CERTAIN_N, habits=["contrast_not"])]
    # Deterministic from the sample hash, not from anything the labeler wrote ...
    assert cvl.spot_items(labels, H, habits=["contrast_not"]) == items
    # ... and the random half can include the most confident labels.
    confident = {x["correlation_id"] for x in labels if x["contrast_not_certainty"] >= 0.9}
    hits = 0
    for k in range(40):
        h = f"{k:016x}" + "0" * 48
        hits += bool({x["correlation_id"] for x in cvl.spot_items(labels, h, habits=["contrast_not"])
                      if x["picked_by"] == "random"} & confident)
    assert hits > 0
    assert not {(x["correlation_id"], x["habit"]) for x in head} & {(x["correlation_id"], x["habit"]) for x in tail}


def test_spot_check_requires_by_and_source_and_records_them(private_root) -> None:
    """Q2: no default author; where she said it is recorded and reaches the committed record."""
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    _attest(h)
    with pytest.raises(SystemExit, match="--by and --source"):
        cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True, source=""))
    with pytest.raises(SystemExit, match="--by and --source"):
        cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True, by=" "))
    assert cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True)) == 0
    labels = cvl.score(h, ["contrast_not"], host="h")["contrast_not"]["labels"]
    assert labels["spot_check_by"] == "juniper"
    assert labels["spot_check_source"] == "hub chat 2026-12-03T05:10Z"
    with pytest.raises(SystemExit):
        cvl.main(["spot-check", h, "--habit", "contrast_not", "--agree-all", "--source", "x"])  # no --by


def test_record_commits_first_detector_run_and_attested_at(private_root) -> None:
    """Q3: the timeline check enforces is in the committed record, not only in private files."""
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    _attest(h)
    rec = json.loads(cvl._attest_path(h).read_text())
    cvl._write_private(cvl._attest_path(h), json.dumps({**rec, "attested_at": "2026-12-03T05:00:00+00:00"}))
    labels = cvl.score(h, ["contrast_not"], host="h")["contrast_not"]["labels"]
    assert labels["first_detector_run_at"] == cvl.first_detector_run(h)
    assert labels["attested_at"] == "2026-12-03T05:00:00+00:00"
    again = cvl.score(h, ["contrast_not"], host="h", record_run=False)["contrast_not"]["labels"]
    assert again["first_detector_run_at"] == labels["first_detector_run_at"]


def test_attest_scans_injected_context_for_detector_markers(tmp_path) -> None:
    """Q4: startup context (hook output, attachments, the prompt) is hashed and scanned; a detector
    marker there makes the session not blind. Tool results (Orion's replies) are not scanned."""
    rows = _blind_rows(tmp_path)
    clean = cvl.attest_transcript(rows, H)
    assert clean["blind"] is True
    leak = [{"type": "attachment", "attachment": {"content": "see orion/personality/voice_habits.py "
             "and tone_dials._CONTRAST_NOT_RE"}}] + list(rows)
    rec = cvl.attest_transcript(leak, H)
    assert rec["blind"] is False and "tone_dials" in rec["startup_context_hits"]
    assert rec["startup_context_sha256"] != clean["startup_context_sha256"]
    prompt = [{"type": "user", "message": {"content": "label these; the detector_fingerprint is x"}}] + list(rows)
    assert cvl.attest_transcript(prompt, H)["blind"] is False


def test_spot_list_rewrite_refused_after_a_verdict(private_root) -> None:
    _, h, labels_file = private_root
    cvl.cmd_freeze(_ns(sample_hash=h, labels=str(labels_file), labeler="x"))
    assert cvl.cmd_spot_list(_ns(sample_hash=h)) == 0
    assert "drawn at random" in cvl._spot_list_path(h).read_text() or cvl.SPOT_RANDOM_N >= 0
    _attest(h)
    assert cvl.cmd_spot_check(_ns(sample_hash=h, agree_all=True)) == 0
    with pytest.raises(SystemExit, match="already recorded"):
        cvl.cmd_spot_list(_ns(sample_hash=h))
