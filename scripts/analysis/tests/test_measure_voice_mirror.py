"""measure_voice_mirror.py: bounded SQL, errors written (never pending), numbers only out."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_voice_mirror as mvm  # noqa: E402

from orion.personality.voice_mirror import voice_note_header  # noqa: E402

NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)
T0 = datetime(2026, 12, 10, tzinfo=timezone.utc)
HIT = "That is a choice, not a rule. " * 10
MISS = "The cache was cold after the restart today. " * 6


def test_sql_reads_sightings_by_key_finalize_model_and_motor_boot_prompt() -> None:
    sql = mvm.REPLIES_SQL
    assert sql.count("s.correlation_id = h.correlation_id") == 2
    assert "CASE WHEN s.stage = 'finalize'" in sql and "s.stage = 'motor_boot'" in sql
    assert "h.source = 'hub_orion'" in sql and "LIKE" not in sql.upper()
    assert "produced_by = 'curiosity_self_inquiry'" in mvm.VERSIONS_SQL


def test_rows_become_versions_and_replies_and_the_prompt_is_dropped() -> None:
    rows = [{"version": 1, "created_at": T0,
             "evidence_refs": json.dumps(["worldview:LivedAnswer:abc123", "voice_habit:contrast_not=stop"])}]
    (v,) = mvm.versions_from_rows(rows, {})
    assert (v.version, v.run_id, v.choices["contrast_not"]) == (1, "abc123", "stop")
    (mismatch,) = mvm.versions_from_rows(rows, {"abc123": {"contrast_not": "keep"}})
    assert mismatch.error == "habits_mirror_mismatch" and mismatch.choices["contrast_not"] == "keep"
    prompt = "WHO YOU ARE\n" + voice_note_header(11, "2026-12-10") + "\nnote"
    (r,) = mvm.replies_from_rows([{"correlation_id": "c", "created_at": T0, "response": HIT,
                                    "served_model": "flash", "prompt": prompt}])
    assert r.note_versions == (11,) and not hasattr(r, "prompt")


def test_window_always_starts_28_days_before_the_first_note() -> None:
    """No cap: a cap would cut the baseline once the first note is old (review of Patch 4, S1)."""
    assert mvm.window_start([{"created_at": T0}], NOW) == T0 - timedelta(days=28)
    assert mvm.window_start([], NOW) == NOW - timedelta(days=28)
    old = NOW - timedelta(days=400)
    assert mvm.window_start([{"created_at": old}], NOW) == old - timedelta(days=28)


def _fake_read(monkeypatch, versions, replies):
    monkeypatch.setattr(mvm, "_read", lambda dsn, now: (versions, replies, now - timedelta(days=40)))


def test_ok_run_writes_numbers_only(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:x@localhost/db")
    replies = mvm.replies_from_rows(
        [{"correlation_id": f"b{i}", "created_at": T0 - timedelta(days=5, minutes=i), "response": HIT if i % 2 else MISS,
          "served_model": "flash", "prompt": "WHO YOU ARE"} for i in range(60)]
        + [{"correlation_id": f"a{i}", "created_at": T0 + timedelta(hours=1, minutes=i), "response": MISS,
            "served_model": "flash", "prompt": voice_note_header(1, "2026-12-10")} for i in range(40)]
    )
    versions = [{"version": 1, "created_at": T0, "evidence_refs": ["worldview:LivedAnswer:r1",
                                                                     "voice_habit:contrast_not=stop"]}]
    _fake_read(monkeypatch, versions, replies)
    assert mvm.main([]) == 0
    (out,) = list((tmp_path / "voice_mirror" / "verdicts").glob("*.json"))
    report = json.loads(out.read_text())
    assert report["status"] == "ok"
    verdicts = report["result"]["habits"]["contrast_not"]["verdicts"]
    assert [v["verdict"] for v in verdicts] == ["followed"]
    blob = out.read_text()
    assert "choice, not a rule" not in blob and "cache was cold" not in blob and "WHO YOU ARE" not in blob


def test_failed_run_is_an_error_with_the_last_good_date_never_pending(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:x@localhost/db")
    d = tmp_path / "voice_mirror" / "verdicts"
    d.mkdir(parents=True)
    (d / "2020-01-01.json").write_text(json.dumps({"status": "ok"}))

    def boom(*a, **k):
        raise TimeoutError("slow")

    monkeypatch.setattr(mvm, "_read", boom)
    assert mvm.main([]) == 1
    today = d / f"{datetime.now(timezone.utc).date().isoformat()}.json"
    report = json.loads(today.read_text())
    assert report["status"] == "error" and report["error"] == "TimeoutError"
    assert report["last_good_at"] == "2020-01-01"
    assert "BUG" not in capsys.readouterr().out


def test_two_failed_runs_in_a_row_print_a_bug(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    monkeypatch.delenv("ORION_READONLY_PG_DSN", raising=False)  # refuses: no superuser fallback
    d = tmp_path / "voice_mirror" / "verdicts"
    d.mkdir(parents=True)
    (d / "2020-01-01.json").write_text(json.dumps({"status": "error", "error": "X"}))
    assert mvm.main([]) == 1
    out = capsys.readouterr().out
    assert "ORION_READONLY_PG_DSN_unset" in out and "BUG: 2 failed voice-mirror runs in a row" in out


def test_summary_is_numbers_only() -> None:
    lines = mvm.summary_lines({"status": "error", "error": "TimeoutError", "failed_at": "2026-12-24",
                               "last_good_at": None})
    assert lines == ["voice mirror: ERROR TimeoutError on 2026-12-24; last good never"]


@pytest.mark.parametrize("raw, expected", [('["a"]', ["a"]), (["a"], ["a"]), ("not json", []), (None, [])])
def test_refs_tolerate_json_strings(raw, expected) -> None:
    assert mvm._refs(raw) == expected


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def test_live_types_naive_reply_times_and_aware_note_times_measure(monkeypatch, tmp_path) -> None:
    """chat_history_log.created_at is naive, self_concept_history.created_at is aware: the live mix
    (review of Patch 4, B1). Every string in the output is at most 64 characters (acceptance 8)."""
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:x@localhost/db")
    naive = T0.replace(tzinfo=None)
    replies = mvm.replies_from_rows(
        [{"correlation_id": f"b{i}", "created_at": naive - timedelta(days=5, minutes=i), "response": HIT,
          "served_model": "flash", "prompt": "WHO YOU ARE"} for i in range(60)]
        + [{"correlation_id": f"a{i}", "created_at": naive + timedelta(hours=1, minutes=i), "response": MISS,
            "served_model": "flash", "prompt": voice_note_header(1, "2026-12-10")} for i in range(40)]
    )
    versions = [{"version": 1, "created_at": T0, "evidence_refs": ["voice_habit:contrast_not=stop"]}]
    _fake_read(monkeypatch, versions, replies)
    assert mvm.main([]) == 0
    (out,) = list((tmp_path / "voice_mirror" / "verdicts").glob("*.json"))
    report = json.loads(out.read_text())
    assert [v["verdict"] for v in report["result"]["habits"]["contrast_not"]["verdicts"]] == ["followed"]
    assert max(len(x) for x in _strings(report)) <= 64


def test_a_failure_streak_files_one_issue(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ORION_EVALS_DIR", str(tmp_path))
    monkeypatch.delenv("ORION_READONLY_PG_DSN", raising=False)
    d = tmp_path / "voice_mirror" / "verdicts"
    d.mkdir(parents=True)
    filed = []
    monkeypatch.setattr(mvm, "file_bug_issue", lambda report, path: filed.append(path))
    (d / "2020-01-01.json").write_text(json.dumps({"status": "error", "error": "X"}))
    assert mvm.main(["--file-issue"]) == 1 and len(filed) == 1
    (d / "2020-01-02.json").write_text(json.dumps({"status": "error", "error": "X"}))
    assert mvm.main(["--file-issue"]) == 1 and len(filed) == 1  # third failure in a row: no new issue
