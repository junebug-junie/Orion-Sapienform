"""`dig sky` through the psql port: same resolver, a pruned ref prints a gaps dossier and exits 0."""
from __future__ import annotations

import json

import orion.dig.__main__ as dig


class FakeRunner:
    role = "orion_readonly"

    def __init__(self, answers):
        self.answers, self.sql = answers, []

    def run(self, sql, flags):
        self.sql.append(sql)
        for needle, payload in self.answers:
            if needle in sql:
                return json.dumps(payload) + "\n", 0
        return "[]\n", 0


def test_dig_sky_on_a_pruned_ref_prints_the_gap_and_writes_the_dossier(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([("min(occurred_at)", [{"oldest": "2026-10-31T04:00:00+00:00"}])])
    text = dig.cmd_sky(["experience:gpu_wait:gone"], dig.Out("t"), runner=runner)
    assert "unknown: not found" in text and "oldest experience still kept is from 2026-10-31" in text
    assert "full dossier:" in text
    files = list((tmp_path / "dig" / "t").glob("sky-*.json"))
    assert files and json.loads(files[0].read_text())["status"]["severity"] == "unknown"
    assert all("orion_scope.temporal_self_event" in s or "min(" not in s for s in runner.sql)


def test_dig_sky_corr_form_and_bad_ref(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    assert dig.main(["sky", "bogus:1"]) == 1
    assert dig.main(["sky"]) == 1
    runner = FakeRunner([])
    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", lambda **kw: runner)
    assert dig.main(["sky", "corr", "abc"]) == 0
    assert any("correlation_id = 'abc'" in s for s in runner.sql)


def test_help_lists_sky():
    assert "sky <ref>" in dig.HELP
