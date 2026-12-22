"""The between-deploy blind-gate line is the same step the session-start report already reads."""
from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_two_identical_between_deploy_failures_surface_and_one_ok_clears_them():
    crl = _load("check_rebuild_log", ROOT / "scripts" / "check_rebuild_log.py")
    runner = _load("blind_between", ROOT / "scripts" / "run_orion_readonly_blind_between_deploys.py")
    rest = "failed reason=unnamed_grant problems=1 first=orion_readonly can read public.scratch columns=0 rows_read=0 hidden=0 uncovered=0"
    failed = runner.format_log_line("2026-12-18T18:00:00Z", 42, "abc1234", rest).rstrip("\n")
    assert crl.LINE.match(failed)
    assert crl.STEP.match(crl.LINE.match(failed)["rest"])["step"] == "BLIND_GATE"
    assert len(crl.stuck_steps([failed, failed])) == 1
    ok = runner.format_log_line(
        "2026-12-18T20:00:00Z", 43, "abc1234", "ok columns=1 rows_read=1 hidden=0 uncovered=0"
    ).rstrip("\n")
    assert crl.stuck_steps([failed, ok]) == []


def test_the_cron_takes_the_deploy_lock_before_its_own():
    runner = _load("blind_between_locks", ROOT / "scripts" / "run_orion_readonly_blind_between_deploys.py")
    paths = runner.lock_paths()
    assert [path.name for path in paths] == ["post_pull_rebuild.lock", "blind-gate.lock"]


def test_the_sweep_gives_the_lock_back_before_the_deploy_wait():
    runner = _load("blind_between_timeout", ROOT / "scripts" / "run_orion_readonly_blind_between_deploys.py")
    assert runner.SWEEP_TIMEOUT_S == 600
    assert runner.SWEEP_TIMEOUT_S < 1500
    assert "timeout=SWEEP_TIMEOUT_S" in inspect.getsource(runner.main)


def test_the_cron_line_does_not_take_the_lock_itself():
    text = (ROOT / "scripts" / "install_orion_readonly_blind_gate_cron.sh").read_text()
    assert "# orion-readonly-blind-gate" in text
    assert "run_orion_readonly_blind_between_deploys.py" in text
    assert "flock" not in text
    assert "*/2" in text


def test_the_runner_also_prints_its_line_for_the_cron_log(tmp_path, monkeypatch, capsys):
    """Orion's review of PR #5586, question 4: the cron's stdout file is the copy Orion can read."""
    import subprocess
    import types

    monkeypatch.setenv("ORION_REBUILD_LOG", str(tmp_path / "post_pull_rebuild.log"))
    monkeypatch.setenv("ORION_BLIND_GATE_LOCK", str(tmp_path / "blind-gate.lock"))
    runner = _load("blind_between_stdout", ROOT / "scripts" / "run_orion_readonly_blind_between_deploys.py")

    def fake_run(cmd, **_kw):
        out = "abc1234\n" if cmd[0] == "git" else "failed reason=naming_view problems=1 kinds=naming_view first=x\n"
        return types.SimpleNamespace(stdout=out, returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert runner.main() == 0
    printed = capsys.readouterr().out
    assert printed == (tmp_path / "post_pull_rebuild.log").read_text()
    assert "BLIND_GATE failed reason=naming_view" in printed
