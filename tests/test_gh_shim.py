"""gh shim: bot token only inside Claude Code sessions, never for user-only subcommands; hooks still match."""
import os, stat, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hooks"))


def _run(tmp_path, args, **env):
    real = tmp_path / "real_gh"
    real.write_text('#!/bin/sh\necho "token=$GH_TOKEN args=$*"\n'); real.chmod(real.stat().st_mode | stat.S_IEXEC)
    bot = tmp_path / "bot.py"
    bot.write_text("print('BOTTOKEN')\n")
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_REAL_GH": str(real), "ORION_GH_BOT_SCRIPT": str(bot)}
    base.update(env)
    return subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), *args], env=base, capture_output=True, text=True).stdout


def test_bot_token_inside_claude_session(tmp_path):
    assert "token=BOTTOKEN" in _run(tmp_path, ["pr", "list"], CLAUDECODE="1")


def test_user_login_outside_claude_session(tmp_path):
    assert "token= " in _run(tmp_path, ["pr", "list"])


def test_off_switch(tmp_path):
    assert "token= " in _run(tmp_path, ["pr", "list"], CLAUDECODE="1", ORION_GH_AS_USER="1")


def test_user_only_subcommands_skip_bot(tmp_path):
    for sub in ("project", "secret", "auth"):
        assert "token= " in _run(tmp_path, [sub, "x"], CLAUDECODE="1")


def test_failed_token_warns_and_runs(tmp_path):
    real = tmp_path / "real_gh"; real.write_text('#!/bin/sh\necho ran\n'); real.chmod(0o755)
    r = subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), "pr", "list"], capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
                            "ORION_GH_BOT_SCRIPT": str(tmp_path / "missing.py")})
    assert "WARNING" in r.stderr and "ran" in r.stdout


def test_draft_gate_still_matches_plain_gh():
    import pr_draft_gate
    assert pr_draft_gate.gh_pr_commands("gh pr create --title x")[0]["verb"] == "create"
