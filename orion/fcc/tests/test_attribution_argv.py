"""FCC's claude subprocess must not sign Orion's PRs and commits as "Generated with Claude Code"."""
from __future__ import annotations

import json

from orion.fcc import claude_spawn
from orion.harness import fcc_motor as motor

BLANK = {"commit": "", "pr": ""}


def test_attribution_argv_blanks_commit_and_pr_lines() -> None:
    argv = claude_spawn.attribution_argv()
    assert argv[0] == "--settings"
    assert json.loads(argv[1]) == {"attribution": BLANK}


def test_fcc_motor_turn_has_one_settings_flag_with_hooks_and_blank_attribution() -> None:
    argv = motor.build_claude_argv(claude_bin="claude", model_id="m", prompt="p", correlation_id="c")
    assert argv.count("--settings") == 1
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert settings["attribution"] == BLANK
    assert settings["hooks"]["PreToolUse"]  # mesh-edge hook is still there


def test_reading_only_turn_is_blanked_too() -> None:
    argv = motor.build_claude_argv(claude_bin="claude", model_id="m", prompt="p", correlation_id="c", reading_only=True)
    assert argv.count("--settings") == 1
    assert json.loads(argv[argv.index("--settings") + 1])["attribution"] == BLANK
