"""Stop hook that makes every GitHub number say PR or issue (scripts/hooks/stop_label_github_refs.py)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "scripts" / "hooks" / "stop_label_github_refs.py"
REPO = "o/r"
KINDS = {f"{REPO}#{n}": k for n, k in {"4192": "pr", "4194": "pr", "4196": "pr", "4193": "issue", "4306": "issue"}.items()}


def run(tmp_path: Path, payload, kinds=KINDS, entrypoint="cli"):
    cache = tmp_path / "kinds.json"
    cache.write_text(json.dumps(kinds))
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload if isinstance(payload, str) else json.dumps(payload),
        capture_output=True, text=True, timeout=20,
        env={"PATH": "/usr/bin:/bin", "ORION_GH_REF_CACHE": str(cache), "ORION_GH_REF_OFFLINE": "1", "ORION_GH_REF_REPO": REPO,
             "CLAUDE_CODE_ENTRYPOINT": entrypoint},
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout) if proc.stdout.strip() else None


def msg(text: str, active: bool = False) -> dict:
    return {"hook_event_name": "Stop", "stop_hook_active": active, "last_assistant_message": text}


def test_labelled_numbers_pass(tmp_path):
    text = ("PR #4192 is open. Issue #4193 is not built. PRs #4194, #4196 and #4192 merged; "
            "issues #4193 or #4306 wait. (PR #4192)")
    assert run(tmp_path, msg(text)) is None


def test_pull_request_spelled_out_passes(tmp_path):
    assert run(tmp_path, msg("The pull request #4192 is green.")) is None


def test_bare_number_blocks_and_names_its_kind(tmp_path):
    out = run(tmp_path, msg("#4193 is still open, and #4194 merged."))
    assert out["decision"] == "block"
    assert "bare #4193 -> write issue #4193" in out["reason"]
    assert "bare #4194 -> write PR #4194" in out["reason"]
    assert "Do not repeat the reply" in out["reason"]


def test_wrong_kind_word_blocks(tmp_path):
    out = run(tmp_path, msg("PR #4193 makes the map a service."))
    assert out["decision"] == "block"
    assert "PR #4193 is wrong -> it is issue #4193" in out["reason"]


def test_zero_width_space_ref_still_counts(tmp_path):
    out = run(tmp_path, msg("the #\N{ZERO WIDTH SPACE}4193 systemd unit"))
    assert "issue #4193" in out["reason"]


def test_unknown_number_is_skipped_not_flagged(tmp_path):
    # gh down, refused, or past the lookup cap: the hook cannot name the fix, so it asks for none.
    assert run(tmp_path, msg("see #9999"), kinds={}) is None
    out = run(tmp_path, msg("see #9999 and #4193"))
    assert "issue #4193" in out["reason"] and "9999" not in out["reason"]


def test_headless_runs_are_never_blocked(tmp_path):
    # claude -p (round-up turns, keep-up runs): output may be machine-parsed.
    assert run(tmp_path, msg("#4193 is open"), entrypoint="sdk-cli") is None
    assert run(tmp_path, msg("#4193 is open"), entrypoint="sdk-ts") is None


def test_code_blocks_ranks_colors_and_other_repos_are_ignored(tmp_path):
    text = (
        "The #1 cause. Colour #ffffff, #333, #000, #123abc. C# code. anthropics/claude-code#12345.\n"
        "\x60\x60\x60\ngh pr view 4192  # see #4193\n\x60\x60\x60\nDone."
    )
    assert run(tmp_path, msg(text)) is None


def test_second_stop_never_blocks(tmp_path):
    assert run(tmp_path, msg("#4193", active=True)) is None


def test_bad_payload_fails_open(tmp_path):
    assert run(tmp_path, "not json") is None
    assert run(tmp_path, {"hook_event_name": "Stop"}) is None


def test_hook_is_registered_on_stop():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    commands = [h["command"] for group in settings["hooks"]["Stop"] for h in group["hooks"]]
    assert any("stop_label_github_refs.py" in c for c in commands)


def test_kind_word_inside_markdown_and_links_counts(tmp_path):
    text = "**PR #4192** and [issue #4193](https://x/4193). PR (#4192). PR #4192's tests. pull-request #4194."
    assert run(tmp_path, msg(text)) is None


def test_slash_list_carries_the_kind_and_catches_a_wrong_one(tmp_path):
    assert run(tmp_path, msg("PRs #4192/#4194 are open.")) is None
    out = run(tmp_path, msg("PR #4192/#4193 are open."))
    assert "PR #4193 is wrong -> it is issue #4193" in out["reason"]


def test_kind_word_does_not_cross_a_line_break_or_a_plain_gap(tmp_path):
    out = run(tmp_path, msg("PR #4192\n\n#4194 merged"))
    assert "bare #4194 -> write PR #4194" in out["reason"]
    out = run(tmp_path, msg("PR #4192 (#4193)"))
    assert "bare #4193 -> write issue #4193" in out["reason"]
    assert "is wrong" not in out["reason"]


def test_inline_code_and_unclosed_fence_are_ignored(tmp_path):
    assert run(tmp_path, msg("Use \x60#4192\x60 in code.")) is None
    assert run(tmp_path, msg("Done.\n\x60\x60\x60\nlog #4193 line")) is None


def test_cache_is_keyed_by_repo(tmp_path):
    assert run(tmp_path, msg("#4193 open"), kinds={"other/repo#4193": "pr"}) is None
