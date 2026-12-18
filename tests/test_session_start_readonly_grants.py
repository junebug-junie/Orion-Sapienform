"""Session start names a readable relation that no grant file has, and stays quiet when there is none."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _hook():
    spec = importlib.util.spec_from_file_location(
        "session_start_readonly_grants", ROOT / "scripts" / "hooks" / "session_start_readonly_grants.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_one_unnamed_grant_is_the_session_text_and_a_clear_list_is_silence():
    hook = _hook()
    assert hook.context([]) == ""
    text = hook.context([f"orion_readonly can read public.scratch_{i}" for i in range(9)])
    assert text.startswith("A live orion_readonly grant has no file on main.")
    assert "public.scratch_0" in text and "public.scratch_7" in text
    assert "public.scratch_8" not in text
    assert text.endswith("...and 1 more")
    payload = json.loads(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}
    }))
    assert payload["hookSpecificOutput"]["hookEventName"] == "SessionStart"


def test_a_census_that_does_not_finish_is_not_silence():
    hook = _hook()
    assert hook.census_text(lambda: []) == ""

    def boom():
        raise RuntimeError("db")

    assert hook.census_text(boom) == hook.CENSUS_FAILED
    assert "did not finish" in hook.CENSUS_FAILED


def test_session_start_settings_names_the_hook():
    text = (ROOT / ".claude" / "settings.json").read_text()
    assert "scripts/hooks/session_start_readonly_grants.py" in text


def test_a_stalled_census_prints_before_the_hook_is_killed():
    """A harness kill writes nothing, the same shape as a clean census. The query gives up first."""
    import json

    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    hook_timeout = None
    for group in settings["hooks"]["SessionStart"]:
        for hook in group["hooks"]:
            if hook["command"].endswith("session_start_readonly_grants.py\""):
                hook_timeout = hook["timeout"]
    assert hook_timeout == 20
    spec = importlib.util.spec_from_file_location(
        "blind_gate_census_timeout", ROOT / "scripts" / "check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    assert gate.CENSUS_TIMEOUT_S < hook_timeout
    seen = []

    def fake(query, timeout=120):
        seen.append(timeout)
        return []

    gate._psql = fake
    assert gate.unnamed_grant_texts() == []
    assert seen == [gate.CENSUS_TIMEOUT_S]
