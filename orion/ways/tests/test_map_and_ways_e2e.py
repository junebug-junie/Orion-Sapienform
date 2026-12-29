"""End-to-end tests for Patch 2: wiki map/about/way/wrong, post-tool reminder hook, Hub clear, and mesh-edge guard."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.dig import wiki
from orion.fcc.map_reminder_hook import extract_refs_from_tool_call, reminders_for_tool_call


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    denylist = tmp_path / "personal_terms.json"
    denylist.write_text('{"hashes": []}', encoding="utf-8")
    e = {
        "ORION_DIG_HOME": str(tmp_path),
        "ORION_TURN_CORRELATION_ID": "turn-clean-1",
        "ORION_DIG_WIKI_ENABLED": "true",
        "ORION_PERSONAL_TERMS_FILE": str(denylist),
        "ORION_WAYS_ENABLED": "true",
        "ORION_MAP_REMINDER_ENABLED": "true",
        "ORION_WIKI_CLEARS_FILE": str(tmp_path / "hub-clears" / "clears.jsonl"),
    }
    for k, v in e.items():
        monkeypatch.setenv(k, v)
    return e


def test_map_about_backlinks_blank_spots_and_gh_hook(env: dict[str, str], tmp_path: Path) -> None:
    wiki.write_page("pr-notes", "PR 6010 notes", "Links to [[unwritten-spot]] and [[helper-page]].", env)
    wiki.write_page("helper-page", "Helper page", "Backlink target.", env)
    wiki.run(["about", "pr-notes", "pr:6010"], env)

    # Backlinks on helper-page.
    lines, data = wiki.open_page("helper-page", env, marks=lambda _t: {"turn-clean-1": False})
    assert "pr-notes" in data["backlinks"]
    assert any("linked-from: pr-notes" in l for l in lines)

    # Map shows hubs and blank spots (from a different clean turn).
    env2 = {**env, "ORION_TURN_CORRELATION_ID": "turn-clean-2"}
    _, map_lines, map_data = wiki._run_map([], env2, marks=lambda _t: {"turn-clean-1": False})
    assert "unwritten-spot" in map_data["blank_spots"]
    assert any("most linked" in l for l in map_lines)

    # Hook fires on `gh pr view 6010` in an allowed workflow, not on PR 9999, not in a helper, not in eval.
    assert extract_refs_from_tool_call("Bash", {"command": "gh pr view 6010 --comments"}) == ["pr:6010"]
    pages, clean = wiki.load_map_index(tmp_path / "wiki", current_turn_id="turn-clean-2", environ=env2,
                                       marks=lambda _t: {"turn-clean-1": False})
    shown: set[str] = set()
    rem = reminders_for_tool_call(
        tool_name="Bash", tool_input={"command": "gh pr view 6010"}, workflow="session_roundup:pr-6010",
        turn_id="turn-clean-2", wiki_root=tmp_path / "wiki", pages_by_slug=pages, clean_slugs=clean,
        shown_this_turn=shown, environ=env2,
    )
    assert any("On your map: [[pr-notes]]" in l for l in rem)
    assert reminders_for_tool_call(
        tool_name="Bash", tool_input={"command": "gh pr view 9999"}, workflow="session_roundup:pr-9999",
        turn_id="turn-clean-2", wiki_root=tmp_path / "wiki", pages_by_slug=pages, clean_slugs=clean,
        environ=env2,
    ) == []
    assert reminders_for_tool_call(
        tool_name="Bash", tool_input={"command": "gh pr view 6010"}, workflow="session_roundup:pr-6010",
        turn_id="turn-clean-2", is_helper=True, wiki_root=tmp_path / "wiki", pages_by_slug=pages, clean_slugs=clean,
        environ=env2,
    ) == []
    assert reminders_for_tool_call(
        tool_name="Bash", tool_input={"command": "gh pr view 6010"}, workflow="eval:test",
        turn_id="turn-clean-2", wiki_root=tmp_path / "wiki", pages_by_slug=pages, clean_slugs=clean,
        environ=env2,
    ) == []
    assert reminders_for_tool_call(
        tool_name="Bash", tool_input={"command": "gh pr view 6010"}, workflow="session_roundup:pr-6010",
        turn_id="turn-clean-2", wiki_root=tmp_path / "wiki", pages_by_slug=pages, clean_slugs=clean,
        environ={**env2, "ORION_MAP_REMINDER_ENABLED": "0"},
    ) == []


def test_way_lifecycle_helper_refusal_clear_archive_and_guard(env: dict[str, str], tmp_path: Path) -> None:
    # Write a way page.
    _, lines, payload = wiki.run([
        "way", "ask-for-the-row",
        "--when", "quoting a summed number",
        "--try", "open the raw row first",
        "--because", "summaries leave things out",
        "--topic", "thing",
        "--shape", "reading_a_digest",
    ], env)
    assert payload["version"] == 1 and any("wrote wiki:ask-for-the-row v1" in l for l in lines)

    # `wiki write` cannot overwrite a way page.
    with pytest.raises(wiki.WikiError, match="way page"):
        wiki.write_page("ask-for-the-row", "Overwrite", "nope", env)

    # Helper cannot write or use a way.
    with pytest.raises(wiki.WikiError, match="helper"):
        wiki.run(["way", "rest", "ask-for-the-row"], {**env, "ORION_IS_HELPER": "1"})

    # 30-day archive pass skips ways (Check 13).
    res = wiki.archive_unused(env, now=datetime.now(timezone.utc) + timedelta(days=90), days=30)
    assert "ask-for-the-row" not in res["archived_slugs"]

    # Fake prediction HTTP for use + went + Juniper refusal (Checks 8, 11, 14).
    def fake_http(method, url, body=None):
        if method == "GET":
            return {"action_bets": {"supported_bodies": ["retro", "mind"]}}
        return {"bet_id": (body or {}).get("bet_id", "b1"), "result": (body or {}).get("result")}

    _, use_lines, use_data = wiki._run_way(
        ["use", "ask-for-the-row", "--expect", "raw row differs", "--spot", "reading_a_digest"],
        env, http_call=fake_http,
    )
    assert "bet " in use_lines[0]

    with pytest.raises(wiki.WikiError, match="never an outcome"):
        wiki._run_way(["went", "ask-for-the-row", "worked", "--ref", "pr_merge:6010"], env, http_call=fake_http)

    _, went_lines, _ = wiki._run_way(
        ["went", "ask-for-the-row", "did-not", "--ref", "pytest:1-failed"], env, http_call=fake_http,
    )
    assert any("is it the way that is wrong, or the spot?" in l for l in went_lines)

    # Juniper's one-click clear in Hub makes a marked version clean.
    wiki.shelf_clear("ask-for-the-row", 1, environ=env)
    open_lines, _ = wiki.open_page("ask-for-the-row", {**env, "ORION_TURN_CORRELATION_ID": "turn-other"},
                                   marks=lambda _t: {"turn-clean-1": True})
    assert not any("MARKED PAGE" in l for l in open_lines)
    assert any("not a fair comparison" in l for l in open_lines)

    # Mesh-edge guard covers .about.jsonl and .ways.jsonl.
    wiki.run(["about", "ask-for-the-row", "pr:6010"], env)
    gfiles = wiki.guard_files(tmp_path)
    names = {src for src, _p, _sig in gfiles}
    assert "wiki:.about.jsonl" in names and "wiki:.ways.jsonl" in names
    texts = dict(wiki.read_guard_files(gfiles))
    assert "raw row differs" in texts["wiki:.ways.jsonl"]
    assert "pr:6010" in texts["wiki:.about.jsonl"]
