"""Patch 3 tests: PostToolUse hook, Door 2 shapes, chat-start reminders,
way_moment temporal self, daily letter, map sitting, and Hub ways/map API.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.fcc.map_reminder_hook import handle_post_tool_use, hook_entry
from orion.harness.prefix import compile_harness_prefix
from orion.orion_day.ways_day import WAYS_HEADING, gather_ways_day, strip_ways_section_for_self_now, ways_section
from orion.temporal_self.now import HELD_FROM_READERS, now_label
from orion.temporal_self.sources import adapt
from orion.ways.chat_start import build_chat_start_reminder, chat_start_refs
from orion.ways.moments import read_way_moments
from orion.ways.record import add_about, append_way_event, finalize_turn_offers, way_stats
from orion.ways.sitting import ask_sitting, build_weekly_sitting, decline_sitting, load_sitting_state


ON = {"ORION_WAYS_ENABLED": "true", "ORION_DIG_NOW_ROOT": str(Path(__file__).resolve().parents[3])}


def _seed_clean_way(root: Path, slug: str, title: str, *, ref: str | None = None, shape: str | None = None, written: str = "2026-12-29T06:00:00Z") -> None:
    root.mkdir(parents=True, exist_ok=True)
    header = f"wiki:{slug} v1 turn:t-clean written:{written} kind:way topic:thing"
    body = f"Body of {slug} that must NEVER appear in chat prompts.\n"
    if ref:
        body += f"at: {ref}\n"
    if shape:
        body += f"shapes: {shape}\n"
    text = f"{header}\n{title}\n{body}"
    (root / f"{slug}.md").write_text(text, encoding="utf-8")
    (root / f"{slug}.v1.md").write_text(text, encoding="utf-8")
    if ref:
        add_about(root, slug, [ref], turn_id="t-clean", marked_turn=False)


def test_post_tool_use_hook_fires_once_per_slug_and_skips_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "check-pr", "Always check the live diff", ref="pr:6014")
    state_dir = tmp_path / "state"
    env = {
        **ON,
        "ORION_DIG_HOME": str(tmp_path),
        "ORION_TURN_CORRELATION_ID": "t-live-1",
        "ORION_TURN_WORKFLOW": "chat",
        "ORION_WAYS_ENABLED": "true",
        "ORION_MAP_REMINDER_ENABLED": "true",
        "ORION_WIKI_CLEARS_FILE": str(tmp_path / "clears.jsonl"),
    }
    # Cleared by Juniper, so the marks do not decide; they are still asked for.
    monkeypatch.setattr("orion.dig.wiki.turn_marks", lambda _turns: {})
    (tmp_path / "clears.jsonl").write_text(json.dumps({"slug": "check-pr", "version": 1}) + "\n", encoding="utf-8")

    # Helper gets nothing.
    helper_out = handle_post_tool_use(
        {"tool_name": "Bash", "tool_input": {"command": "gh pr view 6014"}, "parent_tool_use_id": "parent-1"},
        environ=env, state_dir=state_dir, wiki_root=root,
    )
    assert helper_out is None

    # Disallowed workflow gets nothing.
    eval_out = handle_post_tool_use(
        {"tool_name": "Bash", "tool_input": {"command": "gh pr view 6014"}},
        environ={**env, "ORION_TURN_WORKFLOW": "world_pulse_read"}, state_dir=state_dir, wiki_root=root,
    )
    assert eval_out is None

    # First call fires; second identical call in same turn is deduped.
    out1 = handle_post_tool_use(
        {"tool_name": "Bash", "tool_input": {"command": "gh pr view 6014"}},
        environ=env, state_dir=state_dir, wiki_root=root,
    )
    assert out1 is not None
    ctx = out1["hookSpecificOutput"]["additionalContext"]
    assert "On your map: [[check-pr]] Always check the live diff" in ctx
    assert "Body of check-pr" not in ctx

    out2 = handle_post_tool_use(
        {"tool_name": "Bash", "tool_input": {"command": "gh pr view 6014"}},
        environ=env, state_dir=state_dir, wiki_root=root,
    )
    assert out2 is None
    assert hook_entry("python3")["matcher"] == "Bash|Read"


def test_chat_start_reminder_max_two_lines_titles_only_and_switches_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import orion.fcc.map_reminder_hook as mrh
    monkeypatch.setattr(mrh, "DEFAULT_STATE_DIR", tmp_path / "state")
    root = tmp_path / "wiki"
    _seed_clean_way(root, "w1", "First way title", ref="pr:6014")
    _seed_clean_way(root, "w2", "Second way title", ref="pr:6014")
    pages_by_slug = {
        "w1": {"slug": "w1", "kind": "way", "title": "First way title", "links": [], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "w2": {"slug": "w2", "kind": "way", "title": "Second way title", "links": [], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "p1": {"slug": "p1", "kind": "page", "title": "Page one title", "links": [], "at": [], "shapes": [], "topic": None},
        "p2": {"slug": "p2", "kind": "page", "title": "Page two title", "links": [], "at": [], "shapes": [], "topic": None},
    }
    add_about(root, "p1", ["pr:6014"], turn_id="t-clean", marked_turn=False)
    add_about(root, "p2", ["pr:6014"], turn_id="t-clean", marked_turn=False)
    clean = {"w1", "w2", "p1", "p2"}

    block = build_chat_start_reminder(
        refs=chat_start_refs(last_turn_refs=["pr:6014"]),
        turn_id="t-chat-1",
        wiki_root=root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean,
        environ={"ORION_WAYS_ENABLED": "true", "ORION_MAP_REMINDER_ENABLED": "true"},
    )
    assert block is not None
    lines = block.splitlines()
    assert len(lines) == 2
    assert all(line.startswith("On your map: [[") for line in lines)
    assert "Body of" not in block

    # Switches off -> None.
    assert build_chat_start_reminder(
        refs=["pr:6014"], turn_id="t-chat-2", wiki_root=root,
        pages_by_slug=pages_by_slug, clean_slugs=clean,
        environ={"ORION_WAYS_ENABLED": "false"},
    ) is None

    # Cut-off turn records could_not_answer so unanswered stays 0 AND never triggers 14-day cooldown.
    from orion.ways.spot import _in_cooldown
    from orion.ways.record import way_events
    finalize_turn_offers(root, turn_id="t-chat-1", completed=False)
    append_way_event(root, "offered", "w1", turn_id="t-cut-2", spot="pr:6014")
    finalize_turn_offers(root, turn_id="t-cut-2", completed=False)
    assert not _in_cooldown(way_events(root, "w1"), "pr:6014", datetime.now(timezone.utc))


def test_way_moment_temporal_self_and_curiosity_hold(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "check-pr", "Always check the live diff", written="2026-12-29T06:00:00Z")
    append_way_event(root, "rested", "check-pr", turn_id="t2")

    lo = datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)
    hi = datetime.now(timezone.utc) + timedelta(days=1)  # "rested" above is stamped with the real clock
    # A way from a marked turn has no title.
    redacted_rows = read_way_moments(root, lo, hi, marks=lambda ts: {t: True for t in ts}, environ=ON)
    assert redacted_rows[0]["title"] is None
    # Clean way keeps its title.
    rows = read_way_moments(root, lo, hi, marks=lambda ts: {t: False for t in ts}, environ=ON)
    assert [r["verdict"] for r in rows] == ["born", "rested"]
    assert rows[0]["title"] == "Always check the live diff"

    events = adapt("way_moment", rows)
    assert len(events) == 2
    assert events[0].source_kind == "way_moment"
    assert "[[check-pr]]" in events[0].label
    assert "way_moment" in HELD_FROM_READERS["curiosity"]
    assert "check-pr" in now_label("way_moment", None, "born", events[0].payload)


def test_daily_letter_ways_section_and_self_now_strip(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "check-pr", "Always check the live diff", written="2026-12-29T06:00:00Z")
    lo = datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)
    hi = datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc)

    day = gather_ways_day(root, lo, hi, marks=lambda ts: {t: False for t in ts}, environ=ON)
    sec = ways_section(day)
    assert sec.startswith(WAYS_HEADING)
    assert "- Wrote a new way [[check-pr]] (v1): Always check the live diff" in sec

    # Stripped for "Who am I now?" while issue #5679 is open.
    combined = f"# Day\n\n{sec}\n\n## Later\nHello\n"
    stripped = strip_ways_section_for_self_now(combined)
    assert WAYS_HEADING not in stripped
    assert "## Later" in stripped and "Hello" in stripped

    # Disabled when ORION_WAYS_ENABLED=0.
    assert gather_ways_day(root, lo, hi, environ={"ORION_WAYS_ENABLED": "0"}) is None


def test_map_sitting_names_and_two_decline_brake(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "way-a", "Way A", ref="pr:6014")
    _seed_clean_way(root, "way-b", "Way B", ref="pr:6014")
    pages = {
        "way-a": {"slug": "way-a", "kind": "way", "title": "Way A", "links": ["missing-spot"], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "way-b": {"slug": "way-b", "kind": "way", "title": "Way B", "links": [], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "marked-w": {"slug": "marked-w", "kind": "way", "title": "Marked", "links": [], "at": [], "shapes": [], "topic": "thing"},
    }
    clean = {"way-a", "way-b"}

    # Weekly sitting: names loose ends, blank spots, marked ways; never unanswered reminders; 2-decline brake.
    now = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc)
    sit = build_weekly_sitting(root, pages_by_slug=pages, clean_slugs=clean, now=now, environ={"ORION_WAYS_ENABLED": "true"})
    assert "missing-spot" in sit["blank_spots"]
    assert "marked-w" in sit["marked_ways"]
    assert "way-b" in sit["loose_ends"]

    decline_sitting(root, now=now)
    decline_sitting(root, now=now + timedelta(days=8))
    assert load_sitting_state(root)["paused_until_asked"] is True
    ask_sitting(root)
    assert load_sitting_state(root)["paused_until_asked"] is False


def test_the_hook_marks_a_review_turns_offer_and_hides_a_way_tied_only_to_pull_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Juniper's yes of 2026-12-30, issue #6048. Through the hook, because that is where the rule is applied."""
    from orion.ways.record import way_events

    monkeypatch.setattr("orion.dig.wiki.turn_marks", lambda _turns: {})
    root = tmp_path / "wiki"
    _seed_clean_way(root, "pr-only", "Only about that pull request", ref="pr:6014")
    _seed_clean_way(root, "wider", "Also about a file", ref="pr:6014")
    for name in ("wider.md", "wider.v1.md"):
        text = (root / name).read_text(encoding="utf-8").replace("at: pr:6014", "at: pr:6014, file:/x.py")
        (root / name).write_text(text, encoding="utf-8")
    (tmp_path / "clears.jsonl").write_text(
        "".join(json.dumps({"slug": s, "version": 1}) + "\n" for s in ("pr-only", "wider")), encoding="utf-8")

    def look(workflow: str, turn: str) -> str:
        out = handle_post_tool_use(
            {"tool_name": "Bash", "tool_input": {"command": "gh pr view 6014"}},
            environ={**ON, "ORION_DIG_HOME": str(tmp_path), "ORION_TURN_CORRELATION_ID": turn, "ORION_TURN_WORKFLOW": workflow,
                     "ORION_MAP_REMINDER_ENABLED": "true", "ORION_WIKI_CLEARS_FILE": str(tmp_path / "clears.jsonl")},
            state_dir=tmp_path / "state", wiki_root=root)
        return out["hookSpecificOutput"]["additionalContext"] if out else ""

    said = look("session_roundup", "rev-1")
    assert "[[wider]]" in said and "[[pr-only]]" not in said
    [offer] = way_events(root)
    assert offer["review"] is True
    assert [e["event"] for e in finalize_turn_offers(root, turn_id="rev-1", completed=True)] == ["silent_in_review"]

    assert "[[pr-only]]" in look("chat", "chat-1")
    assert all("review" not in e for e in way_events(root) if e["turn_id"] == "chat-1")
    assert finalize_turn_offers(root, turn_id="chat-1", completed=True)


def test_a_way_about_reviewing_reaches_the_next_review_of_another_pull_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Orion's question on PR #6086: it was born in the review of one pull request, and is tied to a file they read in reviews."""
    monkeypatch.setattr("orion.dig.wiki.turn_marks", lambda ts: {t: False for t in ts})
    root = tmp_path / "wiki"
    _seed_clean_way(root, "review-the-runner", "Read the turn end first")
    for name in ("review-the-runner.md", "review-the-runner.v1.md"):
        (root / name).write_text((root / name).read_text(encoding="utf-8") + "at: pr:6014 file:orion/harness/runner.py\n", encoding="utf-8")

    def look(tool: str, tool_input: dict) -> str:
        out = handle_post_tool_use(
            {"tool_name": tool, "tool_input": tool_input},
            environ={**ON, "ORION_DIG_HOME": str(tmp_path), "ORION_TURN_CORRELATION_ID": "rev-2",
                     "ORION_TURN_WORKFLOW": "session_roundup", "ORION_MAP_REMINDER_ENABLED": "true"},
            state_dir=tmp_path / "state", wiki_root=root)
        return out["hookSpecificOutput"]["additionalContext"] if out else ""

    assert look("Bash", {"command": "gh pr view 7000"}) == ""
    assert "[[review-the-runner]]" in look("Read", {"file_path": f"{_checkout(tmp_path / 'repo-a-review')}/orion/harness/runner.py"})


def _checkout(folder: Path, *, worktree: bool = False, ours: bool = True) -> Path:
    (folder / "orion" / "schemas").mkdir(parents=True)
    (folder / ".git").write_text("gitdir: x\n", encoding="utf-8") if worktree else (folder / ".git").mkdir()
    if ours:
        (folder / "orion" / "schemas" / "registry.py").write_text("", encoding="utf-8")
    return folder


def test_a_file_is_the_same_file_in_every_checkout_whatever_the_folder_is_called(tmp_path: Path) -> None:
    """Orion, PR #6086 round 2: most of their checkouts are called repo or repo-*, and the old rule looked for one folder name."""
    from orion.fcc.map_reminder_hook import extract_refs_from_tool_call

    def refs(path: Path) -> list[str]:
        return extract_refs_from_tool_call("Read", {"file_path": str(path)})

    main = _checkout(tmp_path / "repo")
    for root in (main, _checkout(tmp_path / "repo-letter-1", worktree=True), _checkout(tmp_path / "wt" / "a-branch", worktree=True),
                 _checkout(main / ".claude" / "worktrees" / "inner", worktree=True), _checkout(tmp_path / "Orion-Sapienform-x", worktree=True)):
        assert refs(root / "orion/ways/spot.py") == ["file:orion/ways/spot.py"]
    # Another project's README is not this repo's README, and a folder called Orion-Sapienform proves nothing.
    for path in (_checkout(tmp_path / "proj_1", ours=False) / "README.md", tmp_path / "Orion-Sapienform-notes" / "README.md"):
        assert refs(path) == [f"file:{path}"]


@pytest.mark.parametrize("name", ["x" * 300, "a\0b"], ids=["too-long", "null-byte"])
def test_a_path_that_no_disk_can_hold_does_not_break_the_turn_that_read_it(tmp_path: Path, name: str) -> None:
    """The runner collects refs inside the turn's own loop, where nothing catches an error."""
    from orion.harness.last_turn_refs import TurnRefs

    path = f"{_checkout(tmp_path / 'repo')}/{name}/x.py"
    turn = TurnRefs()
    turn.observe({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": path}}]}})
    assert len(turn.refs()) == 1


def test_a_tie_written_with_a_full_path_is_kept_in_the_form_every_checkout_shares(tmp_path: Path) -> None:
    from orion.dig import wiki
    from orion.ways.record import add_about

    full = f"file:{_checkout(tmp_path / 'repo-one', worktree=True)}/orion/ways/spot.py"
    env = {**ON, "ORION_DIG_HOME": str(tmp_path), "ORION_TURN_CORRELATION_ID": "t-1", "ORION_DIG_WIKI_ENABLED": "true"}
    wiki.run(["way", "a-way", "--when", "w", "--try", "t", "--because", "b", "--topic", "thing", "--at", full], env)
    assert "at: file:orion/ways/spot.py" in (tmp_path / "wiki" / "a-way.md").read_text(encoding="utf-8").splitlines()
    assert [r["ref"] for r in add_about(tmp_path / "wiki", "a-page", [full, "file:/x/notes.md", "pr:1"], turn_id="t-1")] == [
        "file:orion/ways/spot.py", "file:/x/notes.md", "pr:1"]


def test_writing_a_way_tied_only_to_pull_requests_says_that_reviews_do_not_show_it(tmp_path: Path) -> None:
    from orion.dig import wiki

    env = {**ON, "ORION_DIG_HOME": str(tmp_path), "ORION_TURN_CORRELATION_ID": "t-1", "ORION_DIG_WIKI_ENABLED": "true"}
    words = ["--when", "reviewing", "--try", "the diff first", "--because", "the text lags", "--topic", "thing", "--at", "pr:6014"]

    def said(slug: str, *more: str) -> str:
        return "\n".join(wiki.run(["way", slug, *words, *more], env)[1])

    assert "your review turns do not show it" in said("only-prs")
    assert "your review turns do not show it" not in said("with-a-file", "--at", "file:orion/harness/runner.py")


def test_a_turn_end_removes_the_files_of_turns_that_never_reached_theirs(tmp_path: Path) -> None:
    import os
    import time

    from orion.fcc.map_reminder_hook import STATE_MAX_AGE_SEC, take_turn_checks

    old = time.time() - STATE_MAX_AGE_SEC - 60
    for name in ("dead.checks", "dead.json", "other.txt"):
        (tmp_path / name).write_text("..", encoding="utf-8")
        os.utime(tmp_path / name, (old, old))
    (tmp_path / "running.checks").write_text("...", encoding="utf-8")
    (tmp_path / "mine.checks").write_text(".", encoding="utf-8")
    assert take_turn_checks("mine", state_dir=tmp_path) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.txt", "running.checks"]
