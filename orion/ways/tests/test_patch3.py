"""Patch 3 tests: PostToolUse hook, Door 2 shapes, chat-start/pursuit-start reminders,
way_moment temporal self, daily letter, dreams, Prime, weekly sitting, and Hub ways/map API.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.fcc.map_reminder_hook import handle_post_tool_use, hook_entry
from orion.harness.prefix import compile_harness_prefix
from orion.orion_day.ways_day import WAYS_HEADING, gather_ways_day, strip_ways_section_for_self_now, ways_section
from orion.prime.ways import PrimeWayMoveV1, ways_for_concern
from orion.temporal_self.now import HELD_FROM_READERS, now_label
from orion.temporal_self.sources import adapt
from orion.ways.chat_start import build_chat_start_reminder, build_pursuit_start_reminder, extract_chat_named_refs
from orion.ways.dream_material import way_pairs_at_same_spot
from orion.ways.moments import read_way_moments
from orion.ways.record import add_about, append_way_event, finalize_turn_offers, way_stats
from orion.ways.sitting import ask_sitting, build_weekly_sitting, decline_sitting, sitting_due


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


def test_post_tool_use_hook_fires_once_per_slug_and_skips_helpers(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "check-pr", "Always check the live diff", ref="pr:6014")
    state_dir = tmp_path / "state"
    env = {
        "ORION_DIG_HOME": str(tmp_path),
        "ORION_TURN_CORRELATION_ID": "t-live-1",
        "ORION_TURN_WORKFLOW": "chat",
        "ORION_WAYS_ENABLED": "true",
        "ORION_MAP_REMINDER_ENABLED": "true",
        "ORION_WIKI_CLEARS_FILE": str(tmp_path / "clears.jsonl"),
    }
    # Clear the seeded version so load_map_index treats it clean without DB.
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
        refs=extract_chat_named_refs(recent_turns=[{"content": "Looking at PR #6014 now"}]),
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
    append_way_event(root, "offered", "w1", turn_id="t-cut-2", spot="pr:6014", can_answer=True)
    finalize_turn_offers(root, turn_id="t-cut-2", completed=False)
    assert not _in_cooldown(way_events(root, "w1"), "pr:6014", datetime.now(timezone.utc))

    # Pursuit start supports Door 2 shapes.
    pblock = build_pursuit_start_reminder(
        pursuit_id="pursuit_0123456789ab", shapes=["back_after_rest"],
        turn_id="t-p1", wiki_root=root,
        pages_by_slug={
            "w1": {"slug": "w1", "kind": "way", "title": "First way title", "links": [], "shapes": ["back_after_rest"], "topic": "thing"},
        },
        clean_slugs={"w1"},
        environ={"ORION_WAYS_ENABLED": "true", "ORION_MAP_REMINDER_ENABLED": "true"},
    )
    assert pblock == "On your map: [[w1]] First way title"


def test_way_moment_temporal_self_and_curiosity_hold(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "check-pr", "Always check the live diff", written="2026-12-29T06:00:00Z")
    append_way_event(root, "rested", "check-pr", turn_id="t2")

    lo = datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)
    hi = datetime.now(timezone.utc) + timedelta(days=1)  # "rested" above is stamped with the real clock
    # Marked way (not in clean_slugs) has title redacted to None.
    redacted_rows = read_way_moments(root, lo, hi, clean_slugs=set(), environ={"ORION_WAYS_ENABLED": "true"})
    assert redacted_rows[0]["title"] is None
    # Clean way keeps its title.
    rows = read_way_moments(root, lo, hi, clean_slugs={"check-pr"}, environ={"ORION_WAYS_ENABLED": "true"})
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

    day = gather_ways_day(root, lo, hi, environ={"ORION_WAYS_ENABLED": "true"})
    sec = ways_section(day)
    assert sec.startswith(WAYS_HEADING)
    assert "[[check-pr]]" in sec

    # Stripped for "Who am I now?" while issue #5679 is open.
    combined = f"# Day\n\n{sec}\n\n## Later\nHello\n"
    stripped = strip_ways_section_for_self_now(combined)
    assert WAYS_HEADING not in stripped
    assert "## Later" in stripped and "Hello" in stripped

    # Disabled when ORION_WAYS_ENABLED=0.
    assert gather_ways_day(root, lo, hi, environ={"ORION_WAYS_ENABLED": "0"}) is None


def test_dream_pairs_prime_ways_and_weekly_sitting_brake(tmp_path: Path) -> None:
    root = tmp_path / "wiki"
    _seed_clean_way(root, "way-a", "Way A", ref="pr:6014")
    _seed_clean_way(root, "way-b", "Way B", ref="pr:6014")
    pages = {
        "way-a": {"slug": "way-a", "kind": "way", "title": "Way A", "links": ["missing-spot"], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "way-b": {"slug": "way-b", "kind": "way", "title": "Way B", "links": [], "at": ["pr:6014"], "shapes": [], "topic": "thing"},
        "marked-w": {"slug": "marked-w", "kind": "way", "title": "Marked", "links": [], "at": [], "shapes": [], "topic": "thing"},
    }
    clean = {"way-a", "way-b"}

    # Dreams: pair of clean ways at same spot.
    pairs = way_pairs_at_same_spot(root, pages_by_slug=pages, clean_slugs=clean, environ={"ORION_WAYS_ENABLED": "true"})
    assert len(pairs) == 1 and pairs[0]["spot"] == "pr:6014"

    # Prime: sees clean ways for concern, move schema validates.
    chosen, block = ways_for_concern(root, refs=["pr:6014"], pages_by_slug=pages, clean_slugs=clean, environ={"ORION_WAYS_ENABLED": "true"})
    assert len(chosen) >= 1 and block.startswith("ON YOUR MAP")
    move = PrimeWayMoveV1(kind="use_way", slug="way-a", turn_id="t-prime", spot="pr:6014", expect="works")
    assert move.kind == "use_way"

    # Weekly sitting: names loose ends, blank spots, marked ways; never unanswered reminders; 2-decline brake.
    now = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc)
    assert sitting_due(root, now=now, environ={"ORION_WAYS_ENABLED": "true"}) is True
    sit = build_weekly_sitting(root, pages_by_slug=pages, clean_slugs=clean, now=now, environ={"ORION_WAYS_ENABLED": "true"})
    assert "missing-spot" in sit["blank_spots"]
    assert "marked-w" in sit["marked_ways"]
    assert "way-b" in sit["loose_ends"]
    assert sitting_due(root, now=now + timedelta(days=3), environ={"ORION_WAYS_ENABLED": "true"}) is False
    assert sitting_due(root, now=now + timedelta(days=8), environ={"ORION_WAYS_ENABLED": "true"}) is True

    decline_sitting(root, now=now)
    assert sitting_due(root, now=now + timedelta(days=8), environ={"ORION_WAYS_ENABLED": "true"}) is True
    decline_sitting(root, now=now + timedelta(days=8))
    assert sitting_due(root, now=now + timedelta(days=30), environ={"ORION_WAYS_ENABLED": "true"}) is False
    ask_sitting(root)
    assert sitting_due(root, now=now + timedelta(days=30), environ={"ORION_WAYS_ENABLED": "true"}) is True
