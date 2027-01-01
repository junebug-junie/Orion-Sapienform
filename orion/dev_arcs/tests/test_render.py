from datetime import datetime, timezone

from orion.dev_arcs.group import build_payload
from orion.dev_arcs.render import render_lines

SPEC_A = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
SESSION_SPEC_WORK = {
    "id": "s1", "title": "spec work", "source": "claude", "headless": False,
    "running": True, "worktree": "/wt/a", "branch": "feat/a",
    "specs": [SPEC_A], "prs": [], "last_at": "2026-12-25T14:00:00Z",
}

PAYLOAD = {
    "day": "2026-12-25",
    "main_arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open",
                   "left": ["open PR #2"], "session_running": True}],
    "arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open",
              "session_running": True, "prs": [{"number": 2, "title": "open sky", "state": "open"}],
              "sessions": [{"title": "sky work", "running": True, "branch": "feat/sky",
                            "worktree": "/wt/sky", "source": "cursor", "headless": False}],
              "done": [], "left": ["open PR #2"], "shared_with": []}],
    "no_spec": {"prs": [], "sessions": []},
    "unmatched_sessions": [],
    "cuts": [],
    "sources": {"github": {"status": "ok"}, "universe": {"status": "UNREAD", "reason": "map down"}},
}


def test_render_names_status_and_unread_never_zero():
    lines = render_lines(PAYLOAD, written_at="2026-12-25T13:00:00Z", stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert "Work in play 2026-12-25" in text
    assert "open" in text and "session running" in text
    assert "UNREAD" in text and "map down" in text
    assert "0 sessions" not in text
    assert "PR #2" in text


def test_no_page_and_write_off():
    assert render_lines({}, written_at=None, stale=False, write_enabled=True) == [
        "no work-in-play page yet"
    ]
    assert "daily write is off" in render_lines({}, written_at=None, stale=False, write_enabled=False)[0]


def test_first_line_written_at_and_stale():
    lines = render_lines(PAYLOAD, written_at="2026-12-25T13:00:00Z", stale=True, write_enabled=True)
    assert lines[0].startswith("Work in play 2026-12-25")
    assert "written 2026-12-25T13:00:00Z" in lines[0]
    assert "STALE" in lines[0]


def test_github_unread_never_prints_zero_prs():
    page = build_payload(
        day="2026-12-25",
        prs=[],
        sessions=[SESSION_SPEC_WORK],
        sources={
            "github": {"status": "UNREAD", "reason": "github down"},
            "universe": {"status": "ok"},
        },
    )
    lines = render_lines(page, written_at="2026-12-25T13:00:00Z",
                         stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert page["arcs"], "grouped page must keep the session's spec arc"
    assert "UNREAD" in text and "github down" in text
    assert "0 PRs" not in text
    assert "no sessions" not in text
    assert "no PR yet" not in text
    assert "spec only" not in text
    assert "PRs UNREAD" in text
    assert "spec work" in text
    assert "session running" in text
    main_line = next(ln for ln in lines if ln.startswith("2026-12-24-living-memory-design.md"))
    assert "PRs UNREAD" in main_line
    assert "no PR yet" not in main_line
    assert "spec only" not in main_line


def test_universe_unread_main_arc_marks_sessions_unread():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 2, "title": "open mem", "state": "open", "draft": False,
            "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A],
        }],
        sessions=[],
        sources={
            "github": {"status": "ok"},
            "universe": {"status": "UNREAD", "reason": "map down"},
        },
    )
    lines = render_lines(page, written_at="2026-12-25T13:00:00Z",
                         stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert page["arcs"][0]["session_running"] is None
    assert "UNREAD" in text and "map down" in text
    assert "0 sessions" not in text
    main_line = next(ln for ln in lines if ln.startswith("2026-12-24-living-memory-design.md"))
    assert "sessions UNREAD" in main_line
    assert "session running" not in main_line


def test_missing_sources_are_not_a_successful_empty_read():
    page = {
        "day": "2026-12-25",
        "main_arcs": [],
        "arcs": [],
        "no_spec": {"prs": [], "sessions": []},
        "unmatched_sessions": [],
        "cuts": [],
    }
    text = "\n".join(render_lines(page, written_at="2026-12-25T13:00:00Z",
                                  stale=False, write_enabled=True))
    assert "github UNREAD" in text
    assert "universe UNREAD" in text
    assert "PRs UNREAD" in text
    assert "sessions UNREAD" in text
    assert "0 PRs" not in text
    assert "0 sessions" not in text


def test_main_arc_uses_filename_and_left():
    lines = render_lines(PAYLOAD, written_at="2026-12-25T13:00:00Z", stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert "Main arcs:" in text
    assert any(ln.startswith("a.md  open") and "open PR #2" in ln for ln in lines)
    assert "docs/superpowers/specs/a.md" not in "\n".join(
        ln for ln in lines if ln.startswith("a.md")
    )


def test_unknown_session_is_not_printed_as_ended():
    payload = {
        **PAYLOAD,
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
        "arcs": [{
            **PAYLOAD["arcs"][0],
            "session_running": False,
            "sessions": [{
                "title": "cursor chat", "source": "cursor", "running": False,
                "running_unknown": True, "branch": "feat/x", "worktree": "/wt/x",
                "headless": False,
            }],
        }],
        "main_arcs": [{**PAYLOAD["main_arcs"][0], "session_running": False}],
    }
    text = "\n".join(render_lines(payload, written_at="2026-12-25T13:00:00Z",
                                  stale=False, write_enabled=True))
    assert "cursor chat" in text
    assert "unknown" in text
    assert "ended" not in text
    assert "session running" not in text


def test_render_prints_universe_snapshot_age_when_the_read_succeeds():
    payload = {
        **PAYLOAD,
        "sources": {
            "github": {"status": "ok"},
            "universe": {
                "status": "ok",
                "snapshot_built_at": "2026-12-25T14:50:00+00:00",
                "snapshot_age_seconds": 600,
            },
        },
    }
    written = datetime(2026, 12, 25, 15, tzinfo=timezone.utc)
    text = "\n".join(render_lines(payload, written_at="2026-12-25T15:00:00Z",
                                  stale=False, write_enabled=True, now=written))
    assert "universe snapshot 2026-12-25T14:50:00+00:00" in text
    assert "600 s old" in text
    assert "universe UNREAD" not in text
    later = "\n".join(render_lines(payload, written_at="2026-12-25T15:00:00Z",
                                   stale=False, write_enabled=True,
                                   now=datetime(2026, 12, 25, 16, tzinfo=timezone.utc)))
    assert "4200 s old" in later
    assert "600 s old" not in later
    github_down = {
        **payload,
        "sources": {
            "github": {"status": "UNREAD", "reason": "github down"},
            "universe": payload["sources"]["universe"],
        },
    }
    unread = "\n".join(render_lines(github_down, written_at="2026-12-25T15:00:00Z",
                                    stale=False, write_enabled=True, now=written))
    assert "github UNREAD" in unread
    assert "universe snapshot 2026-12-25T14:50:00+00:00" in unread
    assert "600 s old" in unread


def test_arc_lists_pr_and_session_fields():
    payload = {
        **PAYLOAD,
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
    }
    text = "\n".join(render_lines(payload, written_at="2026-12-25T13:00:00Z",
                                  stale=False, write_enabled=True))
    assert "open sky" in text
    assert "sky work" in text
    assert "feat/sky" in text
    assert "/wt/sky" in text
    assert "cursor" in text


def test_no_spec_unmatched_and_cuts():
    payload = {
        **PAYLOAD,
        "no_spec": {
            "prs": [{"number": 4, "title": "no spec", "state": "open"}],
            "sessions": [],
        },
        "unmatched_sessions": [{
            "title": "loose", "running": True, "branch": "feat/x",
            "worktree": "/wt/x", "source": "claude", "headless": True,
        }],
        "cuts": [{"list": "main_arcs", "left_out": 3}],
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
    }
    text = "\n".join(render_lines(payload, written_at="2026-12-25T13:00:00Z",
                                  stale=False, write_enabled=True))
    assert "no spec" in text
    assert "PR #4" in text
    assert "sessions with no arc" in text
    assert "loose" in text
    assert "headless" in text
    assert "cut: main_arcs left out 3" in text
