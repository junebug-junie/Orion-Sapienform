from orion.dev_arcs.render import render_lines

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
    payload = {
        **PAYLOAD,
        "main_arcs": [],
        "arcs": [],
        "no_spec": {"prs": [], "sessions": []},
        "sources": {
            "github": {"status": "UNREAD", "reason": "github down"},
            "universe": {"status": "ok"},
        },
    }
    text = "\n".join(render_lines(payload, written_at="2026-12-25T13:00:00Z",
                                  stale=False, write_enabled=True))
    assert "UNREAD" in text and "github down" in text
    assert "0 PRs" not in text
    assert "no sessions" not in text


def test_main_arc_uses_filename_and_left():
    lines = render_lines(PAYLOAD, written_at="2026-12-25T13:00:00Z", stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert "Main arcs:" in text
    assert any(ln.startswith("a.md  open") and "open PR #2" in ln for ln in lines)
    assert "docs/superpowers/specs/a.md" not in "\n".join(
        ln for ln in lines if ln.startswith("a.md")
    )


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
