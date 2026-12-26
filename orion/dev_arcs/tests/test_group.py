from datetime import datetime, timezone

from orion.dev_arcs.group import (
    MAIN_ARCS_CAP,
    WINDOW_DAYS,
    arc_status,
    build_payload,
    denver_today,
    merged_cutoff,
    spec_paths_of,
)

SPEC_A = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
SPEC_B = "docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md"


def test_spec_paths_keep_only_top_level_spec_markdown():
    assert spec_paths_of([
        SPEC_A,
        "docs/superpowers/specs/assets/x.png",
        "services/orion-hub/app/x.py",
        "docs/superpowers/specs/nested/no.md",
    ]) == [SPEC_A]


def test_status_words():
    assert arc_status([]) == "spec only"
    assert arc_status([{"state": "draft"}]) == "draft"
    assert arc_status([{"state": "open"}]) == "open"
    assert arc_status([{"state": "merged"}, {"state": "open"}]) == "partly landed"
    assert arc_status([{"state": "merged"}]) == "landed"


def test_two_specs_three_prs_two_sessions_and_a_shared_pr():
    prs = [
        {"number": 1, "title": "draft mem", "state": "draft", "draft": True,
         "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A]},
        {"number": 2, "title": "open sky", "state": "open", "draft": False,
         "merged_at": None, "updated_at": "2026-12-25T13:00:00Z", "files": [SPEC_B]},
        {"number": 3, "title": "merged both", "state": "merged", "draft": False,
         "merged_at": "2026-12-24T10:00:00Z", "updated_at": "2026-12-24T10:00:00Z",
         "files": [SPEC_A, SPEC_B, "orion/x.py"]},
        {"number": 4, "title": "no spec", "state": "open", "draft": False,
         "merged_at": None, "updated_at": "2026-12-25T11:00:00Z", "files": ["README.md"]},
    ]
    sessions = [
        {"id": "s1", "title": "mem work", "source": "claude", "headless": False,
         "running": True, "worktree": "/wt/mem", "branch": "feat/mem",
         "specs": [SPEC_A], "prs": [1], "last_at": "2026-12-25T14:00:00Z"},
        {"id": "s2", "title": "sky work", "source": "cursor", "headless": False,
         "running": False, "worktree": "/wt/sky", "branch": "feat/sky",
         "specs": [SPEC_B], "prs": [2], "last_at": "2026-12-24T09:00:00Z"},
        {"id": "s3", "title": "loose", "source": "claude", "headless": True,
         "running": True, "worktree": "/wt/x", "branch": "feat/x",
         "specs": [], "prs": [], "last_at": "2026-12-25T08:00:00Z"},
    ]
    page = build_payload(day="2026-12-25", prs=prs, sessions=sessions,
                         sources={"github": {"status": "ok"}, "universe": {"status": "ok"}})
    by_spec = {a["spec"]: a for a in page["arcs"]}
    assert set(by_spec) == {SPEC_A, SPEC_B}
    assert by_spec[SPEC_A]["status"] == "partly landed"
    assert by_spec[SPEC_A]["session_running"] is True
    assert SPEC_B in by_spec[SPEC_A]["shared_with"]
    assert SPEC_A in by_spec[SPEC_B]["shared_with"]
    assert [p["number"] for p in page["no_spec"]["prs"]] == [4]
    assert [s["id"] for s in page["unmatched_sessions"]] == ["s3"]
    assert page["main_arcs"][0]["spec"] in (SPEC_A, SPEC_B)
    assert "prompt" not in str(page)


def test_window_and_cap_constants():
    assert WINDOW_DAYS == 7
    assert MAIN_ARCS_CAP == 12


def test_mixed_draft_and_open_is_open():
    assert arc_status([{"state": "draft"}, {"state": "open"}]) == "open"


def test_spec_paths_keep_more_than_five_and_dedupe():
    paths = [f"docs/superpowers/specs/2026-12-2{i}-arc-design.md" for i in range(6)]
    assert spec_paths_of(paths + [paths[0]]) == paths


def test_session_edited_spec_with_no_pr_is_spec_only():
    page = build_payload(
        day="2026-12-25",
        prs=[],
        sessions=[{
            "id": "s1", "title": "spec work", "source": "claude", "headless": False,
            "running": True, "worktree": "/wt/a", "branch": "feat/a",
            "specs": [SPEC_A], "prs": [], "last_at": "2026-12-25T14:00:00Z",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    assert len(page["arcs"]) == 1
    arc = page["arcs"][0]
    assert arc["spec"] == SPEC_A
    assert arc["status"] == "spec only"
    assert arc["session_running"] is True
    assert "no PR yet" in arc["left"]
    assert page["main_arcs"][0]["spec"] == SPEC_A


def test_session_joins_arc_through_linked_pr():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 9, "title": "open mem", "state": "open", "draft": False,
            "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A],
        }],
        sessions=[{
            "id": "s9", "title": "pr work", "source": "cursor", "headless": False,
            "running": False, "worktree": "/wt/pr", "branch": "feat/pr",
            "specs": [], "prs": [9], "last_at": "2026-12-25T13:00:00Z",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    assert [s["id"] for s in page["arcs"][0]["sessions"]] == ["s9"]
    assert page["unmatched_sessions"] == []


def test_session_on_leftover_pr_goes_to_no_spec_sessions():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 4, "title": "no spec", "state": "open", "draft": False,
            "merged_at": None, "updated_at": "2026-12-25T11:00:00Z", "files": ["README.md"],
        }],
        sessions=[{
            "id": "s4", "title": "readme", "source": "claude", "headless": False,
            "running": False, "worktree": "/wt/r", "branch": "feat/r",
            "specs": [], "prs": [4], "last_at": "2026-12-25T11:30:00Z",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    assert page["arcs"] == []
    assert [s["id"] for s in page["no_spec"]["sessions"]] == ["s4"]
    assert page["unmatched_sessions"] == []


def test_landed_arc_with_running_session_stays_landed():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 3, "title": "merged mem", "state": "merged", "draft": False,
            "merged_at": "2026-12-24T10:00:00Z", "updated_at": "2026-12-24T10:00:00Z",
            "files": [SPEC_A],
        }],
        sessions=[{
            "id": "s1", "title": "still going", "source": "claude", "headless": False,
            "running": True, "worktree": "/wt/mem", "branch": "feat/mem",
            "specs": [SPEC_A], "prs": [3], "last_at": "2026-12-25T14:00:00Z",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    arc = page["arcs"][0]
    assert arc["status"] == "landed"
    assert arc["session_running"] is True
    assert page["main_arcs"][0]["status"] == "landed"
    assert page["main_arcs"][0]["session_running"] is True


def test_payload_drops_prompt_and_transcript_fields():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 1, "title": "draft mem", "state": "draft", "draft": True,
            "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A],
        }],
        sessions=[{
            "id": "s1", "title": "mem work", "source": "claude", "headless": False,
            "running": True, "worktree": "/wt/mem", "branch": "feat/mem",
            "specs": [SPEC_A], "prs": [1], "last_at": "2026-12-25T14:00:00Z",
            "prompt": "secret prompt", "last_prompt": "secret last",
            "transcript": "secret transcript",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    dumped = str(page)
    assert "secret prompt" not in dumped
    assert "secret last" not in dumped
    assert "secret transcript" not in dumped
    session = page["arcs"][0]["sessions"][0]
    assert "prompt" not in session
    assert "last_prompt" not in session
    assert "transcript" not in session


def test_main_arcs_cap_records_the_cut():
    prs = []
    for i in range(MAIN_ARCS_CAP + 2):
        spec = f"docs/superpowers/specs/2026-12-25-arc-{i:02d}-design.md"
        prs.append({
            "number": i + 1, "title": f"open {i}", "state": "open", "draft": False,
            "merged_at": None, "updated_at": f"2026-12-25T{10 + (i % 10):02d}:00:00Z",
            "files": [spec],
        })
    page = build_payload(
        day="2026-12-25", prs=prs, sessions=[],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    assert len(page["main_arcs"]) == MAIN_ARCS_CAP
    assert len(page["arcs"]) == MAIN_ARCS_CAP + 2
    assert page["cuts"] == [{"list": "main_arcs", "left_out": 2}]


def test_denver_today_and_merged_cutoff_use_denver_days():
    now = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)  # 01:00 Denver
    assert denver_today(now) == "2026-12-25"
    cutoff = merged_cutoff(now)
    assert cutoff == datetime(2026, 12, 19, 7, 0, tzinfo=timezone.utc)  # Denver midnight, 7-day window


def test_github_unread_payload_does_not_store_pr_shaped_status():
    page = build_payload(
        day="2026-12-25",
        prs=[],
        sessions=[{
            "id": "s1", "title": "spec work", "source": "claude", "headless": False,
            "running": True, "worktree": "/wt/a", "branch": "feat/a",
            "specs": [SPEC_A], "prs": [], "last_at": "2026-12-25T14:00:00Z",
        }],
        sources={
            "github": {"status": "UNREAD", "reason": "github down"},
            "universe": {"status": "ok"},
        },
    )
    dumped = str(page)
    assert page["sources"]["github"]["status"] == "UNREAD"
    assert "spec only" not in dumped
    assert "no PR yet" not in dumped
    assert page["arcs"], "session spec still makes an arc"
    arc = page["arcs"][0]
    assert arc["status"] != "spec only"
    assert "no PR yet" not in (arc.get("left") or [])
    assert page["main_arcs"][0]["status"] != "spec only"
    assert "no PR yet" not in (page["main_arcs"][0].get("left") or [])


def test_unknown_live_state_is_kept_and_is_not_session_running():
    page = build_payload(
        day="2026-12-25",
        prs=[{
            "number": 2, "title": "open mem", "state": "open", "draft": False,
            "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A],
        }],
        sessions=[{
            "id": "s-unknown", "title": "cursor chat", "source": "cursor", "headless": False,
            "running": False, "running_unknown": True, "worktree": "/wt/x", "branch": "feat/x",
            "specs": [SPEC_A], "prs": [2], "last_at": "2026-12-25T14:00:00Z",
        }],
        sources={"github": {"status": "ok"}, "universe": {"status": "ok"}},
    )
    sess = page["arcs"][0]["sessions"][0]
    assert sess["running"] is False
    assert sess["running_unknown"] is True
    assert page["arcs"][0]["session_running"] is False
    assert "session running" not in str(page["arcs"][0]["left"])


def test_universe_unread_payload_does_not_store_session_running_false():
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
    assert page["sources"]["universe"]["status"] == "UNREAD"
    assert page["arcs"][0]["session_running"] is None
    assert page["main_arcs"][0]["session_running"] is None

