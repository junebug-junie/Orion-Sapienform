import asyncio
from datetime import datetime, timezone

from orion.dev_arcs.gather import gather, join_sessions, list_prs, list_sessions, pr_state
from orion.dev_arcs.group import build_payload, merged_cutoff
from orion.dev_arcs.render import render_lines


def test_pr_state_draft_open_merged():
    assert pr_state({"draft": True, "merged_at": None, "state": "open"}) == "draft"
    assert pr_state({"draft": False, "merged_at": None, "state": "open"}) == "open"
    assert pr_state({"draft": False, "merged_at": "2026-12-24T00:00:00Z", "state": "closed"}) == "merged"


def test_join_sessions_takes_specs_from_snapshot_and_live_from_table():
    snapshot = {"sessions": [{
        "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "specs": ["docs/superpowers/specs/2026-12-24-living-memory-design.md",
                  "docs/superpowers/specs/assets/x.png"],
        "prs": [1],
        "last_at": "2026-12-25T12:00:00Z",
        "workstream": "mem",
    }]}
    table = {"sessions": [{
        "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "title": "mem work",
        "source": "claude",
        "headless": False,
        "branch": "feat/mem",
        "worktree_path": "/wt/mem",
        "last_at": "2026-12-25T12:00:00Z",
        "live": {"state": "tmux"},
        "last_prompt": "SECRET PROMPT",
        "prs": [{"number": 1}],
    }]}
    rows = join_sessions(snapshot, table)
    assert rows[0]["specs"] == ["docs/superpowers/specs/2026-12-24-living-memory-design.md"]
    assert rows[0]["running"] is True
    assert rows[0]["prs"] == [1]
    assert "SECRET" not in str(rows)
    assert "last_prompt" not in rows[0]


def test_github_failure_is_unread_not_zero(monkeypatch):
    async def boom(*_a, **_k):
        raise RuntimeError("github down")

    monkeypatch.setattr("orion.dev_arcs.gather.list_prs", boom)

    async def ok_universe(*_a, **_k):
        return [], {"status": "ok"}

    monkeypatch.setattr("orion.dev_arcs.gather.list_sessions", ok_universe)
    prs, sessions, sources = asyncio.run(gather(
        repo="junebug-junie/Orion-Sapienform",
        universe_url="http://map.test:8790",
        token="t",
        now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc),
    ))
    assert prs == []
    assert sources["github"]["status"] == "UNREAD"
    assert "github down" in sources["github"]["reason"]
    assert sources["universe"]["status"] == "ok"


def test_pr_state_drops_closed_unmerged():
    assert pr_state({"draft": False, "merged_at": None, "state": "closed"}) is None


def test_join_sessions_unknown_is_not_running_and_drops_prompts():
    sid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    snapshot = {"sessions": [{
        "id": sid,
        "specs": ["docs/superpowers/specs/2026-12-24-living-memory-design.md"],
        "prs": [2],
        "last_at": "2026-12-25T12:00:00Z",
        "last_prompt": "SNAPSHOT SECRET",
        "title": "first prompt secret",
        "transcript_path": "/tmp/secret.jsonl",
    }]}
    table = {"sessions": [{
        "id": sid,
        "title": "cursor chat",
        "source": "cursor",
        "headless": True,
        "branch": "feat/x",
        "worktree_path": "/wt/x",
        "last_at": "2026-12-25T12:00:00Z",
        "live": {"state": "unknown"},
        "first_prompt": "FIRST SECRET",
        "last_prompt": "LAST SECRET",
        "transcript_path": "/tmp/table.jsonl",
        "prs": [{"number": 2}],
    }]}
    rows = join_sessions(snapshot, table)
    assert rows[0]["running"] is False
    assert rows[0]["running_unknown"] is True
    assert rows[0]["worktree"] == "/wt/x"
    dumped = str(rows)
    assert "SECRET" not in dumped
    assert "first prompt secret" not in dumped
    assert "transcript" not in dumped
    for key in ("first_prompt", "last_prompt", "transcript", "transcript_path"):
        assert key not in rows[0]


def test_universe_failure_is_unread_not_zero(monkeypatch):
    async def ok_github(*_a, **_k):
        return [{"number": 1, "title": "open", "state": "open", "files": []}]

    monkeypatch.setattr("orion.dev_arcs.gather.list_prs", ok_github)

    async def boom(*_a, **_k):
        raise RuntimeError("map down")

    monkeypatch.setattr("orion.dev_arcs.gather.list_sessions", boom)
    prs, sessions, sources = asyncio.run(gather(
        repo="junebug-junie/Orion-Sapienform",
        universe_url="http://map.test:8790",
        token="t",
        now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc),
    ))
    assert [p["number"] for p in prs] == [1]
    assert sessions == []
    assert sources["universe"]["status"] == "UNREAD"
    assert "map down" in sources["universe"]["reason"]
    assert sources["github"]["status"] == "ok"


def test_list_prs_keeps_open_and_recent_merged_and_sets_draft_state(monkeypatch):
    import httpx

    now = datetime(2026, 12, 25, 15, tzinfo=timezone.utc)
    cutoff = merged_cutoff(now)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.url.params), request.headers.get("authorization")))
        path = request.url.path
        params = request.url.params
        if path == "/repos/o/r/pulls" and params.get("state") == "open":
            return httpx.Response(200, json=[
                {"number": 1, "title": "draft mem", "state": "open", "draft": True,
                 "merged_at": None, "updated_at": "2026-12-25T12:00:00Z"},
                {"number": 2, "title": "open sky", "state": "open", "draft": False,
                 "merged_at": None, "updated_at": "2026-12-25T13:00:00Z"},
            ])
        if path == "/repos/o/r/pulls" and params.get("state") == "closed":
            return httpx.Response(200, json=[
                {"number": 3, "title": "merged both", "state": "closed", "draft": False,
                 "merged_at": "2026-12-24T10:00:00Z", "updated_at": "2026-12-24T10:00:00Z"},
                {"number": 4, "title": "closed unmerged", "state": "closed", "draft": False,
                 "merged_at": None, "updated_at": "2026-12-24T11:00:00Z"},
                {"number": 5, "title": "old merge", "state": "closed", "draft": False,
                 "merged_at": "2026-12-01T10:00:00Z", "updated_at": "2026-12-01T10:00:00Z"},
            ])
        if path.endswith("/files"):
            n = path.split("/")[-2]
            files = {
                "1": ["docs/superpowers/specs/2026-12-24-living-memory-design.md"],
                "2": ["docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md"],
                "3": ["docs/superpowers/specs/2026-12-24-living-memory-design.md", "orion/x.py"],
            }.get(n, ["README.md"])
            return httpx.Response(200, json=[{"filename": f} for f in files])
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    prs = asyncio.run(list_prs(repo="o/r", token="tok", now=now))
    by_n = {p["number"]: p for p in prs}
    assert set(by_n) == {1, 2, 3}
    assert by_n[1]["state"] == "draft"
    assert by_n[2]["state"] == "open"
    assert by_n[3]["state"] == "merged"
    assert by_n[1]["files"] == ["docs/superpowers/specs/2026-12-24-living-memory-design.md"]
    assert all(auth == "Bearer tok" for _p, _q, auth in seen)
    merged_at = datetime.fromisoformat(str(by_n[3]["merged_at"]).replace("Z", "+00:00"))
    assert merged_at >= cutoff
    assert any(params.get("state") == "closed" and params.get("sort") == "updated"
               for _path, params, _auth in seen)


def test_one_pr_with_a_huge_file_list_is_marked_cut_and_the_rest_are_read(monkeypatch):
    import httpx

    spec = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
    pages = []

    def handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[
                {"number": n, "title": f"pr {n}", "state": "open", "draft": False,
                 "merged_at": None, "updated_at": "2026-12-25T12:00:00Z"} for n in (1, 2)
            ] if params.get("state") == "open" else [])
        if path == "/repos/o/r/pulls/1/files":
            pages.append(params["page"])
            return httpx.Response(200, json=[{"filename": f"data/{params['page']}-{i}.txt"} for i in range(100)])
        return httpx.Response(200, json=[{"filename": spec}])

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    prs = asyncio.run(list_prs(repo="o/r", token="tok", now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc)))
    assert len(pages) == 30
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    page = build_payload(day="2026-12-25", prs=prs, sessions=[], sources=ok)
    assert [p["number"] for p in page["arcs"][0]["prs"]] == [2]
    assert page["no_spec"]["prs"][0]["number"] == 1
    lines = render_lines(page, written_at=None, stale=False, write_enabled=True)
    assert any("PR #1" in ln and "file list cut" in ln for ln in lines)
    assert not any("PR #2" in ln and "file list cut" in ln for ln in lines)


def test_an_arc_whose_session_links_a_cut_pr_does_not_deny_that_pr():
    spec = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    pr = {"number": 1, "title": "huge", "state": "open", "files": ["data/x.txt"], "files_cut": True}
    session = {"id": "s", "title": "t", "running": False, "specs": [spec], "prs": [1]}
    arc = build_payload(day="2026-12-25", prs=[pr], sessions=[session], sources=ok)["arcs"][0]
    assert arc["status"] == "unknown"
    assert arc["left"] == ["PR #1 file list cut"]
    whole = {k: v for k, v in pr.items() if k != "files_cut"}
    arc = build_payload(day="2026-12-25", prs=[whole], sessions=[session], sources=ok)["arcs"][0]
    assert arc["status"] == "spec only"
    assert arc["left"] == ["no PR yet"]


def test_one_pr_file_read_failure_does_not_unread_the_rest(monkeypatch):
    import httpx

    spec = "docs/superpowers/specs/2026-12-24-living-memory-design.md"

    def handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[
                {"number": n, "title": f"pr {n}", "state": "open", "draft": False,
                 "merged_at": None, "updated_at": "2026-12-25T12:00:00Z"} for n in (1, 2)
            ] if params.get("state") == "open" else [])
        if path == "/repos/o/r/pulls/1/files":
            return httpx.Response(202, json={"message": "diff still being computed"})
        if path == "/repos/o/r/pulls/2/files":
            return httpx.Response(200, json=[{"filename": spec}])
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    prs = asyncio.run(list_prs(repo="o/r", token="tok", now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc)))
    by_n = {p["number"]: p for p in prs}
    assert by_n[1]["files"] == []
    assert by_n[1]["files_unread"] is True
    assert by_n[2]["files"] == [spec]
    assert "files_unread" not in by_n[2]
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    session = {"id": "s", "title": "t", "running": False, "specs": [spec], "prs": [1]}
    page = build_payload(day="2026-12-25", prs=prs, sessions=[session], sources=ok)
    assert page["sources"]["github"]["status"] == "ok"
    assert [p["number"] for p in page["arcs"][0]["prs"]] == [2]
    assert page["no_spec"]["prs"][0]["number"] == 1
    assert page["no_spec"]["prs"][0]["files_unread"] is True
    lines = render_lines(page, written_at=None, stale=False, write_enabled=True)
    assert "1 PR file list(s) UNREAD, an arc may be missing a PR" in lines[:3]
    assert any(ln.startswith("  PR #1") and "file list unread" in ln for ln in lines)
    assert not any(ln.startswith("  PR #2") and "file list unread" in ln for ln in lines)


def test_an_arc_whose_session_links_an_unread_pr_does_not_deny_that_pr():
    spec = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    pr = {"number": 1, "title": "flaky", "state": "open", "files": [], "files_unread": True}
    session = {"id": "s", "title": "t", "running": False, "specs": [spec], "prs": [1]}
    arc = build_payload(day="2026-12-25", prs=[pr], sessions=[session], sources=ok)["arcs"][0]
    assert arc["status"] == "unknown"
    assert arc["left"] == ["PR #1 file list unread"]


def test_an_unread_pr_keeps_other_arcs_from_reading_landed_or_no_pr_yet():
    a, b = ("docs/superpowers/specs/a.md", "docs/superpowers/specs/b.md")
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    prs = [{"number": 1, "title": "step 1", "state": "merged", "files": [a]},
           {"number": 2, "title": "step 2", "state": "open", "files": [], "files_unread": True}]
    sessions = [{"id": "s", "title": "t", "running": False, "specs": [a], "prs": [1, 2]},
                {"id": "u", "title": "u", "running": False, "specs": [b], "prs": []}]
    page = build_payload(day="2026-12-25", prs=prs, sessions=sessions, sources=ok)
    by = {x["spec"]: x for x in page["arcs"]}
    assert (by[a]["status"], by[a]["left"]) == ("unknown", ["PR #2 file list unread"])
    assert (by[b]["status"], by[b]["left"]) == ("unknown", ["no PR seen, 1 PR file list(s) unread or cut"])
    assert {m["spec"] for m in page["main_arcs"]} == {a, b}


def test_a_landed_arc_says_when_an_unlinked_file_list_was_not_read_whole():
    a, b = ("docs/superpowers/specs/a.md", "docs/superpowers/specs/b.md")
    landed = {"number": 1, "title": "all", "state": "merged", "files": [a]}
    session = {"id": "u", "title": "u", "running": False, "specs": [b], "prs": []}
    for flag in ("files_unread", "files_cut"):
        for universe in ("ok", "UNREAD"):
            prs = [landed, {"number": 2, "title": "x", "state": "open", "files": [], flag: True}]
            page = build_payload(day="2026-12-25", prs=prs, sessions=[session] if universe == "ok" else [],
                                 sources={"github": {"status": "ok"}, "universe": {"status": universe}})
            by = {x["spec"]: x for x in page["arcs"]}
            assert (by[a]["status"], by[a]["left"]) == ("landed", ["1 PR file list(s) unread or cut"])
            assert a not in {m["spec"] for m in page["main_arcs"]}
            if universe == "ok":
                assert by[b]["status"] == "unknown"
    ok = {"github": {"status": "ok"}, "universe": {"status": "ok"}}
    assert build_payload(day="2026-12-25", prs=[landed], sessions=[], sources=ok)["arcs"][0]["left"] == []
    # The arc's own cut PR is not another PR in doubt.
    own = build_payload(day="2026-12-25", prs=[{**landed, "files_cut": True}], sessions=[], sources=ok)["arcs"][0]
    assert (own["status"], own["left"]) == ("landed", [])


def test_a_rate_limit_on_every_file_list_is_github_unread_and_stops_asking(monkeypatch):
    import httpx

    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[
                {"number": n, "title": f"pr {n}", "state": "open", "draft": False,
                 "merged_at": None, "updated_at": "2026-12-25T12:00:00Z"} for n in range(1, 41)
            ] if params.get("state") == "open" else [])
        if path.endswith("/files"):
            asked.append(path)
        return httpx.Response(403, json={"message": "secondary rate limit"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    now = datetime(2026, 12, 25, 15, tzinfo=timezone.utc)
    prs, _sessions, sources = asyncio.run(gather(repo="o/r", universe_url="http://map.test", token="t", now=now))
    assert prs == []
    assert sources["github"]["status"] == "UNREAD" and "http_403" in sources["github"]["reason"]
    assert len(asked) == 5


def test_list_prs_http_error_raises(monkeypatch):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"message": "unavailable"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    raised = False
    try:
        asyncio.run(list_prs(repo="o/r", token="tok", now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc)))
    except Exception:
        raised = True
    assert raised, "list_prs must raise on HTTP error"


def test_list_sessions_joins_filters_window_and_reads_snapshot(monkeypatch):
    import httpx

    now = datetime(2026, 12, 25, 15, tzinfo=timezone.utc)
    live_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    recent_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    old_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        path = request.url.path
        if path == "/snapshot.json":
            return httpx.Response(200, json={"built_at": "2026-12-25T14:50:00+00:00", "sessions": [
                {"id": live_id, "specs": [
                    "docs/superpowers/specs/2026-12-24-living-memory-design.md",
                    "docs/superpowers/specs/assets/x.png",
                ], "prs": [1], "last_at": "2026-12-10T12:00:00Z",
                 "last_prompt": "SNAPSHOT SECRET"},
                {"id": recent_id, "specs": [], "prs": [2], "last_at": "2026-12-24T12:00:00Z"},
                {"id": old_id, "specs": [], "prs": [], "last_at": "2026-12-01T12:00:00Z"},
            ]})
        if path == "/sessions.json":
            assert request.url.params.get("limit") == "1000"
            assert request.url.params.get("headless") == "show"
            return httpx.Response(200, json={"sessions": [
                {"id": live_id, "title": "old but running", "source": "claude", "headless": False,
                 "branch": "feat/mem", "worktree_path": "/wt/mem",
                 "last_at": "2026-12-10T12:00:00Z", "live": {"state": "live"},
                 "last_prompt": "TABLE SECRET", "prs": [{"number": 1}]},
                {"id": recent_id, "title": "recent ended", "source": "cursor", "headless": True,
                 "branch": "feat/x", "worktree_path": "/wt/x",
                 "last_at": "2026-12-24T12:00:00Z", "live": {"state": "ended"},
                 "first_prompt": "FIRST SECRET", "prs": [{"number": 2}]},
                {"id": old_id, "title": "too old", "source": "claude", "headless": False,
                 "branch": "feat/old", "worktree_path": "/wt/old",
                 "last_at": "2026-12-01T12:00:00Z", "live": {"state": "ended"},
                 "prs": []},
            ]})
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    sessions, status = asyncio.run(list_sessions(universe_url="http://map.test:8790", now=now))
    assert status["status"] == "ok"
    assert status["snapshot_built_at"] == "2026-12-25T14:50:00+00:00"
    assert status["snapshot_age_seconds"] == 600
    ids = [s["id"] for s in sessions]
    assert live_id in ids
    assert recent_id in ids
    assert old_id not in ids
    live = next(s for s in sessions if s["id"] == live_id)
    assert live["running"] is True
    assert live["specs"] == ["docs/superpowers/specs/2026-12-24-living-memory-design.md"]
    assert live["prs"] == [1]
    dumped = str(sessions)
    assert "SECRET" not in dumped
    assert any(url.endswith("/snapshot.json") or "/snapshot.json" in url for url in seen)
    assert any("/sessions.json" in url and "limit=1000" in url and "headless=show" in url for url in seen)


def test_list_sessions_http_error_is_unread(monkeypatch):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": "map down"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    sessions, status = asyncio.run(list_sessions(
        universe_url="http://map.test:8790",
        now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc),
    ))
    assert sessions == []
    assert status["status"] == "UNREAD"
    assert status.get("reason")


def test_list_sessions_records_snapshot_age_from_the_table_when_snapshot_has_none(monkeypatch):
    import httpx

    now = datetime(2026, 12, 25, 15, tzinfo=timezone.utc)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/snapshot.json":
            return httpx.Response(200, json={"sessions": []})
        if request.url.path == "/sessions.json":
            return httpx.Response(200, json={"snapshot_built_at": "2026-12-25T14:00:00+00:00", "sessions": []})
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    sessions, status = asyncio.run(list_sessions(universe_url="http://map.test:8790", now=now))
    assert sessions == []
    assert status["status"] == "ok"
    assert status["snapshot_built_at"] == "2026-12-25T14:00:00+00:00"
    assert status["snapshot_age_seconds"] == 3600
