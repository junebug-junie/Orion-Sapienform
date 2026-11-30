"""Backfill (scripts/session_pr_backfill.py, issue #4062): a pull request whose hook never reached Hub
still gets a session thread, so Orion reviews it.

Lifecycle tests run on the in-memory store and again on Postgres (same ``run`` world as
test_session_roundup_loop.py). GitHub is a fake reader; the real reader's HTTP is checked with httpx's
mock transport."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.session_threads import pr_message  # noqa: E402
from scripts import session_pr_backfill as bfm  # noqa: E402
# The loop module and core the fakes patch (other hub tests re-import ``scripts`` during collection, so a
# fresh ``from scripts import session_roundup_loop`` here could be a different module object).
from test_session_roundup_loop import BOTH, answer, core, run, send_pr, srl, state  # noqa: E402

SPEC_PATH = "docs/superpowers/specs/2026-11-30-thing.md"
SPEC_TEXT = "# Thing\n\nA design for the thing.\n"
DIFF = ("diff --git a/services/x.py b/services/x.py\n--- a/services/x.py\n+++ b/services/x.py\n@@ -1 +1 @@\n-a\n+b\n"
        f"diff --git a/{SPEC_PATH} b/{SPEC_PATH}\n--- /dev/null\n+++ b/{SPEC_PATH}\n@@ -0,0 +1 @@\n+# Thing\n")


class _Client:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeReader:
    """GitHub for the backfill: ``prs`` as candidate_prs returns them; every PR has one code file and one spec."""

    def __init__(self, prs, *, ready=None, fail_list=False, fail_files=(), on_files=None):
        self.prs = list(prs)
        self.on_files = on_files
        self._ready = ready
        self.fail_list = fail_list
        self.fail_files = set(fail_files)
        self.list_calls = 0
        self.file_calls = []

    def ready(self):
        return self._ready

    def client(self):
        return _Client()

    async def candidate_prs(self, client, closed_since=None):
        self.list_calls += 1
        self.closed_since = closed_since
        if self.fail_list:
            raise RuntimeError("github down")
        return [dict(p) for p in self.prs]

    async def files(self, client, number):
        self.file_calls.append(number)
        if self.on_files is not None:
            await self.on_files(number)
        if number in self.fail_files:
            raise RuntimeError("files 500")
        return [{"path": "services/x.py", "additions": 1, "deletions": 1},
                {"path": SPEC_PATH, "additions": 3, "deletions": 0}]

    async def diff(self, client, number):
        return DIFF

    async def file_text(self, client, path, ref):
        assert ref.startswith("sha-")   # read at the PR's head commit
        return SPEC_TEXT


def pr(now, number, *, age=timedelta(minutes=30), state="open", merged_ago=None, branch=None):
    return {"number": number, "title": f"fix: thing {number}", "url": f"https://github.com/o/r/pull/{number}",
            "branch": branch or f"fix/thing-{number}", "head_sha": f"sha-{number}", "state": state,
            "created_at": now - age, "merged_at": (now - merged_ago) if merged_ago is not None else None}


def with_backfill(w, reader, **kw):
    bf = bfm.PrBackfill(reader=reader, clock=w.clock, **kw)
    w.loop = w.make_loop(backfill=bf)
    return bf


async def thread_of(w, number):
    rows = await srl.threads_for_pr(w.pool, number)
    assert len(rows) <= 1
    return rows[0] if rows else None


# --- the backfill opens the thread the hook would have opened ------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_a_pr_the_hook_never_delivered_gets_a_thread_with_its_diff_and_spec(mode, monkeypatch):
    async def scenario(w):
        reader = FakeReader([pr(w.clock.now, 4046)])
        with_backfill(w, reader)
        tick = await w.loop.tick()
        assert tick["backfill"]["sent"][0]["pr"] == 4046 and tick["backfill"]["sent"][0]["reason"] == "missed_intake"
        thread = await thread_of(w, 4046)
        assert thread["kind"] == core.KIND_PR_SPEC and thread["status"] == "held" and thread["source_ref"] == "pr:4046"
        assert thread["branch"] == "fix/thing-4046" and thread["session_id"] == bfm.SESSION_ID
        assert thread["pr_url"] == "https://github.com/o/r/pull/4046"
        _, turns = await state(w, thread["thread_id"])
        assert [t["speaker"] for t in turns] == ["session", "hub"]
        meta = turns[0]["meta"]
        assert meta["backfill"] is True and meta["backfill_reason"] == "missed_intake"
        # The same shape the hook sends: the code diff first (spec file filtered out of it), then the spec.
        assert [s.get("kind", "") for s in meta["spec"]] == ["diff", ""]
        assert "services/x.py" in meta["spec"][0]["text"] and SPEC_PATH not in meta["spec"][0]["text"].split("\n\n", 1)[1]
        assert meta["spec"][1]["path"] == SPEC_PATH and meta["spec"][1]["text"] == SPEC_TEXT.strip()
        assert turns[0]["body"].startswith("Hub backfill: pull request #4046 was opened at")
        assert "1 design spec file(s) and a code diff of 1 file(s)" in turns[0]["body"]
        assert "Orion has NOT read it yet" in turns[1]["body"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_never_two_threads_for_one_pr_and_a_hook_thread_is_never_touched(mode, monkeypatch):
    async def scenario(w):
        hooked = (await send_pr(w, pr=3456))["thread"]
        reader = FakeReader([pr(w.clock.now, 3456), pr(w.clock.now, 4046)])
        bf = with_backfill(w, reader)
        await w.loop.tick()
        before = {n: await thread_of(w, n) for n in (3456, 4046)}
        assert before[3456]["thread_id"] == hooked["thread_id"] and before[3456]["session_id"] == "sess-A"
        _, hooked_turns = await state(w, hooked["thread_id"])
        assert [t["speaker"] for t in hooked_turns] == ["session", "hub"]   # nothing added to the hook's thread
        # Run again (past the interval, and straight through run()): nothing new anywhere.
        w.clock.advance(seconds=bf.interval_sec + 1)
        tick = await w.loop.tick()
        assert tick["backfill"]["sent"] == [] and tick["backfill"]["missing"] == 0
        again = await bf.run(w.loop, w.pool)
        assert again["sent"] == []
        for n in (3456, 4046):
            assert (await thread_of(w, n))["thread_id"] == before[n]["thread_id"]
        _, turns = await state(w, before[4046]["thread_id"])
        assert [t["speaker"] for t in turns] == ["session", "hub"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_thread_a_hook_opens_while_the_backfill_reads_github_wins(mode, monkeypatch):
    async def scenario(w):
        async def hook_lands(number):   # the hook (or a hand send) gets there while the run reads GitHub
            await send_pr(w, pr=number, session="sess-A", branch="fix/thing-4046")

        with_backfill(w, FakeReader([pr(w.clock.now, 4046)], on_files=hook_lands))
        tick = await w.loop.tick()
        assert tick["backfill"]["sent"] == []
        thread = await thread_of(w, 4046)
        assert thread["session_id"] == "sess-A" and thread["worktree"] == "/wt/a" and thread["status"] == "held"
        _, turns = await state(w, thread["thread_id"])
        assert [t["speaker"] for t in turns] == ["session", "hub"] and not turns[0]["meta"].get("backfill")
        # The store's own guard (the race past intake's precheck): create_only never touches an existing thread.
        got = await srl.add_message(w.pool, thread_id=None, source_ref="pr:4046", kind="pr_spec", title="late",
                                    session_id=bfm.SESSION_ID, session_name=None, worktree=None, branch="x",
                                    pr_number=4046, pr_url=None, spec_paths=[], body="b", meta={},
                                    receipt=lambda tid: "r", create_only=True)
        assert got is None
        again, turns2 = await state(w, thread["thread_id"])
        assert again["session_id"] == "sess-A" and again["branch"] == "fix/thing-4046" and len(turns2) == 2

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_closed_thread_is_never_reopened(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=4046))["thread"]["thread_id"]
        if w.store is not None:
            w.store.threads[tid]["status"] = "closed"
        else:
            await w.pool.execute("UPDATE orion_session_thread SET status = 'closed' WHERE thread_id = $1", tid)
        loop = w.make_loop()
        got = await loop.intake(session_id=bfm.SESSION_ID, title="t", body="late", pr_number=4046,
                                backfill_reason="missed_intake")
        assert got["thread_exists"] is True
        thread, turns = await state(w, tid)
        assert thread["status"] == "closed" and len(turns) == 2

    run(mode, monkeypatch, scenario)


def test_which_prs_are_in_scope():
    now = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
    bf = bfm.PrBackfill(reader=FakeReader([]), merged_hours=48, open_max_age_days=14, clock=lambda: now)
    assert bf.reason_for(pr(now, 1), now) == "missed_intake"
    assert bf.reason_for(pr(now, 2, age=timedelta(minutes=3)), now) is None            # its hook may still be sending
    assert bf.reason_for(pr(now, 3, age=timedelta(days=30)), now) is None             # an old open PR
    assert bf.reason_for(pr(now, 4, state="closed", merged_ago=timedelta(hours=2)), now) == "merged_before_review"
    assert bf.reason_for(pr(now, 5, age=timedelta(days=5), state="closed", merged_ago=timedelta(hours=72)), now) is None
    assert bf.reason_for(pr(now, 6, state="closed"), now) is None                     # closed without merging
    assert bf.reason_for({**pr(now, 7), "created_at": None}, now) is None


@pytest.mark.parametrize("mode", BOTH)
def test_a_merged_pr_says_so_and_orion_is_told_it_is_merged(mode, monkeypatch):
    async def scenario(w):
        w.commenter.states[4037] = "merged"
        reader = FakeReader([pr(w.clock.now, 4037, age=timedelta(hours=3), state="closed",
                               merged_ago=timedelta(hours=2))])
        with_backfill(w, reader)
        await w.loop.tick()
        thread = await thread_of(w, 4037)
        _, turns = await state(w, thread["thread_id"])
        assert turns[0]["meta"]["backfill_reason"] == "merged_before_review"
        assert "was merged at" in turns[0]["body"] and "Hub posts nothing on the pull request" in turns[0]["body"]
        # The next round-up reads it like any thread; the prompt says why it is late and that it is merged.
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        [sub] = w.durable.submits
        assert tick["started"] and sub["thread_ids"] == [thread["thread_id"]]
        assert "[" + core.BACKFILL_LABELS["merged_before_review"] + "]" in sub["prompt"]
        assert core.pr_not_open_note(4037, "merged") in sub["prompt"]
        # Orion asks: the questions are stored, and NO comment goes on a merged PR (the commenter refuses it).
        w.durable.finish(tick["started"], answer((thread["thread_id"], "1. Why was this merged in 12 minutes?")))
        await w.loop.tick()
        thread2, turns2 = await state(w, thread["thread_id"])
        assert thread2["status"] == "asked" and turns2[-1]["speaker"] == "orion"

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_backfilled_open_pr_goes_through_the_normal_round_and_gets_a_pr_comment(mode, monkeypatch):
    async def scenario(w):
        with_backfill(w, FakeReader([pr(w.clock.now, 4046)]))
        await w.loop.tick()
        tid = (await thread_of(w, 4046))["thread_id"]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        [sub] = w.durable.submits
        assert "[" + core.BACKFILL_LABELS["missed_intake"] + "]" in sub["prompt"] and SPEC_TEXT.strip() in sub["prompt"]
        assert "services/x.py" in sub["prompt"]
        w.durable.finish(tick["started"], answer((tid, "1. Who reviews the parser change?")))
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert thread["status"] == "asked"
        assert w.commenter.posts and w.commenter.posts[0][0] == 4046 and w.commenter.branches == ["fix/thing-4046"]
        # The round counts like any thread's: one of the 3 question rounds is used.
        assert core.question_rounds_used([t for t in turns if t["speaker"] == "orion"]) == 1

    run(mode, monkeypatch, scenario)


# --- bounds and failures -----------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_at_most_max_per_run_oldest_first_and_once_per_interval(mode, monkeypatch):
    async def scenario(w):
        now = w.clock.now
        prs = [pr(now, n, age=timedelta(hours=10 - i)) for i, n in enumerate((101, 102, 103, 104, 105))]
        reader = FakeReader(prs)
        bf = with_backfill(w, reader, max_per_run=2, interval_sec=900)
        tick = await w.loop.tick()
        assert [s["pr"] for s in tick["backfill"]["sent"]] == [101, 102] and tick["backfill"]["left"] == 3
        # Inside the interval: GitHub is not read again.
        await w.loop.tick()
        assert reader.list_calls == 1
        w.clock.advance(seconds=901)
        assert [s["pr"] for s in (await w.loop.tick())["backfill"]["sent"]] == [103, 104]
        w.clock.advance(seconds=901)
        assert [s["pr"] for s in (await w.loop.tick())["backfill"]["sent"]] == [105]
        assert reader.list_calls == 3 and bf.status()["last_run"]["left"] == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_failures_are_soft_and_the_roundup_goes_on(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=3456))["thread"]["thread_id"]
        reader = FakeReader([pr(w.clock.now, 4046)], fail_list=True)
        with_backfill(w, reader)
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert tick["started"] and tick["backfill"]["error"] == "RuntimeError"
        assert (await state(w, tid))[0]["status"] == "reading"
        # One PR whose files cannot be read is skipped; the others are still sent.
        reader2 = FakeReader([pr(w.clock.now, 4046, age=timedelta(hours=2)), pr(w.clock.now, 4047)], fail_files={4046})
        bf2 = bfm.PrBackfill(reader=reader2, clock=w.clock)
        out = await bf2.maybe_run(w.loop, w.pool)
        assert [s["pr"] for s in out["sent"]] == [4047] and out["errors"] == 1 and await thread_of(w, 4046) is None
        # No token: GitHub is never called.
        reader3 = FakeReader([pr(w.clock.now, 4048)], ready="no_token")
        out = await bfm.PrBackfill(reader=reader3, clock=w.clock).maybe_run(w.loop, w.pool)
        assert out["skipped"] == "no_token" and reader3.list_calls == 0
        # Switched off: never runs.
        off = bfm.PrBackfill(reader=reader3, enabled=False, clock=w.clock)
        assert await off.maybe_run(w.loop, w.pool) is None and reader3.list_calls == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_pr_that_keeps_failing_never_blocks_newer_ones(mode, monkeypatch):
    async def scenario(w):
        now = w.clock.now
        reader = FakeReader([pr(now, 101, age=timedelta(hours=5)), pr(now, 102, age=timedelta(hours=1))],
                            fail_files={101})
        bf = bfm.PrBackfill(reader=reader, max_per_run=1, clock=w.clock)
        out = await bf.run(w.loop, w.pool)
        assert [s["pr"] for s in out["sent"]] == [102] and out["errors"] == 1
        for _ in range(bfm.MAX_PR_FAILURES):
            out = await bf.run(w.loop, w.pool)
        assert out["given_up"] == [101]
        calls = len(reader.file_calls)
        await bf.run(w.loop, w.pool)
        assert len(reader.file_calls) == calls   # given up: GitHub is not read for it again

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_full_hub_stops_the_run_and_the_next_run_tries_again(mode, monkeypatch):
    async def scenario(w):
        monkeypatch.setattr(core, "MAX_HELD_THREADS", 1)
        await send_pr(w, pr=3456)
        reader = FakeReader([pr(w.clock.now, 4046)])
        bf = bfm.PrBackfill(reader=reader, clock=w.clock)
        out = await bf.maybe_run(w.loop, w.pool)
        assert out["sent"] == [] and out["errors"] == 1 and await thread_of(w, 4046) is None

    run(mode, monkeypatch, scenario)


def test_a_slow_github_is_cut_at_the_run_budget(monkeypatch):
    class Slow(FakeReader):
        async def candidate_prs(self, client, closed_since=None):
            await asyncio.sleep(5)

    monkeypatch.setattr(bfm, "RUN_BUDGET_SEC", 0.05)
    bf = bfm.PrBackfill(reader=Slow([]))
    out = asyncio.run(bf.maybe_run(object(), object()))
    assert out["error"] == "TimeoutError"


# --- the real GitHub reader --------------------------------------------------------------------


def test_github_reader_reads_prs_files_diff_and_spec_text(monkeypatch):
    import httpx

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.url.params), request.headers.get("accept")))
        assert request.headers["authorization"] == "Bearer tok"
        path = request.url.path
        if path == "/repos/o/r/pulls" and request.url.params["state"] == "open":
            return httpx.Response(200, json=[{"number": 7, "title": "t", "html_url": "u", "state": "open",
                                              "head": {"ref": "fix/a", "sha": "abc"},
                                              "created_at": "2026-11-30T03:17:39Z", "merged_at": None}])
        if path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[{"number": 6, "state": "closed", "head": {"ref": "fix/b", "sha": "def"},
                                              "created_at": "2026-11-30T01:54:00Z", "merged_at": "2026-11-30T02:06:00Z"}])
        if path == "/repos/o/r/pulls/7/files":
            page = int(request.url.params["page"])
            n = 100 if page == 1 else 2
            return httpx.Response(200, json=[{"filename": f"f{page}-{i}.py", "additions": 1, "deletions": 0}
                                             for i in range(n)])
        if path == "/repos/o/r/pulls/7":
            return httpx.Response(200, text="diff --git a/x b/x\n")
        if path == "/repos/o/r/pulls/8":
            return httpx.Response(406, json={"message": "too large"})
        if path == f"/repos/o/r/contents/{SPEC_PATH}":
            assert request.url.params["ref"] == "abc"
            return httpx.Response(200, text=SPEC_TEXT)
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    reader = bfm.GitHubPrReader("o/r", token_provider=lambda: "tok")

    async def go():
        async with reader.client() as client:
            prs = await reader.candidate_prs(client)
            files = await reader.files(client, 7)
            return (prs, files, await reader.diff(client, 7), await reader.diff(client, 8),
                    await reader.file_text(client, SPEC_PATH, "abc"), await reader.file_text(client, "README.md", "abc"))

    prs, files, diff, too_big, spec, not_spec = asyncio.run(go())
    assert [(p["number"], p["state"], p["branch"], p["head_sha"]) for p in prs] == [(7, "open", "fix/a", "abc"),
                                                                                   (6, "closed", "fix/b", "def")]
    assert prs[1]["merged_at"] == datetime(2026, 11, 30, 2, 6, tzinfo=timezone.utc)
    assert len(files) == 102 and files[0] == {"path": "f1-0.py", "additions": 1, "deletions": 0}
    assert diff.startswith("diff --git") and too_big is None
    assert spec == SPEC_TEXT and not_spec is None   # only design specs are read from the repo
    assert ("/repos/o/r/pulls/7", {}, "application/vnd.github.diff") in seen
    assert bfm.GitHubPrReader("o/r", token_provider=lambda: "").ready() == "no_token"
    assert bfm.GitHubPrReader("../evil", token_provider=lambda: "tok").ready() == "bad_repo"
    assert reader.ready() is None


def test_closed_prs_are_paged_until_the_merged_window(monkeypatch):
    import httpx

    pages = []
    recent, old = "2026-11-30T06:00:00Z", "2026-11-20T06:00:00Z"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["state"] == "open":
            return httpx.Response(200, json=[])
        page = int(request.url.params["page"])
        pages.append(page)
        stamp = recent if page == 1 else old
        return httpx.Response(200, json=[{"number": page * 1000 + i, "state": "closed", "head": {},
                                          "created_at": stamp, "updated_at": stamp} for i in range(100)])

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    reader = bfm.GitHubPrReader("o/r", token_provider=lambda: "tok")

    async def go():
        async with reader.client() as client:
            return await reader.candidate_prs(client, closed_since=datetime(2026, 11, 28, tzinfo=timezone.utc))

    prs = asyncio.run(go())
    assert pages == [1, 2] and len(prs) == 200   # page 2 already reached past the window: no page 3


# --- the shared message ------------------------------------------------------------------------


def test_the_prompt_labels_a_backfilled_message_as_hubs():
    assert core.session_turn_label({"meta": {}}) == "session"
    assert core.session_turn_label({"meta": {"waiver": True}}) == core.WAIVER_LABEL
    assert core.session_turn_label({"meta": {"backfill": True, "backfill_reason": "missed_intake"}}) == \
        core.BACKFILL_LABELS["missed_intake"]
    assert core.session_turn_label({"meta": {"backfill": True, "backfill_reason": "other"}}) == core.BACKFILL_LABEL


def test_build_message_keeps_the_hooks_words_and_takes_a_late_opener():
    files = [{"path": "a.py", "additions": 1, "deletions": 0}]
    diff = pr_message.diff_attachment(9, "diff --git a/a.py b/a.py\n+++ b/a.py\n+x\n", files)
    hook = pr_message.build_message(number=9, url="u", title="t", branch="b", files=files, diff=diff, specs=[],
                                    session_id="s", session_name="n")
    assert hook["body"].startswith("Pull request #9 was opened with a code diff of 1 file(s). The text is attached.")
    late = pr_message.build_message(number=9, url="u", title="t", branch="b", files=files, diff=diff, specs=[],
                                    session_id="s", session_name="n", opener="Late {what}.")
    assert late["body"].startswith("Late a code diff of 1 file(s). The text is attached.")
    assert late["spec"][0]["kind"] == "diff" and "a.py (+1 -0)" in late["spec"][0]["text"]
