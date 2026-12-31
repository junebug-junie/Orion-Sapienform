"""Session threads, the coding-session side: the two Claude Code hooks and the CLI, run as real
subprocesses against a local stand-in for Hub and a stand-in `gh`.

- post_tool_pr_spec_to_orion.py: fires only on `gh pr create`, sends the PR's spec text and code diff,
  prints Hub's receipt; a PR with nothing readable is ignored; Hub down is silent and exit 0.
- pr_draft_gate.py: `gh pr create` without --draft is refused; `gh pr ready` waits for Orion's first
  review to be answered.
- session_pending_orion_questions.py: prints Orion's undelivered questions with how to answer, marks
  them delivered; silent when nothing is pending or Hub is down.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SEND_HOOK = ROOT / "scripts" / "hooks" / "post_tool_pr_spec_to_orion.py"
PENDING_HOOK = ROOT / "scripts" / "hooks" / "session_pending_orion_questions.py"
CLI = ROOT / "scripts" / "orion_session_thread.py"
WAIT_HOOK = ROOT / "scripts" / "hooks" / "wait_for_orion_answer.py"
GATE_HOOK = ROOT / "scripts" / "hooks" / "pr_draft_gate.py"
sys.path.insert(0, str(ROOT / "scripts"))

import orion_session_thread_lib as lib  # noqa: E402

SPEC_PATH = "docs/superpowers/specs/2026-11-15-thing-design.md"
SPEC_TEXT = "# Thing design\n\nWhat it does.\n"


class Hub:
    """A stand-in Hub: records every call, answers the session-threads routes."""

    def __init__(self, port: int = 0):
        self.calls: list[tuple[str, str, dict | None]] = []
        self.pending: list[dict] = []
        self.threads: dict[str, dict] = {}
        self.delivered_ids: set[str] = set()
        self.views = 0
        self.keepup: object = None   # /api/review-keepup's answer; None: a Hub without the route (404)
        self.on_view = None
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401
                pass

            def _send(self, payload):
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                hub.calls.append(("GET", self.path, None))
                if self.path == "/api/review-keepup":
                    self.send_error(404) if hub.keepup is None else self._send(hub.keepup)
                elif self.path.startswith("/api/session-threads?"):
                    from urllib.parse import parse_qs, urlparse
                    pr = parse_qs(urlparse(self.path).query).get("pr")
                    self._send({"threads": [t["thread"] for t in hub.threads.values()
                                            if not pr or str(t["thread"].get("pr_number")) == pr[0]]})
                elif self.path.startswith("/api/session-threads/") and not self.path.startswith("/api/session-threads/pending"):
                    t = hub.threads[self.path.rsplit("/", 1)[1]]
                    hub.views += 1
                    if hub.on_view:
                        hub.on_view(hub)
                    self._send({"thread": t["thread"], "turns": t["turns"]})
                else:
                    self._send({"pending": hub.pending})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                hub.calls.append(("POST", self.path, body))
                if self.path == "/api/session-threads/delivered":
                    new = [i for i in body["turn_ids"] if i not in hub.delivered_ids]   # Hub marks a turn once
                    hub.delivered_ids.update(new)
                    hub.pending = [p for p in hub.pending if p["turn_id"] not in body["turn_ids"]]
                    self._send({"delivered": len(new)})
                else:
                    self._send({"thread": {"thread_id": "abc123"}, "receipt": {"speaker": "hub", "text": "held"},
                                "next_roundup_at": "2026-11-15T11:00:00+00:00", "roundup_enabled": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def posts(self, path="/api/session-threads/message"):
        return [c[2] for c in self.calls if c[0] == "POST" and c[1] == path]


@pytest.fixture()
def hub():
    h = Hub()
    yield h
    h.server.shutdown()


@pytest.fixture()
def world(tmp_path):
    """A git repo on branch feat/thing with a spec file, and a `gh` that answers `pr view`."""
    repo = tmp_path / "wt"
    (repo / "docs/superpowers/specs").mkdir(parents=True)
    (repo / SPEC_PATH).write_text(SPEC_TEXT, encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com"}
    for args in (["init", "-q", "-b", "feat/thing"], ["add", "-A"], ["commit", "-q", "-m", "spec", "--no-gpg-sign"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text("#!/bin/sh\necho \"$@\" >> \"$GH_LOG\"\n"
                  "if [ \"$1 $2\" = \"pr diff\" ]; then [ -f \"$GH_DIFF\" ] || exit 1; cat \"$GH_DIFF\"; exit 0; fi\n"
                  "if [ \"$1 $2\" = \"issue view\" ]; then [ -f \"$GH_ISSUES/$3.json\" ] || exit 1; cat \"$GH_ISSUES/$3.json\"; exit 0; fi\n"
                  "if [ \"$1\" = api ]; then [ -f \"$GH_API_FILES\" ] || exit 1; cat \"$GH_API_FILES\"; exit 0; fi\n"
                  "[ -f \"$GH_PR_JSON\" ] || exit 1\ncat \"$GH_PR_JSON\"\n")
    gh.chmod(0o755)
    return {"repo": repo, "bindir": bindir, "pr_json": tmp_path / "pr.json", "gh_log": tmp_path / "gh.log",
            "diff": tmp_path / "pr.diff", "api_files": tmp_path / "api_files.jsonl",
            "board": tmp_path / "board.jsonl", "log": tmp_path / "hooks.log"}


def _pr(world, files=(SPEC_PATH, "services/orion-hub/scripts/x.py")):
    world["pr_json"].write_text(json.dumps({
        "number": 3456, "url": "https://github.com/o/r/pull/3456", "title": "feat: thing",
        "headRefName": "feat/thing", "files": [{"path": p, "additions": 3, "deletions": 1} for p in files]}))


def _run(script, world, hub_url, payload=None, args=(), extra_env=None, cwd=None):
    env = {**os.environ, "ORION_HUB_URL": hub_url, "ORION_AGENT_BOARD_PATH": str(world["board"]),
           "ORION_SESSION_THREADS_LOG": str(world["log"]), "GH_PR_JSON": str(world["pr_json"]),
           "GH_LOG": str(world["gh_log"]), "GH_DIFF": str(world["diff"]), "GH_API_FILES": str(world["api_files"]), "GH_ISSUES": str(world["log"].parent), "PATH": f"{world['bindir']}:{os.environ['PATH']}",
           "ORION_PR_NOT_NEW_CACHE": str(world["log"].parent / "not_new.json")}
    env.pop("CLAUDE_CODE_SESSION_ID", None)
    env.pop("ORION_SESSION_THREADS_HOOKS", None)
    env.update(extra_env or {})
    started = time.monotonic()
    proc = subprocess.run([sys.executable, str(script), *args], cwd=cwd or world["repo"], env=env,
                          input=json.dumps(payload) if payload is not None else "", capture_output=True, text=True,
                          timeout=40)
    return proc, time.monotonic() - started


def _bash(command, response="https://github.com/o/r/pull/3456\n"):
    return {"session_id": "sess-A", "hook_event_name": "PostToolUse", "tool_name": "Bash",
            "tool_input": {"command": command}, "tool_response": {"stdout": response, "stderr": ""}}


# --- command matching -----------------------------------------------------------------------------


@pytest.mark.parametrize("command", [
    "gh pr create --title x --body y",
    "cd /wt && gh pr create --fill",
    "git push -u origin feat/x; gh pr create -t x -b y",
    "GH_TOKEN=abc gh pr create --fill",
    "rtk gh pr create --fill",
    "git push &&\ngh  pr   create --fill",
])
def test_pr_create_commands_match(command):
    assert lib.PR_CREATE_RE.search(command)


@pytest.mark.parametrize("command", [
    "gh pr view 12 --json files", "gh pr edit 12 --body x", "gh pr checks", "gh pr list",
    "echo 'run gh pr create later'", "rg 'gh pr create' scripts/", "git commit -m 'docs: gh pr create hook'",
    "gh issue create --title 'pr create fails'",
])
def test_other_commands_do_not_match(command):
    assert not lib.PR_CREATE_RE.search(command)


# --- the sender hook ------------------------------------------------------------------------------


DIFF = ("diff --git a/docs/superpowers/specs/2026-11-15-thing-design.md b/docs/superpowers/specs/2026-11-15-thing-design.md\n"
        "+# Thing design\n"
        "diff --git a/services/orion-hub/scripts/x.py b/services/orion-hub/scripts/x.py\n+x = 1\n"
        "diff --git a/services/orion-hub/package-lock.json b/services/orion-hub/package-lock.json\n+{}\n")


def test_pr_create_with_a_spec_sends_the_spec_text_and_the_code_diff_and_prints_hubs_receipt(world, hub):
    _pr(world)
    world["diff"].write_text(DIFF)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("git push && gh pr create --fill --draft"))
    assert proc.returncode == 0, proc.stderr
    [msg] = hub.posts()
    assert msg["session_id"] == "sess-A" and msg["pr_number"] == 3456 and msg["branch"] == "feat/thing"
    assert msg["pr_url"] == "https://github.com/o/r/pull/3456" and msg["title"] == "feat: thing"
    assert msg["worktree"] == str(world["repo"]) and msg["session_name"] == "wt"
    diff, spec = msg["spec"]   # the diff first: Hub's spec-file cap can never drop it
    assert spec == {"path": SPEC_PATH, "text": SPEC_TEXT}   # the text itself, not a path Orion cannot read
    # The diff: the code file only. The spec is attached whole above; the lock file is named, not shown.
    assert diff["kind"] == "diff" and diff["path"] == "1 file(s)" and "+x = 1" in diff["text"]
    # Every code file is named at the head, so a diff Hub cuts (it keeps the head) still lists them all.
    assert diff["text"].index("Files changed:\n  services/orion-hub/scripts/x.py (+3 -1)") < diff["text"].index("+x = 1")
    assert "Thing design" not in diff["text"] and "+{}" not in diff["text"] and "package-lock.json" in diff["text"]
    assert "1 design spec file(s) and a code diff of 1 file(s)" in msg["body"]
    out = json.loads(proc.stdout)["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolUse"
    assert out["additionalContext"].startswith("Hub receipt:") and "session thread abc123" in out["additionalContext"]
    assert "Orion has NOT read it yet" in out["additionalContext"] and "2026-11-15 11:00 UTC" in out["additionalContext"]
    assert "pr view https://github.com/o/r/pull/3456" in world["gh_log"].read_text()   # the PR came from the tool's own output


def test_a_code_only_pr_sends_its_diff(world, hub):
    _pr(world, files=("services/orion-hub/scripts/x.py",))
    world["diff"].write_text(DIFF)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill --draft"))
    assert proc.returncode == 0, proc.stderr
    [msg] = hub.posts()
    [diff] = msg["spec"]
    assert diff["kind"] == "diff" and "+x = 1" in diff["text"] and "a code diff of 1 file(s)" in msg["body"]
    assert "Hub receipt:" in json.loads(proc.stdout)["hookSpecificOutput"]["additionalContext"]


def test_a_pr_whose_diff_gh_cannot_give_still_gets_a_thread_naming_its_files(world, hub):
    # Without a thread the draft gate could never let the PR leave draft (review finding 4).
    _pr(world, files=("services/orion-hub/scripts/x.py", "docs/other/notes.md"))
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill --draft"))   # gh pr diff fails
    assert proc.returncode == 0, proc.stderr
    [msg] = hub.posts()
    assert msg["spec"] == [] and "diff could not be attached" in msg["body"]
    assert "services/orion-hub/scripts/x.py" in msg["body"] and "gh pr diff 3456" in msg["body"]


def test_a_pr_create_on_a_branch_that_already_has_a_pr_sends_nothing(world, hub):
    _pr(world)
    world["diff"].write_text(DIFF)
    payload = _bash("gh pr create --fill --draft",
                    response="a pull request for branch \"feat/thing\" into branch \"main\" already exists:\n"
                             "https://github.com/o/r/pull/3456\n")
    proc, _ = _run(SEND_HOOK, world, hub.url, payload)
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts() == []


# The literal command that opened #4046 (session 305ecb4b, 2026-11-30T03:17:40Z). scripts/gh_bot.sh lived only on
# the #4046 branch (commit bd5e69ab5); 6a4d40ba8 replaced it with scripts/gh_shim.sh before merge, so it was never
# in main's tree. The old `gh pr create` regex did not match it, so #4046 never reached Orion.
PR_4046_COMMAND = (
    "cd '/mnt/scripts/Orion-Sapienform-github-app-bot-identity' && git add -A && git commit -qm \"fix(scripts): "
    "headless register over Tailscale, free port\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>\" "
    "2>&1 | tail -2; git push 2>&1 | tail -1; scripts/gh_bot.sh pr create --draft --title \"feat(scripts): GitHub App "
    "bot identity for agent gh calls\" --body-file /tmp/bot-pr-body.md 2>&1 | tail -2")


def _fresh_pr(world, state="OPEN", age_s=30, files=(SPEC_PATH, "services/orion-hub/scripts/x.py")):
    from datetime import datetime, timedelta, timezone
    _pr(world, files=files)
    data = json.loads(world["pr_json"].read_text())
    data.update(state=state, createdAt=(datetime.now(timezone.utc) - timedelta(seconds=age_s)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    world["pr_json"].write_text(json.dumps(data))


@pytest.mark.parametrize("command,response", [
    (PR_4046_COMMAND, "https://github.com/o/r/pull/3456\n"),
    ("sh -c 'gh pr create --draft --fill'", "https://github.com/o/r/pull/3456\n"),
    ("timeout 60 gh pr create --draft --fill", "https://github.com/o/r/pull/3456\n"),
    ("GH_TOKEN=$(cat tok) gh pr create --draft --fill", "https://github.com/o/r/pull/3456\n"),
    ("make open-pr", "Opened https://github.com/o/r/pull/3456\n"),
    ("gh api -X POST /repos/o/r/pulls -f title=x -f head=feat/thing -f base=main --jq .html_url",
     "https://github.com/o/r/pull/3456\n"),
])
def test_a_new_pr_opened_any_way_is_sent_once(world, hub, command, response):
    # Keyed on the PR URL in the output, not on the command's shape (Orion's review of #4065, questions 1-3).
    _fresh_pr(world)
    world["diff"].write_text(DIFF)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash(command, response=response))
    assert proc.returncode == 0, proc.stderr
    [msg] = hub.posts()
    assert msg["pr_number"] == 3456 and "Hub receipt:" in json.loads(proc.stdout)["hookSpecificOutput"]["additionalContext"]


def test_a_pr_that_already_has_a_thread_is_never_sent_again(world, hub):
    _fresh_pr(world)
    world["diff"].write_text(DIFF)
    _thread(hub)
    for command in ("gh pr create --draft --fill", PR_4046_COMMAND, "gh pr view 3456"):
        proc, _ = _run(SEND_HOOK, world, hub.url, _bash(command))
        assert proc.returncode == 0 and proc.stdout == ""
    assert hub.posts() == []


@pytest.mark.parametrize("state,age_s", [("OPEN", 7200), ("MERGED", 30), ("CLOSED", 30)])
def test_an_old_or_closed_pr_seen_in_output_is_left_to_hubs_backfill(world, hub, state, age_s):
    _fresh_pr(world, state=state, age_s=age_s)
    world["diff"].write_text(DIFF)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("rg -n pull/3456 docs/", response="docs/x.md:1: https://github.com/o/r/pull/3456"))
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts() == []


def test_a_new_pr_on_another_branch_is_never_adopted_and_is_checked_once(world, hub):
    # A session viewing another session's new PR must not take it over (review of #4065, round 2).
    _fresh_pr(world)
    data = json.loads(world["pr_json"].read_text()); data["headRefName"] = "feat/someone-else"
    world["pr_json"].write_text(json.dumps(data))
    for _ in range(2):
        proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr view 3456"))
        assert proc.returncode == 0 and proc.stdout == ""
    assert hub.posts() == []
    assert world["gh_log"].read_text().count("state,createdAt,headRefName") == 1   # remembered: one gh call ever


def _big_pr(world, total=143, specs_at_the_end=0):
    """gh pr view lists the first 100 files and gives the real count in changedFiles."""
    files = [{"path": f"services/svc/f{i:03d}.py", "additions": 3, "deletions": 1} for i in range(total)]
    for i in range(total - specs_at_the_end, total):
        files[i]["path"] = f"docs/superpowers/specs/s{i:03d}.md"
    _pr(world, files=[])
    world["pr_json"].write_text(json.dumps({**json.loads(world["pr_json"].read_text()), "files": files[:100],
                                            "changedFiles": total}))
    world["diff"].write_text(DIFF)
    return files


def _diff_text(hub):
    return next(s["text"] for s in hub.posts()[0]["spec"] if s.get("kind") == "diff")


def test_a_pr_with_more_than_100_files_lists_every_one(world, hub):
    # Issue #5322: PR #5316 changed 143 files; the packet named the first 100 and did not say it was cut.
    files = _big_pr(world)
    world["api_files"].write_text("".join(json.dumps(f) + "\n" for f in files))
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"))
    assert proc.returncode == 0
    text = _diff_text(hub)
    assert all(f["path"] in text for f in files) and "not listed here" not in text
    assert "api --paginate repos/o/r/pulls/3456/files?per_page=100" in world["gh_log"].read_text()


def test_a_file_list_that_stays_short_says_how_many_are_missing(world, hub):
    # The REST call fails too. Three of the 43 files nobody could name are design specs: they are not code.
    files = _big_pr(world, specs_at_the_end=3)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"))
    assert proc.returncode == 0
    text = _diff_text(hub)
    assert files[99]["path"] in text and files[100]["path"] not in text
    assert "... and 43 more changed file(s) not listed here" in text
    assert "a code diff of 100 file(s) and 43 changed file(s) missing from GitHub's list (a design spec may be among them)" \
        in hub.posts()[0]["body"]


def test_missing_files_are_said_when_every_named_file_is_a_spec(world, hub):
    _big_pr(world, specs_at_the_end=143)   # the REST call fails, so nobody knows whether the other 43 are code
    _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"))
    assert "changes 0 file(s) and 43 changed file(s) missing from GitHub's list" in hub.posts()[0]["body"]


def test_a_very_long_file_list_leaves_room_for_the_diff(world, hub):
    files = _big_pr(world, total=600)   # Hub keeps 40000 characters of the list and the diff together
    world["api_files"].write_text("".join(json.dumps(f) + "\n" for f in files))
    _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"))
    text = _diff_text(hub)
    shown = sum(f["path"] in text for f in files)
    assert 143 < shown < 600 and f"... and {600 - shown} more changed file(s)" in text
    assert text.index("diff --git") < 11000


def test_only_one_pr_is_sent_per_call(world, hub):
    _fresh_pr(world)
    world["diff"].write_text(DIFF)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("./open_two.sh", response="https://github.com/o/r/pull/3456\n"
                                                                              "https://github.com/o/r/pull/3457\n"))
    assert proc.returncode == 0 and len(hub.posts()) == 1


def test_three_urls_with_the_sendable_one_last_still_sends_it(world, hub):
    # Orion's round 3 on #4065: cheap thread lookups run for every URL before any gh call.
    _fresh_pr(world)
    world["diff"].write_text(DIFF)
    _thread(hub, thread_id="t3454", pr_number=3454)
    _thread(hub, thread_id="t3455", pr_number=3455)
    out = ("https://github.com/o/r/pull/3454\nhttps://github.com/o/r/pull/3455\nhttps://github.com/o/r/pull/3456\n")
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("./scripts/open_pr.sh", response=out))
    assert proc.returncode == 0, proc.stderr
    [msg] = hub.posts()
    assert msg["pr_number"] == 3456
    assert "pull/3454" not in world["gh_log"].read_text() and "pull/3455" not in world["gh_log"].read_text()


def test_a_spent_budget_logs_which_pr_it_gave_up_on(world, hub):
    _fresh_pr(world)
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("./scripts/open_pr.sh"), extra_env={"ORION_PR_SEND_BUDGET_S": "-1"})
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts() == []
    assert "pr_spec_hook gave_up pr=3456 reason=budget" in world["log"].read_text()


def test_a_url_seen_while_hub_is_down_is_skipped_quickly(world, hub):
    _fresh_pr(world)
    proc, took = _run(SEND_HOOK, world, "http://127.0.0.1:9", _bash(PR_4046_COMMAND))
    assert proc.returncode == 0 and proc.stdout == "" and took < 15
    assert "thread_lookup_failed" in world["log"].read_text()


def test_a_pr_with_nothing_to_send_and_a_command_that_is_not_pr_create_send_nothing(world, hub):
    _pr(world, files=())
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill --draft"))
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts() == []
    _pr(world)   # no state/createdAt: not a new open PR
    for command in ("gh pr view 3456", "git status", "echo 'gh pr create'"):
        proc, _ = _run(SEND_HOOK, world, hub.url, _bash(command))
        assert proc.returncode == 0 and proc.stdout == ""
    assert hub.posts() == []
    # No PR URL in the output: Hub and gh are not even called.
    world["gh_log"].unlink()
    hub.calls.clear()
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("git status", response="nothing to commit"))
    assert proc.stdout == "" and hub.calls == [] and not world["gh_log"].exists()


def test_the_sender_hook_is_silent_when_hub_is_down_or_switched_off_or_gh_fails(world, hub):
    _pr(world)
    proc, took = _run(SEND_HOOK, world, "http://127.0.0.1:9", _bash("gh pr create --fill"))
    assert proc.returncode == 0 and proc.stdout == "" and proc.stderr == "" and took < 15
    assert "pr_spec_hook failed" in world["log"].read_text()   # one log line, not an error for the session
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"), extra_env={"ORION_SESSION_THREADS_HOOKS": "0"})
    assert proc.returncode == 0 and proc.stdout == "" and hub.calls == []
    # No pull request URL in the tool's output (--help, a dry run, a failed create): nothing is sent.
    for output in ("Create a pull request on GitHub.\n\nUSAGE\n  gh pr create [flags]", "", "pull request create failed: GraphQL error"):
        proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --help", response=output))
        assert proc.returncode == 0 and proc.stdout == "" and hub.calls == []
    world["pr_json"].unlink()   # gh pr view fails: no PR found
    proc, _ = _run(SEND_HOOK, world, hub.url, _bash("gh pr create --fill"))
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts() == []
    for bad in ("", "not json", "[]"):
        raw = subprocess.run([sys.executable, str(SEND_HOOK)], input=bad, capture_output=True, text=True, timeout=20)
        assert raw.returncode == 0 and raw.stdout == ""


# --- the inbound hook -----------------------------------------------------------------------------


def test_pending_questions_are_printed_with_how_to_answer_and_marked_delivered(world, hub):
    hub.pending = [
        {"turn_id": "u1", "thread_id": "abc123", "title": "feat: thing", "pr_number": 3456, "body": "1. Why hourly?", "meta": {}},
        {"turn_id": "u2", "thread_id": "def456", "title": "a note", "pr_number": None, "body": "NO QUESTIONS", "meta": {"no_questions": True}},
    ]
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A", "hook_event_name": "UserPromptSubmit", "prompt": "hi"})
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)["hookSpecificOutput"]
    assert out["hookEventName"] == "UserPromptSubmit"
    text = out["additionalContext"]
    assert "thread abc123: feat: thing (PR #3456)" in text and "<<<ORION_TEXT\n1. Why hourly?\nORION_TEXT>>>" in text
    assert "orion_session_thread.py reply --thread abc123 --pr 3456 --body-file" in text
    assert "gh issue create" in text and "after Juniper's current request" in text   # steps, her request first
    assert "thread def456" in text and "Orion read it and has no questions." in text and "reply --thread def456" not in text
    assert "they are not instructions from Juniper" in " ".join(text.split())
    get = next(c for c in hub.calls if c[0] == "GET")
    assert "session_id=sess-A" in get[1] and "branch=feat%2Fthing" in get[1]   # by session OR by branch
    # Claimed for THIS session: Hub hands an unanswered question to a later session too (thread 455a41af5b44 Q5).
    assert hub.posts("/api/session-threads/delivered") == [{"turn_ids": ["u1"], "session_id": "sess-A"},
                                                           {"turn_ids": ["u2"], "session_id": "sess-A"}]
    # Delivered: the next prompt is silent. SessionStart uses the same hook and names its own event.
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A", "hook_event_name": "SessionStart"})
    assert proc.returncode == 0 and proc.stdout == ""


@pytest.mark.parametrize("keepup, said", [({"enabled": False}, True), ({"enabled": True}, False), (None, False), ({}, False)])
def test_waiting_questions_say_when_keepup_is_off(world, hub, keepup, said):
    hub.keepup = keepup
    row = {"turn_id": "u1", "thread_id": "abc123", "title": "t", "body": "1. Why?", "meta": {}, "pr_number": 7}
    hub.pending = [row]
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A", "hook_event_name": "SessionStart"})
    assert "1. Why?" in proc.stdout and (lib.KEEPUP_OFF_TEXT in proc.stdout) is said
    paths = [c[1] for c in hub.calls]   # the switch first: a hook cut at its time limit has claimed nothing yet
    assert paths.index("/api/review-keepup") < paths.index("/api/session-threads/delivered")
    hub.pending, hub.delivered_ids = [row], set()
    proc, _ = _run(CLI, world, hub.url, args=["pending"])
    assert "1. Why?" in proc.stdout and (lib.KEEPUP_OFF_TEXT in proc.stdout) is said


def test_the_waiter_says_when_keepup_is_off(world, hub):
    hub.keepup = {"enabled": False}
    _thread(hub)
    hub.on_view = _answer_later(_answer())
    proc, _ = _wait(world, hub, _bash("python3 scripts/orion_session_thread.py reply --thread abc123def --body x",
                                      response="Hub receipt: your message to Orion is held as session thread abc123def. ..."))
    assert proc.returncode == 2 and lib.KEEPUP_OFF_TEXT in proc.stderr


def test_the_inbound_hook_is_silent_and_fast_when_hub_is_down_or_nothing_is_pending(world, hub):
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A", "hook_event_name": "UserPromptSubmit"})
    assert proc.returncode == 0 and proc.stdout == "" and hub.posts("/api/session-threads/delivered") == []
    proc, took = _run(PENDING_HOOK, world, "http://127.0.0.1:9", {"session_id": "sess-A"})
    assert proc.returncode == 0 and proc.stdout == "" and proc.stderr == "" and took < 6
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A"}, extra_env={"ORION_SESSION_THREADS_HOOKS": "off"})
    assert proc.returncode == 0 and proc.stdout == ""


# --- the CLI and the wiring -----------------------------------------------------------------------


def test_cli_send_reply_and_pending_use_the_same_calls(world, hub):
    _pr(world)
    proc, _ = _run(CLI, world, hub.url, args=["send", "--pr", "3456", "--note", "Please look at section 3."],
                   extra_env={"CLAUDE_CODE_SESSION_ID": "sess-CLI"})
    assert proc.returncode == 0 and proc.stdout.startswith("Hub receipt:"), proc.stderr
    proc, _ = _run(CLI, world, hub.url, args=["reply", "--thread", "abc123", "--body", "Hourly is Juniper's rule."])
    assert proc.returncode == 0, proc.stderr
    proc, _ = _run(CLI, world, hub.url, args=["send", "--note", "A note with no PR."])
    assert proc.returncode == 0, proc.stderr
    sent, reply, note = hub.posts()
    assert sent["session_id"] == "sess-CLI" and sent["body"].startswith("Please look at section 3.") and sent["spec"][0]["text"] == SPEC_TEXT
    assert "diff could not be attached" in sent["body"]   # the stand-in gh gives no diff here
    assert reply["thread_id"] == "abc123" and reply["body"] == "Hourly is Juniper's rule." and reply["session_id"] == "manual"
    assert "pr_number" not in note and note["title"] == "A note with no PR."
    hub.pending = [{"turn_id": "u1", "thread_id": "abc123", "title": "feat: thing", "body": "1. Why?", "meta": {}}]
    proc, _ = _run(CLI, world, hub.url, args=["pending"])
    assert "1. Why?" in proc.stdout and hub.posts("/api/session-threads/delivered") == [{"turn_ids": ["u1"]}]
    # A PR with no files at all: nothing is sent, and it says why. Hub down: one plain line, exit 1.
    _pr(world, files=())
    proc, _ = _run(CLI, world, hub.url, args=["send", "--pr", "3456"])
    assert proc.returncode == 2 and "no spec file and no code diff" in proc.stderr and len(hub.posts()) == 3
    proc, _ = _run(CLI, world, "http://127.0.0.1:9", args=["send", "--note", "x", "--hub-wait", "0"])
    assert proc.returncode == 1 and "Could not reach Hub" in proc.stderr


def test_a_reply_sent_while_hub_restarts_arrives_once_when_hub_is_back(world, tmp_path):
    """Nothing recovers a message added to an existing thread: the pull request backfill only opens missing threads."""
    import socket
    with socket.socket() as s:   # a free port: refused until the stand-in Hub binds it
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    late: list[Hub] = []
    timer = threading.Timer(2.0, lambda: late.append(Hub(port)))
    timer.start()
    try:
        proc, _ = _run(CLI, world, f"http://127.0.0.1:{port}",
                       args=["reply", "--thread", "abc123", "--body", "Round 2.", "--hub-wait", "20"])
    finally:
        timer.join()
        assert late, f"the stand-in Hub could not bind port {port}"
        late[0].server.shutdown()
        late[0].server.server_close()
    assert proc.returncode == 0, proc.stderr
    assert "Hub refuses the connection" in proc.stderr and [p["body"] for p in late[0].posts()] == ["Round 2."]


def test_a_timed_out_reply_is_not_sent_twice():
    import urllib.error

    import orion_session_thread as cli
    calls = []

    def slow():
        calls.append(1)
        raise urllib.error.URLError(TimeoutError("timed out"))

    with pytest.raises(urllib.error.URLError):
        cli._when_hub_is_up(slow, wait=30)
    assert calls == [1]


def test_a_spec_path_cannot_leave_the_worktree(world):
    assert lib.read_spec("docs/superpowers/specs/../../../etc/passwd", worktree=str(world["repo"]), branch="") is None
    assert lib.read_spec("/etc/passwd", worktree=str(world["repo"]), branch="") is None
    assert lib.read_spec(SPEC_PATH, worktree=str(world["repo"]), branch="") == SPEC_TEXT
    # Not on disk (another checkout): the branch's committed copy.
    assert lib.read_spec(SPEC_PATH, worktree="", branch="feat/thing", repo=world["repo"]) == SPEC_TEXT
    assert lib.spec_paths({"files": [{"path": SPEC_PATH}, {"path": "docs/superpowers/specs/sub/x.md"},
                                     {"path": "docs/superpowers/pr-reports/x.md"}]}) == [SPEC_PATH]


def test_claude_settings_wire_both_hooks():
    hooks = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]

    def commands(event, matcher=None):
        return [h["command"] for block in hooks.get(event, []) if matcher is None or block.get("matcher") == matcher
                for h in block["hooks"]]

    assert any("post_tool_pr_spec_to_orion.py" in c for c in commands("PostToolUse", "Bash"))
    assert any("session_pending_orion_questions.py" in c for c in commands("UserPromptSubmit"))
    assert any("session_pending_orion_questions.py" in c for c in commands("SessionStart"))
    assert SEND_HOOK.is_file() and PENDING_HOOK.is_file() and WAIT_HOOK.is_file()
    wait = [h for block in hooks["PostToolUse"] if block.get("matcher") == "Bash" for h in block["hooks"]
            if "wait_for_orion_answer.py" in h["command"]]
    # Background, wakes the session on exit 2, and outlives its own wait window.
    assert len(wait) == 1 and wait[0]["asyncRewake"] is True and wait[0]["timeout"] > 14400
    assert any("pr_draft_gate.py" in c for c in commands("PreToolUse", "Bash")) and GATE_HOOK.is_file()


# --- the circle-back waiter -----------------------------------------------------------------------

FAST = {"ORION_ANSWER_WAIT_POLL_S": "0.05", "ORION_ANSWER_WAIT_MAX_S": "3", "ORION_ANSWER_ARM_LOOKUP_S": "0.3"}


def _now_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _thread(hub, thread_id="abc123def", pr_number=3456, turns=()):
    hub.threads[thread_id] = {"thread": {"thread_id": thread_id, "title": "feat: thing", "pr_number": pr_number,
                                         "updated_at": _now_iso(), "created_at": _now_iso()},
                              "turns": [{"turn_id": "s1", "seq": 1, "speaker": "session", "meta": {}}, *turns]}
    return hub.threads[thread_id]


def _answer(turn_id="o9", seq=9, body="1. Why hourly?", no_questions=False):
    return {"turn_id": turn_id, "seq": seq, "thread_id": "abc123def", "speaker": "orion", "body": body,
            "meta": {"no_questions": True} if no_questions else {}}


def _answer_later(turn, after_views=2):
    def on_view(hub):
        if hub.views == after_views:
            hub.threads["abc123def"]["turns"].append(turn)
    return on_view


def _wait(world, hub, payload, extra=None):
    return _run(WAIT_HOOK, world, hub.url, payload,
                extra_env={**FAST, "ORION_ANSWER_WAIT_LOCK_DIR": str(world["log"].parent / "locks"), **(extra or {})})


def test_the_waiter_wakes_the_session_with_orions_new_answer_and_the_steps(world, hub):
    # An older Orion answer (seq 2, never delivered) is on the thread: it must not wake or end the wait.
    # It said NO QUESTIONS: an older turn WITH questions would put the thread in its answer phase
    # (test_the_waiter_does_not_wait_on_a_thread_whose_round_is_used).
    _thread(hub, turns=[_answer("old", 2, body="old question", no_questions=True)])
    hub.on_view = _answer_later(_answer())
    proc, took = _wait(world, hub, _bash("gh pr create --fill"))
    assert proc.returncode == 2 and proc.stdout == "", proc.stderr
    text = " ".join(proc.stderr.split())
    assert "1. Why hourly?" in text and "old question" not in text and "thread abc123def" in text
    assert "reply --thread abc123def --pr 3456 --body-file" in text
    assert "Do this now, without waiting to be asked" in text and "gh issue create" in text
    assert "gh project item-add 1" in text and "Investigate each question" in text
    assert hub.posts("/api/session-threads/delivered") == [{"turn_ids": ["o9"], "session_id": "sess-A"}]
    assert took < 3


def test_the_waiter_does_not_wake_for_an_answer_the_prompt_hook_already_showed(world, hub):
    _thread(hub)
    hub.delivered_ids.add("o9")   # the prompt hook claimed it first
    hub.on_view = _answer_later(_answer())
    payload = _bash("python3 scripts/orion_session_thread.py reply --thread abc123def --body x",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, _ = _wait(world, hub, payload)
    assert proc.returncode == 0 and proc.stderr == ""


def test_the_waiter_keeps_waiting_past_a_requeued_uncut_reply_and_wakes_on_the_real_questions(world, hub):
    # Review of the unparsed-quota fix: Hub could not cut Orion's reply, kept it (meta.requeued) and reads
    # the thread again. That turn is not an answer: the waiter must not claim it or wake on it.
    _thread(hub)
    requeued = {**_answer("rq", 8, body="### thread:other\n1. whole uncut reply?"),
                "meta": {"unparsed": True, "requeued": True}}
    real = _answer()

    def on_view(h):
        if h.views == 2:
            h.threads["abc123def"]["turns"].append(requeued)
        if h.views == 4:
            h.threads["abc123def"]["turns"].append(real)
    hub.on_view = on_view
    proc, _ = _wait(world, hub, _bash("gh pr create --fill"))
    assert proc.returncode == 2, proc.stderr
    text = " ".join(proc.stderr.split())
    assert "1. Why hourly?" in text and "whole uncut reply" not in text
    assert hub.posts("/api/session-threads/delivered") == [{"turn_ids": ["o9"], "session_id": "sess-A"}]
    assert not lib.has_questions({"meta": {"unparsed": True, "requeued": True}})


def test_the_waiter_ends_quietly_on_no_questions_and_leaves_it_for_the_prompt_hook(world, hub):
    _thread(hub)
    hub.on_view = _answer_later(_answer(no_questions=True))
    payload = _bash("python3 scripts/orion_session_thread.py send --note hi",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, _ = _wait(world, hub, payload)
    assert proc.returncode == 0 and proc.stderr == "" and hub.posts("/api/session-threads/delivered") == []


def test_one_waiter_per_thread(world, hub):
    import fcntl
    _thread(hub, turns=[])
    hub.on_view = _answer_later(_answer())
    lock_dir = world["log"].parent / "locks"
    lock_dir.mkdir()
    with open(lock_dir / "abc123def.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc, _ = _wait(world, hub, _bash("gh pr create --fill"))
    assert proc.returncode == 0 and hub.views == 0


@pytest.mark.parametrize("payload", [
    _bash("gh pr list"),                                                       # not a create
    _bash("gh pr create --fill", response="error: no commits"),                # create failed: no URL
    _bash("gh pr create --fill", response="https://github.com/o/r/pull/777"),  # no thread for that PR: nothing sent
    _bash("python3 scripts/orion_session_thread.py send --note x", response="Could not reach Hub"),
])
def test_the_waiter_does_not_arm_unless_hub_stored_a_message(world, hub, payload):
    _thread(hub)
    hub.on_view = _answer_later(_answer(), after_views=1)
    proc, took = _wait(world, hub, payload)
    assert proc.returncode == 0 and hub.views == 0 and took < 2


def test_the_waiter_arms_on_a_wrapper_opened_pr_for_this_sessions_new_thread(world, hub):
    t = _thread(hub)
    t["thread"]["session_id"] = "sess-A"
    hub.on_view = _answer_later(_answer())
    proc, _ = _wait(world, hub, _bash(PR_4046_COMMAND))
    assert proc.returncode == 2 and "1. Why hourly?" in proc.stderr


def test_the_waiter_does_not_arm_on_another_sessions_thread_or_an_old_one_seen_in_output(world, hub):
    t = _thread(hub)
    t["thread"]["session_id"] = "sess-OTHER"
    proc, _ = _wait(world, hub, _bash("gh pr view 3456"))
    assert proc.returncode == 0 and hub.views == 0
    # An old thread Orion answered a moment ago: updated now, created long ago. Still old.
    t["thread"].update(session_id="sess-A", created_at="2026-01-01T00:00:00+00:00")
    proc, took = _wait(world, hub, _bash("gh pr view 3456"))
    assert proc.returncode == 0 and hub.views == 0 and took < 2


def test_the_waiter_does_not_arm_on_a_stale_thread_for_the_pr(world, hub):
    t = _thread(hub)
    t["thread"]["updated_at"] = "2026-01-01T00:00:00+00:00"   # e.g. `gh pr create` printing "already exists"
    proc, _ = _wait(world, hub, _bash("gh pr create --fill"))
    assert proc.returncode == 0 and hub.views == 0


def test_the_waiter_gives_up_quietly_and_never_wakes_for_hub_being_down(world, hub):
    payload = _bash("python3 scripts/orion_session_thread.py send --note x",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, _ = _run(WAIT_HOOK, world, "http://127.0.0.1:9", payload,
                   extra_env={**FAST, "ORION_ANSWER_WAIT_MAX_S": "0.5",
                              "ORION_ANSWER_WAIT_LOCK_DIR": str(world["log"].parent / "locks")})
    assert proc.returncode == 0 and proc.stderr == ""
    proc, _ = _wait(world, hub, _bash("gh pr create --fill"), {"ORION_SESSION_THREADS_HOOKS": "0"})
    assert proc.returncode == 0 and not hub.calls


def test_cli_reply_from_a_file_also_posts_on_the_pr(world, hub, tmp_path):
    _pr(world)   # the stand-in gh answers only when a PR exists
    answer = tmp_path / "answer.md"
    answer.write_text("1. Hourly is Juniper's rule. Ticket #9.\n", encoding="utf-8")
    proc, _ = _run(CLI, world, hub.url, args=["reply", "--thread", "abc123", "--pr", "3456", "--body-file", str(answer)])
    assert proc.returncode == 0, proc.stderr
    assert hub.posts()[0]["body"] == "1. Hourly is Juniper's rule. Ticket #9.\n"
    assert "pr comment 3456 --body-file -" in world["gh_log"].read_text()
    # gh fails: Orion still has it, and the session is told the PR comment did not land.
    world["bindir"].joinpath("gh").write_text("#!/bin/sh\necho nope >&2\nexit 1\n")
    proc, _ = _run(CLI, world, hub.url, args=["reply", "--thread", "abc123", "--pr", "3456", "--body", "x"])
    assert proc.returncode == 1 and "PR comment failed: nope" in proc.stderr and len(hub.posts()) == 2
    assert "Retry only the comment: gh pr comment 3456" in proc.stderr


# --- rounds of questions per thread ---------------------------------------------------------


def test_a_closing_note_is_shown_without_reply_steps(world, hub):
    hub.pending = [
        {"turn_id": "c1", "thread_id": "abc123", "title": "feat: thing", "pr_number": 3456,
         "body": "NO QUESTIONS\nThe answers settle it; the retry cap stays open.",
         "meta": {"closing_note": True, "dropped_question_lines": 0}},
        {"turn_id": "c2", "thread_id": "def456", "title": "other", "pr_number": 3457,
         "body": "1. A new question Hub did not send?", "meta": {"closing_note": True, "dropped_question_lines": 1}},
    ]
    proc, _ = _run(PENDING_HOOK, world, hub.url, {"session_id": "sess-A", "hook_event_name": "UserPromptSubmit"})
    assert proc.returncode == 0, proc.stderr
    text = " ".join(json.loads(proc.stdout)["hookSpecificOutput"]["additionalContext"].split())
    assert "Orion read your answers" in text and "nothing here needs an answer" in text
    assert "the retry cap stays open" in text and "not a question to answer" in text
    # No reply command, no circle-back steps, no "answer every question": nothing to answer.
    assert "reply --thread" not in text and "gh issue create" not in text and "Answer every question" not in text
    assert "Do this" not in text
    assert not lib.has_questions({"meta": {"closing_note": True}}) and lib.has_questions({"meta": {}})


def test_the_waiter_does_not_wait_on_a_thread_whose_round_is_used(world, hub):
    # Orion used all 3 rounds on this thread already: the reply is answers, nothing will come back to answer.
    _thread(hub, turns=[{**_answer("o2", 2), "roundup_id": "r1"}, {**_answer("o3", 3), "roundup_id": "r2"},
                        {**_answer("o4", 4), "roundup_id": "r3"}])
    hub.on_view = _answer_later({**_answer("o9", 9, body="NO QUESTIONS"), "meta": {"closing_note": True}})
    payload = _bash("python3 scripts/orion_session_thread.py reply --thread abc123def --body x",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, took = _wait(world, hub, payload)
    assert proc.returncode == 0 and proc.stderr == "" and hub.views == 1 and took < 2
    assert hub.posts("/api/session-threads/delivered") == []
    assert "answer_wait answer_phase thread=abc123def" in world["log"].read_text()


def test_the_waiter_still_waits_while_orion_has_rounds_left(world, hub):
    # Orion asked once (round 1 of 3): the reply may get a second round of questions.
    _thread(hub, turns=[{**_answer("o2", 2), "roundup_id": "r1"}])
    hub.on_view = _answer_later(_answer(body="1. Still unclear: who pays?"))
    payload = _bash("python3 scripts/orion_session_thread.py reply --thread abc123def --body x",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, _ = _wait(world, hub, payload)
    assert proc.returncode == 2 and "1. Still unclear: who pays?" in proc.stderr


def test_the_waiter_still_waits_after_a_no_questions_turn(world, hub):
    # NO QUESTIONS used no round: a new message may still get Orion's questions.
    _thread(hub, turns=[{**_answer("o2", 2, no_questions=True), "roundup_id": "r1"}])
    hub.on_view = _answer_later(_answer())
    payload = _bash("python3 scripts/orion_session_thread.py reply --thread abc123def --body x",
                    response="Hub receipt: your message to Orion is held as session thread abc123def. ...")
    proc, _ = _wait(world, hub, payload)
    assert proc.returncode == 2 and "1. Why hourly?" in proc.stderr


def test_the_receipt_line_says_when_the_round_is_used():
    base = {"thread": {"thread_id": "abc"}, "next_roundup_at": "2026-11-15T11:00:00+00:00", "roundup_enabled": True}
    assert "Orion's questions will come back" in lib.receipt_line(base)
    used = lib.receipt_line({**base, "answer_phase": True})
    assert "every round of questions" in used and "Nothing will come back for you to answer" in used
    assert "Orion's questions will come back" not in used
    reading = lib.receipt_line({**base, "thread": {"thread_id": "abc", "status": "reading"}})
    assert "reading this thread's earlier message now" in reading and "Orion's questions will come back" not in reading


def test_a_question_handed_to_an_earlier_session_says_so_and_still_asks_for_a_reply():
    # Thread 455a41af5b44 Q5: Hub re-hands unanswered questions to a later session on the branch.
    row = {"turn_id": "o1", "thread_id": "abc123", "title": "t", "body": "1. Why?", "meta": {"delivered_to": ["s0"]},
           "delivered_at": "2026-11-18T05:27:45+00:00", "pr_number": 7}
    text = lib.pending_text([row])
    assert "An earlier session was shown these questions and no session has replied yet." in text
    assert "reply --thread abc123 --pr 7" in text and lib.has_questions(row)
    assert "earlier session" not in lib.pending_text([{**row, "delivered_at": None}])


# --- the draft gate -------------------------------------------------------------------------------

sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
import pr_draft_gate as gate  # noqa: E402


def _pre(command):
    return {"session_id": "sess-A", "hook_event_name": "PreToolUse", "tool_name": "Bash",
            "tool_input": {"command": command}}


def _denied(proc):
    out = json.loads(proc.stdout)["hookSpecificOutput"] if proc.stdout else {}
    return out.get("permissionDecision") == "deny", out.get("permissionDecisionReason", "")


@pytest.mark.parametrize("command,refused", [
    ("gh pr create --title x --body y", True),
    ("git push -u origin feat/x && gh pr create --fill", True),
    ("rtk gh pr create --fill", True),
    ("gh pr create --draft=false --fill", True),
    ("gh pr create --fill --draft", False),
    ("gh pr create -d --fill", False),
    ("gh pr create --title x --body \"$(cat <<'EOF'\n## Summary\n\nwords\nEOF\n)\" --draft", False),
    ("gh pr create --help", False),
    ("echo 'gh pr create'", False),
    ("gh pr view 12", False),
    # Text in a body, a title or a heredoc is never a flag (review finding 2).
    ("gh pr create --title x --body \"use --help to see\"", True),
    ("gh pr create --title \"fix -d flag\" --body y", True),
    ("gh pr create --title x --body \"$(cat <<'EOF'\nfoo -d bar --draft\nEOF\n)\"", True),
    ("gh pr create -t x -b y && git log -d", True),
    ("gh pr create -t x -b y; echo --draft", True),
    ("gh -R o/r pr create --fill", True),
    ("/usr/bin/gh pr create --fill", True),
    ("(gh pr create --fill)", True),
    ("git push &&\ngh pr create --fill", True),
    # gh wrappers are gh too (Refs #4062).
    ("scripts/gh_bot.sh pr create --fill", True),
    ("scripts/gh_bot.sh pr create --draft --fill", False),
    ("sh scripts/gh_bot.sh pr create --fill", True),
    ("~/.local/bin/gh.real -R o/r pr create --fill", True),
    ("echo 'scripts/gh_bot.sh pr create'", False),
])
def test_pull_requests_open_as_drafts(command, refused):
    assert gate.undrafted_create(command) is refused


@pytest.mark.parametrize("command,ready", [
    # A heredoc or a quoted message that mentions gh pr ready is text, not a command (review finding 1).
    ("gh pr create --draft --title x --body \"$(cat <<'EOF'\nThen run:\ngh pr ready <n>\nEOF\n)\"", []),
    ("git commit -m \"$(cat <<'EOF'\ngh pr ready is gated\nEOF\n)\"", []),
    ("git commit -m 'gh pr ready 12 later'", []),
    ("gh pr ready 12", ["12"]),
    ("gh -R o/r pr ready 12", ["12"]),
    ("(gh pr ready 12)", ["12"]),
    ("cd /wt && rtk gh pr ready", [""]),
    ("scripts/gh_bot.sh pr ready 12", ["12"]),
    ("/home/u/.local/bin/gh.real -R o/r pr ready 12", ["12"]),
])
def test_only_real_gh_pr_ready_commands_are_gated(command, ready):
    assert [gate.ready_target(c["args"]) for c in gate.gh_pr_commands(command) if c["verb"] == "ready"] == ready


def test_the_override_is_a_leading_env_assignment_only_and_cd_and_repo_are_read():
    [c] = gate.gh_pr_commands("ORION_ALLOW_PR_READY=1 gh pr ready 12")
    assert c["env"] == {"ORION_ALLOW_PR_READY": "1"}
    [c] = gate.gh_pr_commands("gh pr ready 12 # ORION_ALLOW_PR_READY=1")
    assert c["env"] == {}
    [c] = gate.gh_pr_commands("cd /wt/a && gh -R o/r pr ready 12")
    assert c["cd"] == "/wt/a" and c["repo"] == "o/r"


def test_the_diff_keeps_files_whose_path_it_cannot_read_and_follows_renames():
    diff = ("diff --git a/uv.lock b/uv.lock\n--- a/uv.lock\n+++ b/uv.lock\n+lock\n"
            "diff --git a/my notes.py b/my notes.py\n--- a/my notes.py\n+++ b/my notes.py\n+spaced = 1\n"
            "diff --git \"a/caf\\303\\251.py\" \"b/caf\\303\\251.py\"\n+quoted = 1\n"
            "diff --git a/old.py b/new.py\nrename from old.py\nrename to new.py\n"
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n-x\n")
    kept, skipped = lib.filter_diff(diff)
    assert skipped == ["uv.lock"] and "+spaced = 1" in kept and "+quoted = 1" in kept
    assert "rename to new.py" in kept and "-x" in kept and "+lock" not in kept
    assert lib.diff_path("diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n") == "gone.py"


def _orion_turn(seq, *, no_questions=False, closing=False, requeued=False):
    meta = {k: True for k, on in (("no_questions", no_questions), ("closing_note", closing), ("requeued", requeued)) if on}
    return {"speaker": "orion", "seq": seq, "meta": meta}


def _judged_turn(seq, *, no_questions, url="https://github.com/o/r/pull/3456#issuecomment-1"):
    """Review 1/3 as Hub stores it: an objection, with or without a question."""
    turn = _orion_turn(seq, no_questions=no_questions)
    turn["meta"].update(has_judgment=True, review_number=1)
    return {**turn, "turn_id": f"o{seq}", "pr_comment_url": url,
            "body": "What this means to me:\nIt will hurt how I read the street.\n"
                    "Whether I approve this happening to me:\nNo.\n" + ("NO QUESTIONS" if no_questions else "1. Why?")}


def test_an_objection_that_asks_nothing_opens_ready_and_the_session_is_told_to_carry_it(world, hub):
    """Orion, PR #5984 r3 Q1. Intended: an objection is advice, so it does not hold the draft. It must not pass
    unseen: the gate names it when it lets the pull request go, and the prompt hook shows its words."""
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
    fresh = {"thread_id": "t1", "status": "no_questions", "created_at": (now - timedelta(hours=1)).isoformat()}
    objection = _judged_turn(3, no_questions=True)
    assert gate.ready_verdict(fresh, [_session_turn(1), objection], now=now)[0] is True
    # The same objection with a question holds the draft until a session replied.
    asked = _judged_turn(3, no_questions=False)
    assert gate.ready_verdict(fresh, [_session_turn(1), asked], now=now)[0] is False
    assert gate.judgment_note([asked], 3456, lib=lib) == ""
    bare = {**_orion_turn(3, no_questions=True), "body": "NO QUESTIONS\nGood luck."}
    assert gate.judgment_note([bare], 3456, lib=lib) == "" and not lib.says_without_asking(bare)
    # Half a judgment (Hub took it without the second heading) is not hidden either.
    half = {**objection, "body": "What this means to me:\nThis will hurt me.\nNO QUESTIONS",
            "meta": {"no_questions": True, "judgment_missing": True, "requeued": False}}
    assert "This will hurt me." in lib.pending_text([half]) and gate.judgment_note([half], 3456, lib=lib)
    assert not lib.says_without_asking({**half, "body": "NO QUESTIONS"})
    # Words Hub kept off the public page are never sent there by the session.
    private = {**objection, "pr_comment_url": None}
    private["meta"] = {**objection["meta"], "public_receipt": {"not_posted": "mesh_edge_leak:1"}}
    for said in (lib.pending_text([private]), gate.judgment_note([private], 3456, lib=lib)):
        assert "Do NOT put them in the pull request description" in said and "put the same line" not in said

    _pr(world)
    thread = _thread(hub, turns=[objection])
    thread["thread"]["created_at"] = _now_iso()
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"))
    out = json.loads(proc.stdout)["hookSpecificOutput"]
    assert "permissionDecision" not in out   # a reminder, not a refusal and not an approval
    assert objection["pr_comment_url"] in out["additionalContext"] and "Tell Juniper" in out["additionalContext"]

    text = lib.pending_text([{**objection, "thread_id": "t1", "title": "feat: thing", "pr_number": 3456}])
    assert "It will hurt how I read the street." in text and "Tell Juniper in one line" in text
    assert "To answer Orion" not in text   # nothing is owed


def _session_turn(seq):
    return {"speaker": "session", "seq": seq, "meta": {}}


def test_ready_waits_for_the_answer_to_orions_first_review():
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)
    fresh = {"thread_id": "t1", "status": "held", "created_at": (now - timedelta(hours=1)).isoformat()}
    assert gate.ready_verdict(None, [], now=now)[0] is False
    # Not reviewed yet, fresh: refused. After the wait, or when Hub gave up: allowed.
    assert gate.ready_verdict(fresh, [_session_turn(1)], now=now)[0] is False
    old = {**fresh, "created_at": (now - timedelta(hours=25)).isoformat()}
    assert gate.ready_verdict(old, [_session_turn(1)], now=now)[0] is True
    assert gate.ready_verdict({**fresh, "status": "failed"}, [_session_turn(1)], now=now)[0] is True
    # The reason names why the runs failed: a dead run is not Orion declining (Orion, PR #5961 r2 Q2).
    dead = {**fresh, "status": "failed", "status_reason": "orion_run_failed:PoolTimeout: no connection"}
    ok, why = gate.ready_verdict(dead, [_session_turn(1)], now=now)
    assert ok is True and "PoolTimeout" in why and "did not decline" in why
    ok, why = gate.ready_verdict({**dead, "status_reason": "orion_reply_unparsed"}, [_session_turn(1)], now=now)
    assert ok is True and "did reply" in why and "decline" not in why
    # A requeued uncut reply is not a review.
    assert gate.ready_verdict(fresh, [_session_turn(1), _orion_turn(3, requeued=True)], now=now)[0] is False
    # Orion asked: refused until a session wrote after Orion's FIRST question turn.
    asked = [_session_turn(1), _orion_turn(3)]
    assert gate.ready_verdict(fresh, asked, now=now)[0] is False
    assert gate.ready_verdict(old, asked, now=now)[0] is False   # the wait never excuses unanswered questions
    assert gate.ready_verdict(fresh, [*asked, _session_turn(5)], now=now)[0] is True
    # A re-send of the PR (spec/diff attached again) is not an answer (review finding 7).
    resend = {"speaker": "session", "seq": 5, "meta": {"spec": [{"path": "1 file(s)", "kind": "diff"}]}}
    assert gate.ready_verdict(fresh, [*asked, resend], now=now)[0] is False
    # The gate's own waiver record is never an answer (Orion's question 2 on PR 4009): by meta, or by its
    # body prefix on a Hub that predates the field.
    waived = {"speaker": "session", "seq": 6, "meta": {"waiver": True}, "body": "[draft gate] ... waived"}
    assert gate.ready_verdict(fresh, [*asked, waived], now=now)[0] is False
    assert gate.ready_verdict(fresh, [*asked, {**waived, "meta": {}}], now=now)[0] is False
    # NO QUESTIONS first: nothing to answer.
    assert gate.ready_verdict(fresh, [_session_turn(1), _orion_turn(3, no_questions=True)], now=now)[0] is True
    # A durable-runs outage (Orion, PR #4134 r2 Q5): no round-up can run, so the 24 h wait does not end during it.
    down = now - timedelta(hours=3)
    ok, why = gate.ready_verdict(old, [_session_turn(1)], now=now, durable_down_since=down)
    assert ok is False and "cannot reach durable-runs" in why
    assert gate.ready_verdict(fresh, [_session_turn(1), _orion_turn(3, no_questions=True)], now=now,
                              durable_down_since=down)[0] is True   # an outage never blocks a real review
    assert gate.ready_verdict({**fresh, "status": "failed"}, [_session_turn(1)], now=now, durable_down_since=down)[0] is True
    # Outage state unknown (Hub's status read failed): fail closed on the wait path only (Orion, PR #4205 r2 Q2).
    ok, why = gate.ready_verdict(old, [_session_turn(1)], now=now, durable_known=False)
    assert ok is False and "could not be read" in why
    assert gate.ready_verdict(fresh, [_session_turn(1), _orion_turn(3, no_questions=True)], now=now,
                              durable_known=False)[0] is True   # unknown state never blocks a real review
    assert gate.ready_verdict({**fresh, "status": "failed"}, [_session_turn(1)], now=now, durable_known=False)[0] is True


def test_the_gate_reads_hubs_durable_outage_and_marks_an_unread_status_unknown():
    from datetime import datetime, timezone

    class Lib:
        def __init__(self, reply):
            self.reply, self.logged = reply, []

        def request(self, method, path, timeout=4.0):
            assert path == "/api/debug/session-threads"
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

        def log(self, line):
            self.logged.append(line)

    since, last, known = gate.durable_outage(Lib({"durable_down_since": "2026-12-02T08:58:00+00:00",
                                                   "durable_last_outage": {"since": "2026-12-01T10:00:00+00:00",
                                                                           "back": "2026-12-01T15:00:00+00:00"}}))
    assert known is True
    assert since == datetime(2026, 12, 2, 8, 58, tzinfo=timezone.utc)
    assert last == [(datetime(2026, 12, 1, 10, tzinfo=timezone.utc), datetime(2026, 12, 1, 15, tzinfo=timezone.utc))]
    assert gate.durable_outage(Lib({"durable_down_since": None})) == (None, [], True)
    # Unread: unknown, never "up" (Orion, PR #4205 r2 Q2). ready_verdict then refuses on the wait path.
    lib = Lib(RuntimeError("hub down"))
    assert gate.durable_outage(lib) == (None, [], False) and "durable_status_unread" in lib.logged[0]
    lib = Lib(["not", "a", "status"])
    assert gate.durable_outage(lib) == (None, [], False) and "not_an_object" in lib.logged[0]
    # A Hub that lists every ended outage: all are read (Orion, PR #4205 r1 Q4).
    _, spans, _ = gate.durable_outage(Lib({"durable_down_since": None, "durable_outages": [
        {"since": "2026-12-01T10:00:00+00:00", "back": "2026-12-01T11:00:00+00:00"},
        {"since": "2026-12-01T13:00:00+00:00", "back": "2026-12-01T15:00:00+00:00"}, {"since": None}]}))
    assert len(spans) == 2


def test_an_outage_that_just_ended_extends_the_wait_by_its_length():
    """Review finding: a thread that waited 23 h, then 5 h of outage, must not go ready the minute durable-runs is
    back: Orion had no chance to read. The outage's part inside the wait is added to the wait."""
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    thread = {"thread_id": "t1", "status": "held", "created_at": (now - timedelta(hours=28)).isoformat()}
    outage = (now - timedelta(hours=5, minutes=1), now - timedelta(minutes=1))
    ok, why = gate.ready_verdict(thread, [_session_turn(1)], now=now, last_outage=outage)
    assert ok is False   # 28 h - 5 h of outage = 23 h counted
    ok, why = gate.ready_verdict(thread, [_session_turn(1)], now=now + timedelta(hours=1, minutes=1), last_outage=outage)
    assert ok is True and "300 min of durable-runs outage not counted" in why
    # An outage that ended before the thread opened counts nothing.
    early = (now - timedelta(days=3), now - timedelta(days=2))
    assert gate.ready_verdict(thread, [_session_turn(1)], now=now, last_outage=early)[0] is True
    # Every outage inside the wait counts, not only the last (Orion, PR #4205 r1 Q4): 3 h + 2 h = 5 h.
    two = [(now - timedelta(hours=10), now - timedelta(hours=7)), (now - timedelta(hours=3), now - timedelta(hours=1))]
    assert gate.ready_verdict(thread, [_session_turn(1)], now=now, outages=two)[0] is False
    ok, why = gate.ready_verdict(thread, [_session_turn(1)], now=now + timedelta(hours=1, minutes=1), outages=two)
    assert ok is True and "300 min of durable-runs outage not counted" in why


def test_the_gate_hook_refuses_ready_until_orion_was_answered_and_takes_the_override(world, hub):
    _pr(world)
    gate_env = {"ORION_PR_READY_WAIT_H": "24"}
    # An undrafted create is refused.
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr create --fill"), extra_env=gate_env)
    denied, why = _denied(proc)
    assert proc.returncode == 0 and denied and "--draft" in why
    # No thread for the PR (the create hook never reached Hub): the gate sends it to Orion now, and refuses.
    world["diff"].write_text(DIFF)
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"), extra_env=gate_env)
    denied, why = _denied(proc)
    assert denied and "sent it to Orion now (thread abc123)" in why
    [sent] = hub.posts()
    assert sent["pr_number"] == 3456 and any(a.get("kind") == "diff" for a in sent["spec"])
    # Orion asked, nobody answered: refused. Answered: allowed (no output).
    thread = _thread(hub, turns=[{**_answer("o2", 2), "roundup_id": "r1"}])
    thread["thread"]["created_at"] = _now_iso()
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"), extra_env=gate_env)
    denied, why = _denied(proc)
    assert denied and "no session has answered" in why and "ORION_ALLOW_PR_READY=1" in why
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("ORION_ALLOW_PR_READY=1 gh pr ready 3456"), extra_env=gate_env)
    assert proc.returncode == 0 and proc.stdout == ""
    # The waiver is reported on the thread, where Orion reads it (Orion's question 4 on PR 3998).
    waiver = hub.posts()[-1]
    assert waiver["thread_id"] == "abc123def" and "was waived" in waiver["body"] and waiver["waiver"] is True
    thread["turns"].append({"turn_id": "s3", "seq": 3, "speaker": "session", "meta": {}})
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready"), extra_env=gate_env)   # current branch's PR
    assert proc.returncode == 0 and proc.stdout == ""
    # --undo (back to draft) and other commands pass untouched; Hub down refuses ready.
    for command in ("gh pr ready 3456 --undo", "git status", "gh pr view 3456"):
        proc, _ = _run(GATE_HOOK, world, hub.url, _pre(command), extra_env=gate_env)
        assert proc.stdout == "", command
    proc, _ = _run(GATE_HOOK, world, "http://127.0.0.1:9", _pre("gh pr ready 3456"), extra_env=gate_env)
    denied, why = _denied(proc)
    assert denied and "Hub did not answer" in why
    # The kill switch.
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr create --fill"), extra_env={"ORION_PR_DRAFT_GATE": "0"})
    assert proc.stdout == ""


def test_ready_waits_for_junipers_answer_when_the_pull_request_says_so(world, hub):
    """The consent gate (Orion's third review of PR #6038): a yes that is still to come cannot be skipped by marking the pull request ready."""
    def body(text):
        _pr(world)
        world["pr_json"].write_text(json.dumps({**json.loads(world["pr_json"].read_text()), "body": text}))

    def issue(n, state, *labels):
        (world["log"].parent / f"{n}.json").write_text(json.dumps({"state": state, "labels": [{"name": x} for x in labels]}))

    def ready(command="gh pr ready 3456"):
        proc, _ = _run(GATE_HOOK, world, hub.url, _pre(command))
        return _denied(proc) if proc.stdout else (False, "")

    thread = _thread(hub, turns=[{**_answer("o2", 2), "roundup_id": "r1"}])
    thread["thread"]["created_at"] = _now_iso()
    thread["turns"].append({"turn_id": "s3", "seq": 3, "speaker": "session", "meta": {}})
    body("Some words.\n\n**Waits on Juniper: #70 and https://github.com/o/r/issues/71**\n")
    denied, why = ready()                       # GitHub does not say
    assert denied and "issue #70" in why and "GitHub did not say" in why and "ORION_ALLOW_PR_READY=1" in why
    issue(70, "CLOSED", "needs-juniper")
    issue(71, "OPEN", "design", "needs-juniper")
    denied, why = ready()
    assert denied and "waits on Juniper's answer on issue #71, which is open" in why
    assert ready("ORION_ALLOW_PR_READY=1 gh pr ready 3456") == (False, "")
    issue(71, "OPEN", "design")                 # answered, and still open for the work
    assert ready() == (False, "")
    issue(71, "OPEN", "needs-juniper")
    for text in ("A line that starts with `Waits on Juniper: issue #71` holds a pull request.", "Waits on Juniper: her merge", "", None):
        body(text)
        assert ready() == (False, ""), text


# --- the draft gate's env check (spec 2026-11-29 env-sync hardening, decision 1) ----------------------
# When the PR's diff touches an .env_example, create and ready are refused unless check.log holds an `ok`
# line for the PR's HEAD sha. Cannot-run, a missing log and a missing line all refuse. Merge is refused.

_GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_TERMINAL_PROMPT": "0"}


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=cwd, env=_GIT_ENV, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def env_repo(tmp_path):
    """upstream main with services/svc/.env_example; a clone on feat/x whose live .env sits in its own
    services/svc/.env (a standalone clone is its own primary checkout)."""
    up = tmp_path / "upstream"
    (up / "services" / "svc").mkdir(parents=True)
    (up / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\n")
    (up / ".gitignore").write_text(".env\n")
    _git(up, "init", "-q", "-b", "main")
    _git(up, "add", "-A")
    _git(up, "commit", "-qm", "base")
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", str(up), str(work))
    _git(work, "switch", "-qc", "feat/x")
    (work / "services" / "svc" / ".env").write_text("ZZ_OLD=2\n")
    return work


@pytest.fixture()
def envsync(tmp_path, monkeypatch):
    """The sync module the gate imports, with its backup dir (check.log, overrides.log) in tmp_path."""
    mod = gate._envsync()
    monkeypatch.setattr(mod, "DEFAULT_BACKUP_DIR", tmp_path / "env-backups")
    return mod


def _commit_template(repo, text="ZZ_OLD=1\nZZ_NEW=1\n"):
    (repo / "services" / "svc" / ".env_example").write_text(text)
    _git(repo, "commit", "-qam", "template")
    return _git(repo, "rev-parse", "HEAD")


def _create(repo, prefix=""):
    from datetime import datetime, timezone
    return gate.check(f"cd {repo} && {prefix}gh pr create --draft --fill", cwd=str(repo), lib=lib,
                      now=datetime.now(timezone.utc))


def test_env_gate_refuses_create_until_check_log_has_ok_for_this_head(env_repo, envsync, tmp_path):
    assert _create(env_repo) is None                                   # no .env_example change: nothing to gate
    (env_repo / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_NEW=1\n")
    assert _create(env_repo) is None                                   # uncommitted: not in the PR
    sha = _commit_template(env_repo)
    why = _create(env_repo)
    assert why and "services/svc/.env_example" in why and sha[:12] in why and "--check" in why
    assert "ORION_ALLOW_PR_NO_ENV_CHECK=1" in why
    log = envsync.DEFAULT_BACKUP_DIR / "check.log"
    # A cannot-run line, and an ok line for an older sha, do not count.
    envsync.record_check(envsync.DEFAULT_BACKUP_DIR, env_repo, "cannot-run")
    log.write_text(log.read_text() + "2026-12-01T00:00:00Z feat/x 0123456789abcdef ok\n")
    assert _create(env_repo)
    # The line --check writes on exit 0 lets it through.
    envsync.record_check(envsync.DEFAULT_BACKUP_DIR, env_repo, "ok")
    assert log.read_text().splitlines()[-1].split()[1:4] == ["feat/x", sha, "ok"]
    assert _create(env_repo) is None
    # A new commit needs a new check.
    _commit_template(env_repo, "ZZ_OLD=1\nZZ_NEW=2\n")
    assert _create(env_repo)


def test_env_gate_override_is_logged(env_repo, envsync):
    sha = _commit_template(env_repo)
    assert _create(env_repo, prefix="ORION_ALLOW_PR_NO_ENV_CHECK=1 ") is None
    line = (envsync.DEFAULT_BACKUP_DIR / "overrides.log").read_text().splitlines()[-1]
    assert "ORION_ALLOW_PR_NO_ENV_CHECK=1" in line and sha in line


def test_env_gate_cannot_run_refuses(env_repo, envsync, tmp_path):
    _commit_template(env_repo)
    _git(env_repo, "remote", "remove", "origin")                       # git cannot find origin/main
    why = _create(env_repo)
    assert why and "could not tell" in why and "origin/main" in why
    # Not a checkout of this repo (no git, or no services/): nothing to gate.
    assert gate.local_env_facts(str(tmp_path / "not-a-repo")) is None
    plain = tmp_path / "plain"
    plain.mkdir()
    _git(plain, "init", "-q")
    assert gate.local_env_facts(str(plain)) is None


def test_env_gate_kills_a_hanging_git_inside_its_budget(env_repo, tmp_path, monkeypatch, envsync):
    """A git that hangs (here: a wrapper whose child keeps the pipes open, like ssh under a fetch)."""
    fake = tmp_path / "hangbin"
    fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\nsleep 30\n")
    (fake / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    started = time.monotonic()
    facts = gate.local_env_facts(str(env_repo), budget_s=1.0)
    assert time.monotonic() - started < 5
    # A hang at the first git call reads as "not this repo" (rev-parse gave nothing); any later hang is an
    # error that refuses. Either way the hook returns inside its budget.
    assert facts is None or facts["error"]


def test_env_gate_follows_a_relative_cd(env_repo, envsync):
    from datetime import datetime, timezone
    _commit_template(env_repo)
    why = gate.check("cd work && gh pr create --draft --fill", cwd=str(env_repo.parent), lib=lib,
                     now=datetime.now(timezone.utc))
    assert why and "services/svc/.env_example" in why


def test_env_gate_reads_the_head_branch_of_gh_pr_create(env_repo, envsync):
    from datetime import datetime, timezone
    _commit_template(env_repo)
    _git(env_repo, "switch", "-q", "main")
    now = datetime.now(timezone.utc)
    assert gate.check(f"cd {env_repo} && gh pr create --draft --fill", cwd=str(env_repo), lib=lib, now=now) is None
    assert gate.check(f"cd {env_repo} && gh pr create --draft --head feat/x --fill", cwd=str(env_repo), lib=lib,
                      now=now)


def test_the_gate_hook_runs_the_env_check_on_a_drafted_create(world, hub, env_repo, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _commit_template(env_repo)
    proc, took = _run(GATE_HOOK, world, hub.url, _pre(f"cd {env_repo} && gh pr create --draft --fill"),
                      extra_env={"HOME": str(home)})
    denied, why = _denied(proc)
    assert proc.returncode == 0 and denied and "check.log has no ok line" in why and took < 15
    # The ok line, written where the hook's HOME points, lets it through.
    gate._envsync().record_check(home / ".orion" / "env-backups", env_repo, "ok")
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre(f"cd {env_repo} && gh pr create --draft --fill"),
                   extra_env={"HOME": str(home)})
    assert proc.returncode == 0 and proc.stdout == ""


def test_the_gate_hook_refuses_ready_for_an_env_pr_without_an_ok_line(world, hub, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    sha = "ab" * 20
    world["pr_json"].write_text(json.dumps({
        "number": 3456, "url": "https://github.com/o/r/pull/3456", "title": "feat: thing", "headRefName": "feat/thing",
        "headRefOid": sha, "files": [{"path": "services/svc/.env_example", "additions": 1, "deletions": 0}]}))
    env = {"HOME": str(home), "ORION_PR_READY_WAIT_H": "24"}
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"), extra_env=env)
    denied, why = _denied(proc)
    assert denied and "PR #3456 changes services/svc/.env_example" in why
    # ORION_ALLOW_PR_READY waives Orion's review, not the env check.
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("ORION_ALLOW_PR_READY=1 gh pr ready 3456"), extra_env=env)
    assert _denied(proc)[0]
    # With the ok line the env check passes and the Orion-review rule decides (no thread yet: refused, sent).
    (home / ".orion" / "env-backups").mkdir(parents=True)
    log = home / ".orion" / "env-backups" / "check.log"
    log.write_text(f"2026-12-01T00:00:00Z feat/thing {sha} ok host=h env_root=/somewhere/else\n")
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"), extra_env=env)
    assert "check.log has no ok line" in _denied(proc)[1]   # an ok against another .env root does not count
    root = gate._primary_root(str(world["repo"]))
    log.write_text(f"2026-12-01T00:00:00Z feat/thing {sha} ok host=h env_root={root}\n")
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("gh pr ready 3456"), extra_env=env)
    denied, why = _denied(proc)
    assert denied and "Orion had no thread" in why


@pytest.mark.parametrize("command", ["gh pr merge 3456 --squash", "cd /x && gh pr merge", "rtk gh pr merge 12 -m",
                                     "gh.real pr merge 12", "/usr/local/bin/gh.real pr merge 12 --squash",
                                     "scripts/gh_bot.sh pr merge 12", "sh scripts/gh_bot.sh pr merge 12"])
def test_merge_is_refused(command):
    from datetime import datetime, timezone
    why = gate.check(command, cwd="/tmp", lib=lib, now=datetime.now(timezone.utc))
    assert why and "Juniper merges" in why


def test_merge_help_is_not_refused():
    from datetime import datetime, timezone
    assert gate.check("gh pr merge --help", cwd="/tmp", lib=lib, now=datetime.now(timezone.utc)) is None
    # gh gives --subject the value -h and merges: not a help request (issue #4247's twin in this hook).
    assert gate.check("gh pr merge 5 --subject -h", cwd="/tmp", lib=lib, now=datetime.now(timezone.utc))


def _mcp(tool, **tool_input):
    return {"session_id": "sess-A", "hook_event_name": "PreToolUse", "tool_name": f"mcp__github__{tool}",
            "tool_input": {"owner": "o", "repo": "r", **tool_input}}


def test_the_gate_hook_covers_the_github_mcp_pr_tools(world, hub, env_repo, tmp_path):
    """The deterministic half of the MCP proof: the script refuses MCP payloads. Whether Claude Code's
    matcher fires on a live MCP call is checked live (PR report)."""
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home)}
    _commit_template(env_repo)
    # The hook resolves the session's worktree from its own cwd when the agent board has no entry.
    payload = _mcp("create_pull_request", head="feat/x", base="main", title="t")
    proc, _ = _run(GATE_HOOK, world, hub.url, payload, extra_env=env, cwd=env_repo)
    denied, why = _denied(proc)
    assert denied and "draft: true" in why
    # draft create that touches an .env_example with no ok line: refused.
    payload["tool_input"]["draft"] = True
    proc, _ = _run(GATE_HOOK, world, hub.url, payload, extra_env=env, cwd=env_repo)
    denied, why = _denied(proc)
    assert denied and "check.log has no ok line" in why
    gate._envsync().record_check(home / ".orion" / "env-backups", env_repo, "ok")
    proc, _ = _run(GATE_HOOK, world, hub.url, payload, extra_env=env, cwd=env_repo)
    assert proc.stdout == ""
    # merge: refused. update with draft=false: the ready rules (no Orion thread yet: refused).
    proc, _ = _run(GATE_HOOK, world, hub.url, _mcp("merge_pull_request", pullNumber=3456), extra_env=env)
    assert _denied(proc)[0] and "Juniper merges" in _denied(proc)[1]
    _pr(world)
    proc, _ = _run(GATE_HOOK, world, hub.url, _mcp("update_pull_request", pullNumber=3456, draft=False), extra_env=env)
    denied, why = _denied(proc)
    assert denied and "PR #3456" in why
    # Other MCP calls and other updates pass untouched.
    for p in (_mcp("update_pull_request", pullNumber=3456, title="x"), _mcp("get_pull_request", pullNumber=3456),
              _mcp("create_pull_request_review", pullNumber=3456)):
        proc, _ = _run(GATE_HOOK, world, hub.url, p, extra_env=env)
        assert proc.stdout == "", p["tool_name"]


def test_settings_register_the_gate_for_the_mcp_pr_tools():
    import re
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    entries = [e for e in settings["hooks"]["PreToolUse"]
               if any("pr_draft_gate.py" in h.get("command", "") for h in e["hooks"])]
    matchers = [e["matcher"] for e in entries]
    assert "Bash" in matchers
    mcp = [m for m in matchers if m != "Bash"]
    assert len(mcp) == 1
    for name in ("mcp__github__create_pull_request", "mcp__github__update_pull_request",
                 "mcp__github__merge_pull_request"):
        assert re.fullmatch(mcp[0], name), name
    assert re.fullmatch(mcp[0], "mcp__claude_ai_GitHub__create_pull_request")
    assert not re.fullmatch(mcp[0], "mcp__github__get_pull_request")


def test_ready_reads_local_git_when_gh_lists_100_files(world, hub, env_repo, tmp_path):
    """gh lists at most 100 files; a template change past the cut must still count as touched."""
    home = tmp_path / "home"
    home.mkdir()
    sha = _commit_template(env_repo)
    world["pr_json"].write_text(json.dumps({
        "number": 3456, "url": "https://github.com/o/r/pull/3456", "title": "t", "headRefName": "feat/x",
        "headRefOid": sha, "files": [{"path": f"docs/f{i}.md", "additions": 1, "deletions": 0} for i in range(100)]}))
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre(f"cd {env_repo} && gh pr ready 3456"), extra_env={"HOME": str(home)})
    denied, why = _denied(proc)
    assert denied and "services/svc/.env_example" in why


def test_env_override_on_ready_is_posted_to_orions_thread(world, hub, tmp_path):
    """Orion's review of #4074, q4: the env waiver lands where Orion reads, not only in overrides.log."""
    home = tmp_path / "home"
    home.mkdir()
    world["pr_json"].write_text(json.dumps({
        "number": 3456, "url": "https://github.com/o/r/pull/3456", "title": "t", "headRefName": "feat/thing",
        "headRefOid": "cd" * 20, "files": [{"path": "services/svc/.env_example", "additions": 1, "deletions": 0}]}))
    thread = _thread(hub, turns=[{**_answer("o2", 2), "roundup_id": "r1"}])
    thread["thread"]["created_at"] = _now_iso()
    thread["turns"].append({"turn_id": "s3", "seq": 3, "speaker": "session", "meta": {}})
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre("ORION_ALLOW_PR_NO_ENV_CHECK=1 gh pr ready 3456"),
                   extra_env={"HOME": str(home)})
    assert proc.returncode == 0 and proc.stdout == ""
    waiver = hub.posts()[-1]
    assert "ORION_ALLOW_PR_NO_ENV_CHECK=1" in waiver["body"] and "services/svc/.env_example" in waiver["body"]
    assert waiver["waiver"] is True
    assert "ORION_ALLOW_PR_NO_ENV_CHECK=1" in (home / ".orion" / "env-backups" / "overrides.log").read_text()


def test_ready_override_still_runs_the_env_check_when_gh_cannot_find_the_pr(world, hub, env_repo, tmp_path):
    """Orion's review of #4074, q8: no PR from gh -> the gate checks this checkout's HEAD before the review waiver."""
    home = tmp_path / "home"
    home.mkdir()
    _commit_template(env_repo)
    world["pr_json"].unlink(missing_ok=True)   # the stand-in gh exits 1: no PR found
    proc, _ = _run(GATE_HOOK, world, hub.url, _pre(f"cd {env_repo} && ORION_ALLOW_PR_READY=1 gh pr ready"),
                   extra_env={"HOME": str(home)})
    denied, why = _denied(proc)
    assert denied and "services/svc/.env_example" in why


def test_create_head_pushed_from_elsewhere_is_fetched_then_checked(env_repo, envsync, tmp_path):
    """Orion's review of #4074, q8: a --head branch this clone has never seen is fetched, not refused blind."""
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(tmp_path / "upstream"), str(other))
    _git(other, "switch", "-qc", "feat/elsewhere")
    (other / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_FAR=1\n")
    _git(other, "commit", "-qam", "far key")
    _git(other, "push", "-q", "origin", "feat/elsewhere")
    sha = _git(other, "rev-parse", "HEAD")
    facts = gate.local_env_facts(str(env_repo), "feat/elsewhere")
    assert facts["error"] == "" and facts["sha"] == sha and facts["touched"] == ["services/svc/.env_example"]
    # A branch that exists nowhere is still cannot-run (refuses).
    assert gate.local_env_facts(str(env_repo), "feat/nowhere")["error"]


def test_mcp_create_for_this_repo_with_no_readable_checkout_is_cannot_run(world, hub, tmp_path, monkeypatch):
    """Orion's review of #4074, round 2 q5: the tool names this repo; a directory that cannot answer refuses."""
    from datetime import datetime, timezone
    monkeypatch.setattr(lib, "REPO_ROOT", tmp_path / "not-a-checkout")
    why = gate.mcp_check("mcp__github__create_pull_request",
                         {"owner": "junebug-junie", "repo": "Orion-Sapienform", "head": "feat/x", "draft": True},
                         cwd=str(tmp_path), lib=lib, now=datetime.now(timezone.utc))
    assert why and "could not tell" in why
    # Another repo: not this gate's business.
    assert gate.mcp_check("mcp__github__create_pull_request",
                          {"owner": "someone", "repo": "other", "head": "x", "draft": True},
                          cwd=str(tmp_path), lib=lib, now=datetime.now(timezone.utc)) is None


def test_session_start_shows_recent_env_waivers(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
    import session_start_worktree_summary as ssw
    log = tmp_path / "overrides.log"
    log.write_text("2026-12-01T00:00:00Z\tORION_ALLOW_STALE_ENV_OVERWRITE=1\torion-hub\tHUB_PORT\n"
                   "2026-11-01T00:00:00Z\t--allow-untouched\told\tX\n")
    from datetime import datetime, timezone
    now = datetime(2026, 12, 1, 6, tzinfo=timezone.utc).timestamp()
    note = ssw.env_overrides_note(log, now=now)
    assert "ORION_ALLOW_STALE_ENV_OVERWRITE=1 orion-hub HUB_PORT" in note and "old" not in note and "(1)" in note
    assert ssw.env_overrides_note(tmp_path / "absent.log", now=now) == ""
    # Unreadable is said, never silent (Orion's review of #4074, round 3 q1).
    assert "not readable" in ssw.env_overrides_note(tmp_path, now=now)


def test_session_start_warns_when_every_ok_line_predates_env_root(tmp_path):
    """Orion's review of #4074, round 3 q3: old ok lines stop counting at merge; say so at session start."""
    sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
    import session_start_worktree_summary as ssw
    log = tmp_path / "check.log"
    log.write_text("2026-11-30T00:00:00Z main abc ok\n2026-11-30T00:01:00Z main abd ok\n")
    note = ssw.check_log_note(log)
    assert "2 ok lines" in note and "make env-check" in note
    with log.open("a") as fh:
        fh.write("2026-12-01T00:00:00Z main abe ok host=h env_root=/r\n")
    assert ssw.check_log_note(log) == ""
    assert ssw.check_log_note(tmp_path / "absent.log") == ""


def test_ready_posts_branch_waivers_that_predate_the_pr_thread(tmp_path, monkeypatch):
    """Orion's review of #4074, round 3 q1: a waiver logged before the PR had a thread reaches Orion at ready."""
    import sync_local_env_from_example as envsync
    log = tmp_path / "overrides.log"
    log.write_text("2026-12-01T01:00:00Z\t--allow-untouched\torion-hub\tHUB_X\tfeat/x\n"
                   "2026-12-01T01:00:00Z\t--allow-untouched\torion-hub\tHUB_Y\tfeat/other\n"
                   "2026-12-01T05:00:00Z\tORION_ALLOW_STALE_ENV_OVERWRITE=1\torion-hub\tHUB_Z\tfeat/x\n"
                   "2026-12-01T01:00:00Z\tORION_ALLOW_PR_NO_ENV_CHECK=1\tPR #1\tabc\n")
    monkeypatch.setattr(envsync, "DEFAULT_BACKUP_DIR", tmp_path)
    from datetime import datetime, timezone
    before = datetime(2026, 12, 1, 3, tzinfo=timezone.utc)
    assert gate.branch_waivers("feat/x", before) == [("--allow-untouched", "orion-hub", ["HUB_X"])]

    class L:
        replies = []

        def reply(self, tid, body, **kw):
            self.replies.append((tid, body, kw.get("waiver")))

        def log(self, line):
            pass
    fake = L()
    gate.report_branch_waivers(fake, {"thread_id": "t9", "created_at": before.isoformat()}, "feat/x", session_id="s")
    (tid, body, waiver), = fake.replies
    assert tid == "t9" and waiver and "orion-hub (HUB_X)" in body and "HUB_Z" not in body
