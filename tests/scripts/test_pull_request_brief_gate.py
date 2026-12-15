"""The plain-language brief: client hook and the GitHub check."""
from __future__ import annotations

import io
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
sys.path.insert(0, str(ROOT / "scripts"))

import pr_draft_gate as draft  # noqa: E402
import pull_request_brief_gate as gate  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "pull_request_brief" / "pr-4638-body.md"


@pytest.fixture(autouse=True)
def _no_real_step_summary(monkeypatch):
    """On a GitHub runner the variable is set for every step. A test must not write the job's real summary."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


DOC = "docs/agent-contract/pull-request-brief.md"

BRIEF = """## Why this exists

People cannot tell why a pull request exists from the file list alone, so this brief says it in plain words.

## The broader arc

No broader arc found. Searched design specs and open issues for an epic about pull request descriptions.

## What came before

This is the first change in this work.

## Related tickets

No related ticket turned up. Searched open issues for a pull request brief and found none.

## What this changes

A person can read why a change exists before the file list. Not verified on the running system yet.

## What this does not do

It does not grade whether the English is good, and it does not rewrite old tickets into plain words.

## Summary

The technical report starts here.
"""


def _payload(command: str, **extra) -> dict:
    body = {"session_id": "sess-A", "hook_event_name": "PreToolUse", "tool_name": "Bash",
            "cwd": extra.pop("cwd", ""), "tool_input": {"command": command}}
    body.update(extra)
    return body


def _heredoc(body: str, *, draft_flag: str = "--draft") -> str:
    return f"gh pr create {draft_flag} --title brief --body \"$(cat <<'EOF'\n{body}\nEOF\n)\""


def test_a_full_brief_is_allowed():
    assert gate.check_text(BRIEF) is None
    assert gate.evaluate(_payload(_heredoc(BRIEF))) is None


def test_strip_heredocs_hides_the_brief_and_the_raw_extract_still_sees_it():
    command = _heredoc(BRIEF)
    assert "## Why this exists" not in draft.strip_heredocs(command)
    assert gate.evaluate(_payload(command)) is None


def test_missing_heading_is_named():
    text = BRIEF.replace("## What this changes\n", "", 1)
    reason = gate.check_text(text)
    assert reason and "What this changes" in reason and DOC in reason


def test_empty_tbd_url_and_issue_number_are_refused():
    for bad in ("TBD TBD TBD TBD TBD TBD", "https://example.com/only", "issue #12 issue #34"):
        text = BRIEF.replace(
            "This is the first change in this work.",
            bad,
            1,
        )
        reason = gate.check_text(text)
        assert reason and "What came before" in reason


def test_no_broader_arc_without_a_search_note_is_refused():
    text = BRIEF.replace(
        "No broader arc found. Searched design specs and open issues for an epic about pull request descriptions.",
        "No broader arc found.",
        1,
    )
    reason = gate.check_text(text)
    assert reason and "searched" in reason.lower()


def test_this_is_the_first_sentence_passes_and_the_short_one_does_not():
    assert gate.check_text(BRIEF) is None
    short = BRIEF.replace("This is the first change in this work.", "This is the first.", 1)
    assert gate.check_text(short) and "What came before" in gate.check_text(short)


def test_summary_must_follow_the_brief():
    assert gate.check_text(BRIEF.replace("## Summary\n", "", 1))
    swapped = BRIEF.replace("## Summary", "## Notes", 1)
    assert "Summary" in (gate.check_text(swapped) or "")


def test_fenced_headings_do_not_count():
    quoted = "```markdown\n" + BRIEF + "\n```\n\n" + BRIEF
    assert gate.check_text(quoted) is None
    only_fence = "```markdown\n" + BRIEF + "\n```\n"
    assert gate.check_text(only_fence)


def test_unreadable_body_fill_and_dollar_variable_are_refused():
    for command in (
        "gh pr create --draft --title x",
        "gh pr create --draft --fill",
        "gh pr create --draft --body \"$BODY\"",
    ):
        reason = gate.evaluate(_payload(command))
        assert reason and "EOF" in reason and DOC in reason


def test_body_file_on_disk_is_read(tmp_path):
    path = tmp_path / "brief.md"
    path.write_text(BRIEF, encoding="utf-8")
    command = f"gh pr create --draft --body-file {path}"
    assert gate.evaluate(_payload(command)) is None


def test_body_file_written_in_the_same_command_uses_the_heredoc_not_the_disk(tmp_path):
    stale = tmp_path / "brief.md"
    stale.write_text("not the brief\n", encoding="utf-8")
    command = f"cat > {stale} <<'EOF'\n{BRIEF}\nEOF\ngh pr create --draft --body-file {stale}"
    assert gate.evaluate(_payload(command)) is None


def test_missing_body_file_is_refused(tmp_path):
    missing = tmp_path / "nope.md"
    reason = gate.evaluate(_payload(f"gh pr create --draft --body-file {missing}"))
    assert reason and "earlier command" in reason


def test_mcp_create_uses_tool_input_body():
    ok = {"tool_name": "mcp__github__create_pull_request", "tool_input": {"body": BRIEF}}
    assert gate.evaluate(ok) is None
    missing = {"tool_name": "mcp__github__create_pull_request", "tool_input": {}}
    assert gate.evaluate(missing)
    assert gate.evaluate({"tool_name": "mcp__github__merge_pull_request", "tool_input": {}}) is None


def test_help_and_unrelated_commands_allow_without_a_log(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ORION_SESSION_THREADS_LOG", str(tmp_path / "hooks.log"))
    assert gate.evaluate(_payload("gh pr create --help")) is None
    assert gate.evaluate(_payload("git status")) is None
    assert not (tmp_path / "hooks.log").exists()


def test_one_bad_create_in_a_chain_refuses():
    command = _heredoc(BRIEF) + " && gh pr create --draft --fill"
    assert gate.evaluate(_payload(command))


def test_override_is_logged_and_posted(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ORION_SESSION_THREADS_LOG", str(tmp_path / "hooks.log"))
    posted = []
    monkeypatch.setattr(draft, "report_override", lambda *args, **kwargs: posted.append(kwargs.get("text") or args))
    assert gate.evaluate(_payload("ORION_ALLOW_PR_NO_BRIEF=1 gh pr create --draft --fill")) is None
    log = (tmp_path / "hooks.log").read_text(encoding="utf-8")
    overrides = (tmp_path / ".orion" / "env-backups" / "overrides.log").read_text(encoding="utf-8")
    assert "pull_request_brief_gate override" in log
    assert "ORION_ALLOW_PR_NO_BRIEF=1" in overrides
    assert posted and "ORION_ALLOW_PR_NO_BRIEF" in posted[0]


def test_kill_switch_allows_only_a_create_and_session_start_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ORION_SESSION_THREADS_LOG", str(tmp_path / "hooks.log"))
    monkeypatch.setenv("ORION_PULL_REQUEST_BRIEF_GATE", "0")
    monkeypatch.setattr(draft, "report_override", lambda *a, **k: None)
    assert gate.evaluate(_payload("gh pr create --draft --fill")) is None
    assert "disabled" in (tmp_path / "hooks.log").read_text(encoding="utf-8")
    assert "ORION_PULL_REQUEST_BRIEF_GATE=0" in (
        tmp_path / ".orion" / "env-backups" / "overrides.log").read_text(encoding="utf-8")
    (tmp_path / "hooks.log").unlink()
    assert gate.evaluate(_payload("git status")) is None
    assert not (tmp_path / "hooks.log").exists()
    import session_start_worktree_summary as start
    note = start.brief_gate_off_note()
    assert "ORION_PULL_REQUEST_BRIEF_GATE" in note


def test_a_crash_logs_and_does_not_deny(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_SESSION_THREADS_LOG", str(tmp_path / "hooks.log"))

    def boom(_payload):
        raise RuntimeError("boom")

    monkeypatch.setattr(gate, "evaluate", boom)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert gate.main([]) == 0
    assert "deny" not in capsys.readouterr().out
    assert "pull_request_brief_gate failed" in (tmp_path / "hooks.log").read_text(encoding="utf-8")


def test_hook_mode_does_not_open_a_socket(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    text = BRIEF.replace(
        "No related ticket turned up. Searched open issues for a pull request brief and found none.",
        "The round-up does not show check results to Orion yet. issue #4654",
        1,
    )
    assert gate.evaluate(_payload(_heredoc(text))) is None
    assert gate.issue_numbers(text) == ["4654"]


def _event(body: str) -> dict:
    return {"pull_request": {"body": body}, "repository": {"full_name": "junebug-junie/Orion-Sapienform"}}


def test_ci_accepts_pull_request_4638_with_zero_lookups(monkeypatch):
    calls = []
    monkeypatch.setattr(gate, "lookup_issue", lambda *a, **k: calls.append(a) or "issue")
    body = FIXTURE.read_text(encoding="utf-8")
    assert gate.check_event(_event(body)) is None
    assert calls == []


def test_ci_rejects_a_missing_issue_a_pull_request_number_and_an_api_error(monkeypatch):
    body = FIXTURE.read_text(encoding="utf-8")
    quoted = body.replace(
        "No related ticket turned up. Searched open issues for pull request descriptions, review templates, and plain-language writeups.",
        "No related ticket turned up, then a fake number was added. issue #9999999",
        1,
    )

    def missing(full, number, **_k):
        assert number == "9999999"
        return "missing"

    monkeypatch.setattr(gate, "lookup_issue", missing)
    reason = gate.check_event(_event(quoted))
    assert reason and "9999999" in reason

    pulled = quoted.replace("issue #9999999", "issue #4638")

    def is_pull(full, number, **_k):
        return "pull"

    monkeypatch.setattr(gate, "lookup_issue", is_pull)
    reason = gate.check_event(_event(pulled))
    assert reason and "pull request" in reason and "4638" in reason

    def errored(full, number, **_k):
        return "error"

    monkeypatch.setattr(gate, "lookup_issue", errored)
    reason = gate.check_event(_event(pulled))
    assert reason and "Could not check issue #4638" in reason


def test_lookup_issue_classifies_the_api_answer(monkeypatch):
    def fake_open(request, timeout=10):
        url = request.full_url
        if url.endswith("/9999999"):
            raise urllib.error.HTTPError(url, 404, "missing", hdrs=None, fp=None)
        if url.endswith("/403"):
            raise urllib.error.HTTPError(url, 403, "denied", hdrs=None, fp=None)
        if url.endswith("/4638"):
            return io.BytesIO(b'{"number": 4638, "pull_request": {"url": "x"}}')
        if url.endswith("/1"):
            raise TimeoutError("timed out")
        return io.BytesIO(b'{"number": 4654}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    assert gate.lookup_issue("junebug-junie/Orion-Sapienform", "4654") == "issue"
    assert gate.lookup_issue("junebug-junie/Orion-Sapienform", "4638") == "pull"
    assert gate.lookup_issue("junebug-junie/Orion-Sapienform", "9999999") == "missing"
    assert gate.lookup_issue("junebug-junie/Orion-Sapienform", "403") == "error"
    assert gate.lookup_issue("junebug-junie/Orion-Sapienform", "1") == "error"


def test_event_file_main_fails_closed(tmp_path, capsys):
    event = tmp_path / "event.json"
    event.write_text(json.dumps(_event("nope")), encoding="utf-8")
    assert gate.main(["--event", str(event)]) == 1
    assert "Missing" in capsys.readouterr().err
    assert gate.main(["--event", str(tmp_path / "absent.json")]) == 1
    assert "::error title=pull-request-brief::failed: could not read the pull request event" in capsys.readouterr().out


def test_a_report_that_cannot_print_does_not_turn_red_into_green(tmp_path, monkeypatch):
    event = tmp_path / "event.json"
    event.write_text(json.dumps(_event("nope")), encoding="utf-8")
    real_print = print

    def broken(*args, **kwargs):
        if args and str(args[0]).startswith("::"):
            raise UnicodeEncodeError("ascii", "x", 0, 1, "annotation cannot be printed")
        real_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", broken)
    assert gate.main(["--event", str(event)]) == 1


def test_no_brief_label_waives_the_check_and_names_it(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(gate, "lookup_issue", lambda *a, **k: calls.append(a) or "issue")
    summary = tmp_path / "summary.md"
    summary.write_text("an earlier step wrote this\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    # A full brief with an issue number: without the label this body reaches the lookup, so calls == [] means skipped.
    body = _related("The check was evidence only and now blocks, tracked as issue #4653.")
    assert gate.check_event(_event(body)) is None and calls
    calls.clear()
    event = _event(body)
    event["pull_request"]["labels"] = [{"name": "no-brief"}]
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 0
    out = capsys.readouterr().out
    assert "waived by label no-brief" in out
    assert "::notice title=pull-request-brief::waived by label no-brief" in out
    written = summary.read_text(encoding="utf-8").splitlines()
    assert written[0] == "an earlier step wrote this"  # appended, not overwritten
    assert written[1].startswith("pull-request-brief: waived by label no-brief.")
    assert "were not checked" in written[1]
    assert calls == []

    renamed = _event("no brief here")
    renamed["pull_request"]["labels"] = [{"name": "No-Brief"}]
    assert gate.label_waiver(renamed)

    other = _event("no brief here")
    other["pull_request"]["labels"] = [{"name": "documentation"}]
    reason = gate.check_event(other)
    assert reason and "Missing" in reason


def test_removing_the_label_turns_the_check_red_again(tmp_path, monkeypatch, capsys):
    """The unlabeled event: the label rides at the top level, and pull_request.labels no longer has it."""
    monkeypatch.setattr(gate, "lookup_issue", lambda *a, **k: "issue")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    path = tmp_path / "event.json"

    labeled = _event("no brief here")
    labeled.update(action="labeled", label={"name": "no-brief"})
    labeled["pull_request"]["labels"] = [{"name": "no-brief"}]
    path.write_text(json.dumps(labeled), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 0
    capsys.readouterr()

    unlabeled = _event("no brief here")
    unlabeled.update(action="unlabeled", label={"name": "no-brief"})
    unlabeled["pull_request"]["labels"] = [{"name": "documentation"}]
    path.write_text(json.dumps(unlabeled), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 1
    captured = capsys.readouterr()
    assert "Missing" in captured.err
    assert "waived" not in captured.out
    assert "::error title=pull-request-brief::failed: Missing" in captured.out
    lines = summary.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("pull-request-brief: waived by label")
    assert lines[1].startswith("pull-request-brief: failed: Missing")

    unlabeled["pull_request"]["labels"] = []
    path.write_text(json.dumps(unlabeled), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 1


def test_a_checked_pass_says_what_it_verified(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(gate, "lookup_issue", lambda *a, **k: calls.append(a[1]) or "issue")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    path = tmp_path / "event.json"

    path.write_text(json.dumps(_event(_related(
        "The check was evidence only and now blocks, tracked as issue #4653 and issue #4654."))), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 0
    out = capsys.readouterr().out
    assert calls == ["4653", "4654"]
    assert "::notice title=pull-request-brief::checked: the six parts are present." in out
    assert "issue #4653, issue #4654" in out
    assert "waived" not in out

    path.write_text(json.dumps(_event(BRIEF)), encoding="utf-8")
    assert gate.main(["--event", str(path)]) == 0
    assert "nothing was looked up" in capsys.readouterr().out
    lines = summary.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(line.startswith("pull-request-brief: checked:") for line in lines)


def test_skills_match_and_hooks_are_wired():
    cursor = ROOT / ".cursor" / "skills" / "pull-request-brief" / "SKILL.md"
    claude = ROOT / ".claude" / "skills" / "pull-request-brief" / "SKILL.md"
    assert cursor.read_bytes() == claude.read_bytes()
    assert not cursor.is_symlink() and not claude.is_symlink()
    assert "disable-model-invocation" not in cursor.read_text(encoding="utf-8")
    claude_settings = (ROOT / ".claude" / "settings.json").read_text(encoding="utf-8")
    cursor_hooks = (ROOT / ".cursor" / "hooks.json").read_text(encoding="utf-8")
    assert claude_settings.count("pull_request_brief_gate.py") >= 2
    assert "pull_request_brief_gate.py" in cursor_hooks
    workflow = (ROOT / ".github" / "workflows" / "pull-request-brief.yml").read_text(encoding="utf-8")
    for word in ("--event", "issues: read"):
        assert word in workflow
    assert "pull-request-brief" in workflow
    # Parsed, not searched as text: a comment that mentions "labeled" must not pass.
    import yaml
    parsed = yaml.safe_load(workflow)
    triggers = parsed.get("on", parsed.get(True))  # PyYAML reads a bare `on` key as True
    types = triggers["pull_request"]["types"]
    for kind in ("opened", "edited", "synchronize", "reopened", "ready_for_review", "labeled", "unlabeled"):
        assert kind in types
    assert "github.event.pull_request.number" in parsed["concurrency"]["group"]
    assert parsed["concurrency"]["cancel-in-progress"] is True
    job = parsed["jobs"]["pull-request-brief"]
    assert job["name"] == "pull-request-brief"  # the name main's branch protection requires
    assert any("pull_request_brief_gate.py --event" in str(step.get("run", "")) for step in job["steps"])
    gates = (ROOT / ".github" / "workflows" / "orion-static-gates.yml").read_text(encoding="utf-8")
    assert "tests/scripts/test_pull_request_brief_gate.py" in gates  # these tests run in CI


def test_template_points_at_the_procedure():
    template = (ROOT / "docs" / "agent-contract" / "pr-report-template.md").read_text(encoding="utf-8")
    procedure = (ROOT / "docs" / "agent-contract" / "pull-request-brief.md").read_text(encoding="utf-8")
    assert "docs/agent-contract/pull-request-brief.md" in template
    assert "## Why this exists" in template and "## What this does not do" in template
    assert "gh issue view" in procedure
    assert f"`{gate.WAIVER_LABEL}`" in procedure and "waived by label" in procedure
    assert gate.WAIVER_LABEL == "no-brief"


def _related(line: str) -> str:
    return BRIEF.replace(
        "No related ticket turned up. Searched open issues for a pull request brief and found none.", line, 1)


def test_bare_issue_number_in_related_tickets_is_refused():
    for line in ("Round-up does not show check results to Orion yet, see #4654 for the plan.",
                 "Round-up does not show check results, see [#4654](https://github.com/o/r/issues/4654)."):
        reason = gate.check_text(_related(line))
        assert reason and "bare #4654" in reason and "issue #4654" in reason, line


def test_labeled_closing_fenced_and_code_refs_are_allowed():
    for line in ("Round-up does not show check results yet, tracked as issue #4654 here.",
                 "This follows the draft gate that PR #4192 added for every pull request.",
                 "Fixes #4654 because the round-up now shows each check result to Orion.",
                 "The hook reads the `#123` token in the commit text and nothing else here."):
        assert gate.check_text(_related(line)) is None, line


def test_issue_numbers_reads_closing_keywords_and_issue_links():
    text = _related("Fixes #7 and issue #8, also https://github.com/o/r/issues/9 and issue #7 again here.")
    assert gate.issue_numbers(text) == ["7", "8", "9"]
