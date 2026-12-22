"""The handoff eval: kind, prompts, context share, and the successor's prompts before its first edit."""

from __future__ import annotations

import io
import json
from importlib import util
from pathlib import Path

from orion.dev_universe.control.log import EventLog

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "orion" / "dev_universe" / "evals" / "run_handoff_eval.py"
WT = "/mnt/scripts/Orion-Sapienform-foo"


def _eval():
    spec = util.spec_from_file_location("du_handoff_eval", EVAL)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _transcript(folder: Path, sid: str, records: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{sid}.jsonl").open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _user(text, **extra):
    return {"type": "user", "promptSource": "typed", "message": {"role": "user", "content": text}, **extra}


def _edit(path, **extra):
    return {"type": "assistant", **extra, "message": {"content": [{"type": "tool_use", "name": "Edit", "id": "x",
                                                                    "input": {"file_path": path}}]}}


def _handoff(log, frm, spawn, kind, prompts, share, to=None):
    log.append("handoff", actor=f"session:{frm}", authority_class="coordinate", from_session=frm, lineage="lin",
               spawn_id=spawn, budget_kind=kind, prompts=prompts, context_share=share, facts_source="hook_state")
    if to:
        log.append("session_bound", actor="hook", authority_class="observe", session_id=to, spawn_id=spawn)


def test_handoff_eval_reports_rework_per_kind(tmp_path):
    state, projects = tmp_path / "state", tmp_path / "projects"
    log = EventLog(state)
    _handoff(log, "a", "sp-1", "build", 7, 0.31, to="s1")
    _handoff(log, "b", "sp-2", "build", 6, 0.62, to="s2")
    _handoff(log, "c", "sp-3", "design", 4, 0.2, to="s3")
    _handoff(log, "d", "sp-4", "design", 4, 0.1)  # never bound: not counted
    _handoff(log, "e", "sp-5", "design", 3, 0.1, to="s5-gone")  # bound, transcript missing
    folder = projects / "-mnt-scripts-Orion-Sapienform-foo"
    # s1 edits after its handoff prompt; the handoff prompt (typed by the control plane), a
    # sidechain edit and a tool-result echo do not count.
    _transcript(folder, "s1", [_user("You are continuing lineage lin"), _edit(f"{WT}/x.py", isSidechain=True),
                               {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
                               _user("go on"), _user("and this"), _edit(f"{WT}/x.py")])
    _transcript(folder, "s2", [_user("You are continuing lineage lin"), _edit(f"{WT}/y.py")])
    _transcript(folder, "s3", [_user("You are continuing"), _user("hm")])  # never edited
    out = io.StringIO()
    assert _eval().main(["--state", str(state), "--projects", str(projects)], out=out) == 0
    text = out.getvalue()
    lines = text.splitlines()
    assert sum(1 for line in lines if " prompts=" in line) == 4
    assert "build prompts=7 context_tokens=None share=0.31 of None successor=s1 before_first_edit=2" in text
    assert "design prompts=4 context_tokens=None share=0.2 of None successor=s3 before_first_edit=none" in text
    assert "successor=s5-gone before_first_edit=no transcript" in text
    summary = json.loads(text[text.index("{"):])
    assert summary["build"] == {"handoffs": 2, "with_transcript": 2, "mean_prompts": 6.5, "with_context_tokens": 0, "mean_context_tokens": None, "mean_context_share": 0.465,
                                "mean_before_first_edit": 1.0, "median_before_first_edit": 1.0, "never_edited": 0}
    assert summary["design"]["handoffs"] == 2 and summary["design"]["never_edited"] == 1
    assert summary["design"]["mean_before_first_edit"] is None


def test_handoff_eval_is_read_only_and_handles_an_empty_log(tmp_path):
    out = io.StringIO()
    assert _eval().main(["--state", str(tmp_path / "none"), "--projects", str(tmp_path)], out=out) == 0
    assert "no handoff with a bound successor" in out.getvalue() and json.loads(out.getvalue().split("\n", 1)[1]) == {}
    assert not (tmp_path / "none").exists()


def test_untold_compactions_counts_only_automatic_ones_with_no_note_first(tmp_path):
    folder = tmp_path / "-mnt-scripts-Orion-Sapienform-foo"
    folder.mkdir()

    def compact(at, trigger="auto"):
        return {"type": "system", "subtype": "compact_boundary", "timestamp": at, "entrypoint": "cli",
                "compactMetadata": {"trigger": trigger}}

    note = {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": ["[Claude universe handoff] x"]}}
    quoted = {"type": "user", "message": {"content": "[Claude universe handoff] pasted, not a note"}}
    sessions = {
        "told": [note, compact("2026-12-16T02:00:00Z")],
        "untold": [compact("2026-12-15T02:00:00Z"), quoted, compact("2026-12-16T02:00:00Z"), note, compact("2026-12-16T03:00:00Z")],
        "by_hand": [compact("2026-12-16T02:00:00Z", "manual")],
        "headless": [{"type": "user", "entrypoint": "sdk-cli"}, compact("2026-12-16T02:00:00Z")],
    }
    for name, recs in sessions.items():
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
    out = io.StringIO()
    assert _eval().main(["--projects", str(tmp_path), "--compactions-since", "2026-12-16T00:00:00Z"], out=out) == 0
    assert json.loads(out.getvalue()) == {"compactions": 3, "sessions": 2, "untold": 1, "untold_sessions": 1,
                                          "untold_idle_under_limit": 0}


def test_an_untold_compaction_says_if_a_note_could_have_reached_it(tmp_path):
    """Orion review of PR #5720: an idle session under the limit is not a hook that failed to speak."""
    folder = tmp_path / "-mnt-scripts-Orion-Sapienform-foo"
    folder.mkdir()

    def compact(at, tokens):
        return {"type": "system", "subtype": "compact_boundary", "timestamp": at, "entrypoint": "cli",
                "compactMetadata": {"trigger": "auto", "preTokens": tokens}}

    done = {"type": "assistant", "timestamp": "2026-12-16T01:00:00Z",
            "message": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "x"}]}}
    tool = {"type": "user", "timestamp": "2026-12-16T01:00:00Z", "message": {"content": [{"type": "tool_result", "content": "x"}]}}
    sessions = {
        "idle_under": [done, compact("2026-12-16T01:54:00Z", 210_000)],
        "idle_over": [done, compact("2026-12-16T01:54:00Z", 300_000)],
        "over_before": [tool, compact("2026-12-16T01:00:01Z", 367_000), done, compact("2026-12-16T01:54:00Z", 210_000)],
    }
    for name, recs in sessions.items():
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
    out = io.StringIO()
    assert _eval().main(["--projects", str(tmp_path), "--compactions-since", "2026-12-16T00:00:00Z", "--list"], out=out) == 0
    *lines, last = out.getvalue().splitlines()
    got = json.loads(last)
    assert (got["untold"], got["untold_idle_under_limit"]) == (4, 1)
    assert "tokens=210000" in lines[0] and "idle_minutes=54.0 line_before=assistant:end_turn told=False" in lines[0]
    assert any("line_before=user:tool_result" in x and "tokens=367000" in x for x in lines)
