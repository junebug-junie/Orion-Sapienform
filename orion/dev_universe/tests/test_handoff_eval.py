"""The handoff eval: kind, prompts, context share, and the successor's prompts before its first edit."""

from __future__ import annotations

import io
import json
from datetime import datetime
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
    assert _eval().main(["--state", str(tmp_path / "state"), "--projects", str(tmp_path),
                         "--compactions-since", "2026-12-16T00:00:00Z"], out=out) == 0
    got = json.loads(out.getvalue())
    assert {k: got[k] for k in ("compactions", "sessions", "untold", "untold_sessions")} == {
        "compactions": 3, "sessions": 2, "untold": 1, "untold_sessions": 1}


def _compactions(tmp_path, sessions, handoffs=(), limit="160_000"):
    """Write transcripts (each session started in a checkout with this limit), run the eval, return (lines, summary)."""
    home = tmp_path / "Orion-Sapienform-foo"
    (home / "orion/dev_universe/control").mkdir(parents=True)
    if limit:
        (home / "orion/dev_universe/control/budget.py").write_text(f"X = 1\nCONTEXT_LIMIT_TOKENS = {limit}\n")
    folder = tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform-foo"
    folder.mkdir(parents=True)
    for name, recs in sessions.items():
        recs = [{"type": "mode", "cwd": str(home)}, *recs]
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
    log = EventLog(tmp_path / "state")
    for sid, at in handoffs:
        log.append("handoff", actor=f"session:{sid}", authority_class="coordinate", from_session=sid,
                   at=datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp())
    out = io.StringIO()
    assert _eval().main(["--state", str(tmp_path / "state"), "--projects", str(tmp_path / "projects"),
                         "--compactions-since", "2026-12-16T00:00:00Z", "--list"], out=out) == 0
    *lines, last = out.getvalue().splitlines()
    return lines, json.loads(last)


def _compact(at, tokens=None):
    meta = {"trigger": "auto", **({"preTokens": tokens} if tokens else {})}
    return {"type": "system", "subtype": "compact_boundary", "timestamp": at, "entrypoint": "cli", "compactMetadata": meta}


def _note(reason):
    return {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [f"[Claude universe handoff] ({reason})"]}}


T1, T54 = "2026-12-16T01:00:00Z", "2026-12-16T01:54:00Z"
DONE = {"type": "assistant", "timestamp": T1, "message": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "x"}]}}
CALL = {"type": "assistant", "timestamp": T1, "message": {"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "Bash"}]}}


def test_missed_idle_counts_only_a_lost_handoff_that_no_note_could_reach(tmp_path):
    """Orion review of PR #5720."""
    lines, got = _compactions(tmp_path, {
        "missed": [DONE, _compact(T54, 210_000)],
        "gone": [DONE, _compact(T54, 210_000)],  # it had handed off: nothing lost
        "over": [DONE, _compact(T54, 300_000)],  # past the limit: the hook should have spoken
        "build": [CALL, _compact(T54, 210_000)],  # a long silent tool run is work
        "typed": [_note("prompt 7 of a build budget of 7"), DONE, _compact(T54, 210_000)],
    }, handoffs=[("gone", "2026-12-16T01:30:00Z")], limit="250_000")
    assert (got["untold"], got["missed_idle"], got["missed_idle_unknown"]) == (4, 1, 0)
    assert (got["told_by_prompts_only"], got["told_by_context"]) == (1, 0)
    assert all("limit=250000" in x for x in lines)
    assert any("busy minutes=54.0 line_before=assistant:tool_use" in x for x in lines)


def test_a_compaction_is_judged_by_its_own_checkouts_limit(tmp_path):
    _, got = _compactions(tmp_path, {"old": [DONE, _compact(T54, 210_000)]}, limit="160_000")
    assert (got["untold"], got["missed_idle"]) == (1, 0)


def test_what_cannot_be_judged_is_counted_not_dropped(tmp_path):
    _, got = _compactions(tmp_path, {"a": [DONE, _compact(T54, 210_000)], "b": [DONE, _compact(T54)],
                                     "c": [_compact(T54, 210_000)]}, limit=None)
    assert (got["missed_idle"], got["missed_idle_unknown"], got["no_tokens"], got["state_unknown"]) == (0, 2, 1, 1)


def test_a_told_session_that_compacts_while_working_ran_out_of_room(tmp_path):
    note = _note("context at 251,000 tokens, limit 250,000")
    _, got = _compactions(tmp_path, {"ran_out": [note, CALL, _compact("2026-12-16T01:00:02Z", 367_000)],
                                     "handed": [note, CALL, _compact("2026-12-16T01:00:02Z", 367_000)]},
                          handoffs=[("handed", T1)], limit="250_000")
    assert (got["told_by_context"], got["told_but_ran_out"], got["untold"]) == (2, 1, 0)
