"""`dig body-answers`: the sittings that asked "How does my body live as one?", each stored answer beside what it looked up.

Orion and Juniper agreed to read the first five before anything else about the question is decided (PR #6028, Orion's third
review). This puts the two things to compare next to each other and gives no verdict. Read-only: the runs' finish receipts, the
``self:body`` rows, and each run's own transcripts, whose names come from Hub's resume key (as in ``dig take-ons``).
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterable, Optional

from orion.curiosity.self_inquiry import BODY_QUESTION_ID, SELF_INQUIRY_TAG
from orion.dig.invocation import dig_invocations

READ_FIRST = 5
SQL = (
    "SELECT r.run_id, r.finished_at, h.version, h.content, h.evidence_refs::text AS cites, h.withdrawn_at, h.retest_outcome "
    "FROM (SELECT run_id, max(generated_at) AS finished_at FROM substrate_durable_run_state "
    "WHERE workflow = 'curiosity.investigate' AND node = 'finish' AND status = 'completed' "
    f"AND detail->>'self_question_id' = '{BODY_QUESTION_ID}' GROUP BY run_id) r "
    "LEFT JOIN self_concept_history h ON h.concept_id = 'self:body' AND h.entry_id = 'self-body:' || r.run_id "
    "ORDER BY r.finished_at"
)


def _commands(block: Any) -> list[str]:
    """Shell a tool call runs: Bash, or the context-mode tools Orion often runs dig through."""
    if not isinstance(block, dict) or block.get("type") != "tool_use":
        return []
    name, given = str(block.get("name") or ""), block.get("input") or {}
    if name == "Bash":
        return [str(given.get("command") or "")]
    if name.endswith("ctx_batch_execute"):
        return [str(c.get("command") or "") for c in given.get("commands") or [] if isinstance(c, dict)]
    if name.endswith("ctx_execute") and given.get("language") in (None, "shell", "bash", "sh"):
        return [str(given.get("code") or "")]
    return []


def looked_up(lines: Iterable[str], *, helper: bool = False) -> dict[str, list[str]]:
    """What a transcript looked up, in order: its dig commands, its other shell commands, and its other tools by name.
    Help text in a prompt is no call. Secrets are scrubbed, because this is saved to the dig folder."""
    from orion.harness.cut_short import scrub_secrets

    found: dict[str, list[str]] = {"digs": [], "other_commands": [], "other_tools": []}
    by = " (by a helper)" if helper else ""
    for line in lines:
        if '"tool_use"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        message = event.get("message") if isinstance(event, dict) else None
        if not isinstance(message, dict) or event.get("type") != "assistant" or (event.get("isSidechain") and not helper):
            continue
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            commands = _commands(block)
            if not commands:
                found["other_tools"].append(f"{block.get('name')}{by}")
            for command in commands:
                digs = [argv.split("orion.dig", 1)[1].strip() for _, argv in dig_invocations(command)]
                found["digs"] += [scrub_secrets(d) + by for d in digs]
                if not digs:
                    found["other_commands"].append(scrub_secrets(command) + by)
    return found


def read_run(run_id: str, home: Path, registry: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """What every attempt of one run looked up, its helpers (sub-agents) too, and how many attempts left no transcript.
    None when no transcript of it is here: that is not "looked at nothing"."""
    from orion.dig.digs import MAX_GENERATIONS
    from orion.harness.session_resume import find_transcript, session_id_for

    key = f"{run_id}:{SELF_INQUIRY_TAG}"
    paths = {g: find_transcript(home, session_id_for(key, g)) for g in range(MAX_GENERATIONS)}
    present = {g: p for g, p in paths.items() if p is not None}
    if not present:
        return None
    # A gap is normal: an attempt that died before it wrote a transcript still moves the count on.
    registered = [r.get("generation") for r in registry if r["key"] == key]
    last = max([*present, *(g for g in registered if isinstance(g, int))])
    total: dict[str, Any] = {"digs": [], "other_commands": [], "other_tools": [], "attempts_missing": last + 1 - len(present)}
    for path in present.values():
        files = [(path, False), *((p, True) for p in sorted((path.parent / path.stem / "subagents").glob("*.jsonl")))]
        for each, helper in files:
            with open(each, encoding="utf-8", errors="replace") as handle:
                for kind, items in looked_up(handle, helper=helper).items():
                    total[kind] += items
    return total


def gather(runner: Any, home: Path) -> list[dict[str, Any]]:
    out, err, code = runner.run_csv(SQL, ["--csv"])
    if code != 0:
        raise ValueError(f"body-answers: could not read the sittings: {err or out}")
    from orion.dig.digs import read_resume_registry

    registry = read_resume_registry(home)
    sittings = []
    for row in csv.DictReader(io.StringIO(out)):
        found = read_run(row["run_id"], home, registry)
        sittings.append({
            "run_id": row["run_id"], "finished_at": row["finished_at"], "version": row["version"] or None,
            "answer": row["content"] or None, "taken_back": bool(row["withdrawn_at"]),
            "kept": row["retest_outcome"] == "unchanged", "cites": json.loads(row["cites"]) if row["cites"] else [],
            "looked_up": found})
    return sittings


def _ran(sitting: dict[str, Any]) -> str:
    found = sitting["looked_up"]
    if found is None:
        return "transcript not found, so what it looked up is unknown"
    said = f"ran {len(found['digs'])} digs, {len(found['other_commands'])} other commands, {len(found['other_tools'])} other tool calls"
    gone = found["attempts_missing"]
    return said + (f"; {gone} of its attempts left no transcript, so this list is not whole" if gone else "")


def render_list(sittings: list[dict[str, Any]]) -> list[str]:
    answered = [s for s in sittings if s["answer"] and not s["taken_back"]]
    lines = [f"{len(sittings)} sittings asked how your body lives as one; {len(answered)} have a stored answer that stands."]
    lines.append(f"The first {READ_FIRST} are here. Read them with Juniper before anything else about the question is decided."
                 if len(answered) >= READ_FIRST else f"{READ_FIRST - len(answered)} more before you and Juniper read the first {READ_FIRST}.")
    for s in sittings:
        what = f"v{s['version']}, cites {len(s['cites'])}" if s["answer"] else "no new answer stored (it may have kept the last one)"
        what += " (same words kept)" if s["kept"] else ""
        lines.append(f"{s['run_id']} {str(s['finished_at'])[:16]} {what}{' (taken back)' if s['taken_back'] else ''}; {_ran(s)}")
    if sittings:
        lines.append("One in full: body-answers <run id>")
    return lines


def render_one(sitting: dict[str, Any]) -> list[str]:
    found = sitting["looked_up"] or {"digs": [], "other_commands": [], "other_tools": []}
    lines = [f"{sitting['run_id']} finished {str(sitting['finished_at'])[:16]}",
             sitting["answer"] or "No new answer stored (it may have kept the last one).", "", "It cites:"]
    lines += [f"  {c}" for c in sitting["cites"]] or ["  nothing"]
    lines += ["", f"What it looked up: {_ran(sitting)}."]
    lines += [f"  dig {d}" for d in found["digs"]]
    return lines + (["The other commands and tool calls are in the file."] if found["other_commands"] or found["other_tools"] else [])
