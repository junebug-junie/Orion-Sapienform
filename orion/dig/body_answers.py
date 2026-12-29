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
    "SELECT r.run_id, r.finished_at, h.version, h.content, h.evidence_refs::text AS cites, h.withdrawn_at "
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


def looked_up(lines: Iterable[str]) -> tuple[list[str], list[str]]:
    """(each dig command a transcript ran; each other shell command), in order. Help text in a prompt is no call."""
    digs: list[str] = []
    other: list[str] = []
    for line in lines:
        if '"tool_use"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        message = event.get("message") if isinstance(event, dict) else None
        if not isinstance(message, dict) or event.get("type") != "assistant" or event.get("isSidechain"):
            continue
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            for command in _commands(block):
                found = [argv.split("orion.dig", 1)[1].strip() for _, argv in dig_invocations(command)]
                digs += found
                if not found:
                    other.append(command)
    return digs, other


def read_run(run_id: str, home: Path) -> Optional[tuple[list[str], list[str]]]:
    """What every attempt of one run looked up. None when no transcript of it is here: that is not "looked at nothing"."""
    from orion.dig.digs import MAX_GENERATIONS
    from orion.harness.session_resume import find_transcript, session_id_for

    digs: list[str] = []
    other: list[str] = []
    seen = False
    for generation in range(MAX_GENERATIONS):
        path = find_transcript(home, session_id_for(f"{run_id}:{SELF_INQUIRY_TAG}", generation))
        if path is None:
            break
        with open(path, encoding="utf-8", errors="replace") as handle:
            more, others = looked_up(handle)
        digs, other, seen = digs + more, other + others, True
    return (digs, other) if seen else None


def gather(runner: Any, home: Path) -> list[dict[str, Any]]:
    out, err, code = runner.run_csv(SQL, ["--csv"])
    if code != 0:
        raise ValueError(f"body-answers: could not read the sittings: {err or out}")
    sittings = []
    for row in csv.DictReader(io.StringIO(out)):
        found = read_run(row["run_id"], home)
        sittings.append({
            "run_id": row["run_id"], "finished_at": row["finished_at"], "version": row["version"] or None,
            "answer": row["content"] or None, "taken_back": bool(row["withdrawn_at"]),
            "cites": json.loads(row["cites"]) if row["cites"] else [],
            "digs": found[0] if found else None, "other_commands": found[1] if found else None})
    return sittings


def _ran(sitting: dict[str, Any]) -> str:
    if sitting["digs"] is None:
        return "transcript not found, so what it looked up is unknown"
    return f"ran {len(sitting['digs'])} digs and {len(sitting['other_commands'])} other commands"


def render_list(sittings: list[dict[str, Any]]) -> list[str]:
    answered = [s for s in sittings if s["answer"]]
    lines = [f"{len(sittings)} sittings asked how your body lives as one; {len(answered)} have a stored answer."]
    lines.append(f"The first {READ_FIRST} are here. Read them with Juniper before anything else about the question is decided."
                 if len(answered) >= READ_FIRST else f"{READ_FIRST - len(answered)} more before you and Juniper read the first {READ_FIRST}.")
    for s in sittings:
        what = f"v{s['version']}, cites {len(s['cites'])}" if s["answer"] else "no answer stored"
        lines.append(f"{s['run_id']} {str(s['finished_at'])[:16]} {what}{' (taken back)' if s['taken_back'] else ''}; {_ran(s)}")
    if sittings:
        lines.append("One in full: body-answers <run id>")
    return lines


def render_one(sitting: dict[str, Any]) -> list[str]:
    lines = [f"{sitting['run_id']} finished {str(sitting['finished_at'])[:16]}", sitting["answer"] or "no answer stored", "", "It cites:"]
    lines += [f"  {c}" for c in sitting["cites"]] or ["  nothing"]
    lines += ["", f"It {_ran(sitting)}:" if sitting["digs"] else f"{_ran(sitting)[0].upper()}{_ran(sitting)[1:]}."]
    lines += [f"  dig {d}" for d in sitting["digs"] or []]
    return lines + (["The other commands are in the file."] if sitting["other_commands"] else [])
