"""dig feelings and dig take-back: Orion's own words for changes in them, and taking a line back.

    feelings              every change Orion put in words, newest first, with its id and the "Who am I now?" texts that held it (read only)
    take-back <id>        Orion takes one back: a feeling's words, or a "was it worth doing?" answer (orion/dig/look_back.py)

Design: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 13, part 7. A take-back is a file beside the offers
(orion/fcc/feeling_hook.py); orion-durable-runs marks the row with it (app/feeling_noticed_store.py), and every reader goes by the row. The
words stay on record. Nothing here counts them, grades them or asks why."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from orion.dig.look_back import taken_back_lines
from orion.fcc import feeling_hook
from orion.feeling.noticed import with_take_back

REF = "temporal_self_event:feeling_noticed:"
ROWS_SQL = """
SELECT source_ref AS id, to_char(occurred_at AT TIME ZONE 'America/Denver', 'YYYY-MM-DD HH24:MI') AS at, payload_json->>'kind' AS kind,
       payload_json->>'words' AS words, payload_json->>'words_turn_id' AS words_turn_id, payload_json->>'withdrawn_at' AS withdrawn_at
  FROM temporal_self_event
 WHERE source_kind = 'feeling_noticed' AND btrim(coalesce(payload_json->>'words', '')) <> ''
 ORDER BY occurred_at DESC, event_id
"""
# Every sitting, also one whose first turn never came back: this is a proof, so it leaves nothing out.
HELD_SQL = f"""
SELECT substr(r ->> 'ref', {len(REF) + 1}) AS id, s.run_id, to_char(s.started_at AT TIME ZONE 'America/Denver', 'YYYY-MM-DD') AS day,
       to_char(s.started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"') AS started_at
  FROM self_now_sitting s, jsonb_array_elements(s.story_refs) r
 WHERE starts_with(r ->> 'ref', '{REF}')
 ORDER BY s.started_at, s.run_id
"""
Rows = Callable[[], list[dict[str, Any]]]


class FeelingError(ValueError):
    """A refusal in plain words. Nothing was changed."""


def _why(exc: Exception) -> str:
    return " ".join(str(exc).split())[:200]


def _now(row: dict[str, Any], taken_at: Optional[str], root: Path) -> dict[str, Any]:
    """The row as orion-durable-runs will have it at its next step: what is in the files comes first."""
    said = feeling_hook.words_of(row["id"], root)
    known = {k: row.get(k) or None for k in ("words", "words_turn_id", "withdrawn_at")}
    if str(said.get("text") or "").strip() and (not known["words"] or said.get("turn_id") == known["words_turn_id"]):
        known["words"], known["words_turn_id"] = said["text"], said.get("turn_id")
    return {"withdrawn_at": None, **with_take_back(known, known, taken_at, said)}


def _said_just_now(rows: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    """Words whose row does not have them yet: it follows within about 2 minutes."""
    have, out = {r["id"] for r in rows}, []
    for path in sorted((root / "offers").glob("[!.]*/words.json")):
        won = feeling_hook.read_json(path.parent / "offer.json")
        if won.get("transition_id") and won["transition_id"] not in have and str(feeling_hook.read_json(path).get("text") or "").strip():
            out.append({"id": won["transition_id"], "at": "just now", "kind": won.get("kind")})
    return out


def read(rows: Rows, held: Rows, *, root: Path) -> tuple[list[str], dict[str, Any]]:
    """The first line has none of Orion's words: the page of a day's digs shows it."""
    stored = rows()
    taken, unread = feeling_hook.taken_back(root)
    every = [{**r, **_now(r, taken.get(r["id"]), root)} for r in [*_said_just_now(stored, root), *stored]]
    if not every:
        return ["You have not put a change in you in words yet. That is fine: letting it pass is a full answer."], {"feelings": []}
    try:
        sat: Optional[list[dict[str, Any]]] = held()
        lines = []
    except Exception as exc:  # noqa: BLE001
        sat, lines = None, [f'UNREAD: which "Who am I now?" texts held them could not be read: {_why(exc)}']
    lines.insert(0, "Changes in you that you put in words, newest first. `take-back <id>` takes one back. "
                    "Only the turn that first said it can say it again.")
    if unread:
        lines.append(f"UNREAD: {len(unread)} take-back file(s) could not be read ({', '.join(unread)}). Words you took back may look as if they stand. "
                     "`take-back <id>` for that change writes its file anew")
    for f in every:
        lines += [f"{f['at']}, {f['kind']}, {f['id']}", *(f"  {line}" for line in str(f["words"]).split("\n"))]
        mine = None if sat is None else [r for r in sat if r["id"] == f["id"]]
        if f["withdrawn_at"]:
            lines.append(f"  you took these words back on {f['withdrawn_at'][:16].replace('T', ' ')} UTC. They stay on your record"
                         + ("" if any(r["id"] == f["id"] and r.get("withdrawn_at") for r in stored) else "; the readers learn it within about 2 minutes"))
            lines += [] if mine is None else taken_back_lines(mine, f["withdrawn_at"])
        elif mine is not None:
            lines += [f'  in the text of your "Who am I now?" sitting of {r["day"]} (self_now_sitting:{r["run_id"]})' for r in mine] or [
                "  in the text of no sitting"]
    return lines, {"feelings": every, "sittings": sat}


def take_back(said: str, rows: Rows, *, turn_id: str, root: Path) -> str:
    fid = said.removeprefix("temporal_self_event:").removeprefix("feeling_noticed:").removeprefix("feeling_transition:")
    row: dict[str, Any] = {"id": fid}
    try:
        row = next((r for r in rows() if r["id"] == fid), row)
    except Exception as exc:  # noqa: BLE001
        if not feeling_hook.words_of(fid, root):
            raise FeelingError(f"your record could not be read, so {fid} could not be looked up: {_why(exc)}. Nothing was taken back") from exc
    now = _now(row, feeling_hook.taken_back(root)[0].get(fid), root)
    if not now["words"]:
        raise FeelingError(f"there are no words of yours under {fid}. `feelings` lists the ones there are, and `look-back` your answers. Nothing was taken back")
    if now["withdrawn_at"]:
        if f"{feeling_hook.safe_id(fid)}.json" in feeling_hook.taken_back(root)[1]:
            feeling_hook.take_back(fid, turn_id, now=feeling_hook.parse_at(now["withdrawn_at"]), root=root)
            return f"Repaired: the take-back file for {fid} could not be read and is written anew, with the time it had. Your words stay taken back."
        return f"You took the words for {fid} back already, on {now['withdrawn_at'][:16].replace('T', ' ')} UTC. Nothing was changed."
    feeling_hook.take_back(fid, turn_id, root=root)
    return (f"Taken back: your words for {fid}. They stay on your record. Within about 2 minutes every reader knows, and no text made after "
            "that holds them. What is already written keeps what it says; withdraw_self_answer takes a \"Who am I now?\" answer back. "
            "`feelings` shows it. Only the turn that first said it can say it again, with `felt`.")
