"""Episode distiller plumbing shared by the durable graph and the offline eval.

Load an episode's turns (full text), render ``memory_episode_distill.j2``, parse the model's JSON.
No judgment about what to remember lives here; that is the distiller's job, and
``orion.memory.episode.validate`` checks what it returns.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.memory.episode.validate import DEFAULT_TZ, EpisodeTurn
from orion.schemas.carried import carried_of, part_id, part_label, quoted_lines
from orion.schemas.memory_episode import EpisodeDistillationV1
from orion.schemas.said import CALLSYNE_PLATFORM, SPEAKER_ORION, SPEAKER_UNKNOWN, room_got_it_sql

PROMPT_PATH = Path(__file__).resolve().parents[2] / "cognition" / "prompts" / "memory_episode_distill.j2"
# The template states its own version in its first line. Templates from before the marker existed
# (v1/v2) have none; v2 is the last of those.
_VERSION_MARKER = re.compile(r"\{#-?\s*prompt_version:\s*(\S+?)\s*-?#\}")
UNMARKED_TEMPLATE_VERSION = "memory_episode_distill.v2"


def template_prompt_version(path: Path | None = None) -> str:
    """The version of the template that ``render_prompt`` renders (default: the current PROMPT_PATH).

    The durable graph stamps THIS on the run, not the brief's ``prompt_version``: the brief is built
    by memory-consolidation and can come from a different image than the one rendering the prompt.
    """
    head = (path or PROMPT_PATH).read_text(encoding="utf-8")[:300]
    m = _VERSION_MARKER.search(head)
    return m.group(1) if m else UNMARKED_TEMPLATE_VERSION



# A workflow-command turn is identified by the Hub workflow runtime's own reply header
# ("Workflow: Journal Pass", "Workflow 'github_compactor_pass' ..."): a structural marker the
# runtime writes, per the spec's skip rule -- not a judgment of what is memorable.
_WORKFLOW_REPLY = re.compile(r"^\s*Workflow\b")

LOAD_TURNS_SQL = """
SELECT correlation_id, prompt, response, created_at, speaker, speaker_basis, door, client_meta->'carried' AS carried
FROM chat_history_log
WHERE correlation_id = ANY(%s)
ORDER BY created_at ASC
"""


# Asked by itself, and only when a turn of the episode came from a CallSyne room.
ROOM_NOTES_SQL = (f"SELECT c.correlation_id, {room_got_it_sql('c')} AS note FROM chat_history_log c "
                  "WHERE c.correlation_id = ANY(%s)")


def from_a_room(turns: Iterable[EpisodeTurn]) -> list[str]:
    return [t.correlation_id for t in turns if str(t.speaker or "").startswith(f"{CALLSYNE_PLATFORM}:")]


def with_room_notes(turns: Iterable[EpisodeTurn], notes: Mapping[str, str]) -> list[EpisodeTurn]:
    """A reply that never reached its room must not become a memory of having said it there."""
    return [replace(t, room_note=(notes.get(t.correlation_id) or "").strip().removeprefix("(").removesuffix(")")) for t in turns]


def is_workflow_command_reply(response: str | None) -> bool:
    return bool(_WORKFLOW_REPLY.match(str(response or "")))


def _utc(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def turns_from_rows(rows: Iterable[dict[str, Any]]) -> list[EpisodeTurn]:
    """Rows of LOAD_TURNS_SQL -> labelled turns t1..tN in time order. Words Juniper brought with message t3 follow it as
    t3.1, t3.2, one per person: they are never part of her own prompt."""
    ordered = sorted(rows, key=lambda r: (_utc(r.get("created_at")) or datetime.min.replace(tzinfo=timezone.utc)))
    out: list[EpisodeTurn] = []
    for i, r in enumerate(ordered, start=1):
        turn = EpisodeTurn(
            label=f"t{i}",
            correlation_id=str(r["correlation_id"]),
            prompt=str(r.get("prompt") or ""),
            response=str(r.get("response") or ""),
            created_at=_utc(r.get("created_at")),
            is_command=is_workflow_command_reply(r.get("response")),
            speaker=r.get("speaker"), speaker_basis=r.get("speaker_basis"), door=r.get("door"),
        )
        out.append(turn)
        bundle = carried_of(r)
        for part in bundle.parts if bundle else ():
            # Only exact words are that person's. A summary, or words she did not describe, are nobody's for certain.
            who = part.speaker if part.words == "own" else SPEAKER_UNKNOWN
            out.append(EpisodeTurn(
                label=f"{turn.label}.{part.n}", correlation_id=turn.correlation_id, prompt=part.text, response="",
                created_at=turn.created_at, speaker=who, speaker_basis="carrier_said" if who != SPEAKER_UNKNOWN else "none",
                door=turn.door, carried=part_label(part),
                carried_from=part.speaker if part.speaker != SPEAKER_UNKNOWN else part_id(turn.correlation_id, part.n)))
    return out


def turns_to_state(turns: list[EpisodeTurn]) -> list[dict[str, Any]]:
    return [
        {
            "label": t.label,
            "correlation_id": t.correlation_id,
            "prompt": t.prompt,
            "response": t.response,
            "created_at": t.created_at.isoformat() if t.created_at else None,
            "is_command": t.is_command,
            "speaker": t.speaker,
            "speaker_basis": t.speaker_basis,
            "door": t.door,
            **({"carried": t.carried, "carried_from": t.carried_from} if t.carried else {}),
            **({"room_note": t.room_note} if t.room_note else {}),
        }
        for t in turns
    ]


def turns_from_state(items: list[dict[str, Any]]) -> list[EpisodeTurn]:
    return [
        EpisodeTurn(
            label=str(i["label"]),
            correlation_id=str(i["correlation_id"]),
            prompt=str(i.get("prompt") or ""),
            response=str(i.get("response") or ""),
            created_at=_utc(i.get("created_at")),
            is_command=bool(i.get("is_command")),
            speaker=i.get("speaker"), speaker_basis=i.get("speaker_basis"), door=i.get("door"), carried=i.get("carried"),
            carried_from=i.get("carried_from"),
            room_note=str(i.get("room_note") or ""),
        )
        for i in items
    ]


def _speaker_label(turn: EpisodeTurn) -> str:
    who = turn.said_by
    if turn.carried:
        return f"Somebody else, {turn.carried}"
    if who is None:
        return "Juniper"
    if who == SPEAKER_UNKNOWN:
        return "Someone at the car, not known who" if turn.door == "car" else "Someone, not known who"
    return f"Someone who is not Juniper, {who}"


def render_prompt(
    *,
    episode_id: str,
    turns: list[EpisodeTurn],
    candidate_referents: Iterable[str] = (),
    tz_name: str = DEFAULT_TZ,
    whole: Optional[list[EpisodeTurn]] = None,
) -> str:
    """``whole``: the episode, when ``turns`` is one piece of it. Whether she brought words is a fact about the episode: a later
    piece can speak of them too, so it gets the same rules."""
    from jinja2 import Environment, StrictUndefined

    tz = ZoneInfo(tz_name)

    def local(dt: Optional[datetime]) -> str:
        return dt.astimezone(tz).strftime("%Y-%m-%d %H:%M") if dt else "unknown time"

    env = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True)
    template = env.from_string(PROMPT_PATH.read_text(encoding="utf-8"))
    brought = {t.correlation_id for t in whole or turns if t.carried}
    times = [t.created_at for t in turns if t.created_at]
    return template.render(
        episode_id=episode_id,
        timezone=tz_name,
        started_local=local(min(times) if times else None),
        ended_local=local(max(times) if times else None),
        candidate_referents=sorted(set(candidate_referents)),
        turns=[
            {
                "label": t.label,
                "local_time": local(t.created_at),
                "is_command": t.is_command,
                # A prompt nobody spoke (the car's timer) is not shown: the turn reads as Orion speaking first.
                "prompt": "" if t.said_by == SPEAKER_ORION else quoted_lines(t.prompt) if t.carried else t.prompt,
                "speaker_label": _speaker_label(t),
                "carried": bool(t.carried),
                # A reply to such a message can repeat a part word for word, so it is marked the same way.
                "response": quoted_lines(t.response) if t.correlation_id in brought else t.response,
                "room_note": t.room_note,
            }
            for t in turns
        ],
        a_room_missed_it=any(t.room_note for t in turns),
        carried_words=bool(brought),
        somebody_else=any(t.said_by not in (None, SPEAKER_ORION) for t in whole or turns),
    )


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_distillation(text: str) -> EpisodeDistillationV1:
    """The model's answer -> EpisodeDistillationV1. Raises ValueError when no JSON object parses
    (an attempt failure for the durable graph, never an empty success)."""
    raw = str(text or "").strip()
    raw = _FENCE.sub("", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("distill_no_json_object")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"distill_json_invalid:{exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError("distill_json_not_object")
    # Drop individual malformed items rather than the whole answer; the validator logs what is kept.
    memories, questions = [], []
    from orion.schemas.memory_episode import DistilledMemoryV1, DistilledQuestionV1

    for item in data.get("memories") or []:
        try:
            memories.append(DistilledMemoryV1.model_validate(item))
        except Exception:  # noqa: BLE001 -- counted by malformed_item_count
            continue
    for item in data.get("questions") or []:
        try:
            questions.append(DistilledQuestionV1.model_validate(item))
        except Exception:  # noqa: BLE001
            continue
    return EpisodeDistillationV1(memories=memories, questions=questions)


def can_split(turns: list[EpisodeTurn]) -> bool:
    return any(not t.carried for t in turns[1:])


def split_point(turns: list[EpisodeTurn]) -> int:
    """Where to cut a conversation in two: the turn boundary that leaves the halves closest in length.
    Always 1..len-1, so neither half is empty, and never between a message and the words brought with it. ValueError when no
    such boundary is left."""
    if not can_split(turns):
        raise ValueError("cannot_split_one_turn")
    sizes = [len(t.prompt) + len(t.response) for t in turns]
    total, before, best, best_gap = sum(sizes), 0, 0, None
    for i in range(1, len(turns)):
        before += sizes[i - 1]
        if turns[i].carried:
            continue
        gap = abs(total - 2 * before)
        if best_gap is None or gap < best_gap:
            best, best_gap = i, gap
    return best


def merge_answers(texts: list[str]) -> str:
    """The answers for consecutive parts of one conversation as one answer. One answer is returned as it was
    written. The validator still checks every quote and drops a statement two parts both made."""
    if len(texts) == 1:
        return texts[0]
    parts = [parse_distillation(t) for t in texts]
    return EpisodeDistillationV1(memories=[m for p in parts for m in p.memories],
                                 questions=[q for p in parts for q in p.questions]).model_dump_json()


def malformed_item_count(text: str) -> int:
    """How many memory/question items in the raw answer failed the schema (reported, not stored)."""
    try:
        raw = _FENCE.sub("", str(text or "").strip()).strip()
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except Exception:  # noqa: BLE001
        return 0
    from orion.schemas.memory_episode import DistilledMemoryV1, DistilledQuestionV1

    bad = 0
    for model, key in ((DistilledMemoryV1, "memories"), (DistilledQuestionV1, "questions")):
        for item in data.get(key) or []:
            try:
                model.model_validate(item)
            except Exception:  # noqa: BLE001
                bad += 1
    return bad
