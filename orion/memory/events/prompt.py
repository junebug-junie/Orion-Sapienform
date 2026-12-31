"""What the event builder is shown, and how its answer is read.

The builder sees one conversation, the details already written from it, up to eight earlier events,
and the people and places it may link to. It is given short labels (t1, d1, p1, e1) and never a real
id, so an id it was not shown cannot be answered. This module takes a ``BuildInput``, which is made of
``Story*V1`` parts only: a corrected graph has no way in.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from orion.memory.episode.distill import template_prompt_version
from orion.memory.episode.validate import DEFAULT_TZ, EpisodeTurn
from orion.schemas.memory_event import (
    MAX_ACCOUNT_SENTENCES,
    MAX_CANDIDATES,
    AnswerEventV1,
    AnswerLinkV1,
    EventAnswerV1,
    EventLinkV1,
    MemoryEventV1,
    StoryConversationV1,
    StoryDetailV1,
    StoryThingV1,
    StoryTurnV1,
)

PROMPT_PATH = Path(__file__).resolve().parents[2] / "cognition" / "prompts" / "memory_event_build.j2"


def prompt_version() -> str:
    return template_prompt_version(PROMPT_PATH)


@dataclass(frozen=True)
class Candidate:
    """An event built earlier that this conversation might continue. ``links`` holds only links whose
    ends are all shown."""

    event: MemoryEventV1
    details: tuple[StoryDetailV1, ...]
    links: tuple[EventLinkV1, ...] = ()
    turns: tuple[StoryTurnV1, ...] = ()   # the chats it came from. For the name check only, never shown
    has_parent: bool = False


@dataclass(frozen=True)
class BuildInput:
    conversation: StoryConversationV1
    things: tuple[StoryThingV1, ...]
    candidates: tuple[Candidate, ...] = ()
    tz_name: str = DEFAULT_TZ
    turns: tuple[EpisodeTurn, ...] = field(init=False)
    labels: dict[str, str] = field(init=False)   # label shown to the model -> real id

    def __post_init__(self) -> None:
        if len(self.candidates) > MAX_CANDIDATES:
            raise ValueError(f"at most {MAX_CANDIDATES} earlier events")
        turns = tuple(
            EpisodeTurn(label=f"t{i}", correlation_id=t.turn_id, prompt=t.prompt, response=t.response,
                        created_at=t.created_at, is_command=t.is_command)
            for i, t in enumerate(sorted(self.conversation.turns, key=lambda t: t.created_at), start=1))
        labels: dict[str, str] = {}
        labels.update({f"d{i}": d.ref for i, d in enumerate(self.conversation.details, start=1)})
        labels.update({f"p{i}": t.ref for i, t in enumerate(self.things, start=1)})
        labels.update({f"e{i}": c.event.event_id for i, c in enumerate(self.candidates, start=1)})
        # A detail of a small event is also a detail of the larger one. It keeps one label.
        old_details = dict.fromkeys(d.ref for c in self.candidates for d in c.details)
        labels.update({f"o{i}": ref for i, ref in enumerate(old_details, start=1)})
        old_links = dict.fromkeys(link.link_id for c in self.candidates for link in c.links)
        labels.update({f"x{i}": link_id for i, link_id in enumerate(old_links, start=1)})
        object.__setattr__(self, "turns", turns)
        object.__setattr__(self, "labels", labels)

    @property
    def juniper(self) -> StoryThingV1:
        return next(t for t in self.things if t.role == "juniper")

    def label_of(self) -> dict[str, str]:
        return {ref: label for label, ref in self.labels.items()}


def render_prompt(inp: BuildInput) -> str:
    from jinja2 import Environment, StrictUndefined

    tz = ZoneInfo(inp.tz_name)
    label = inp.label_of()

    def local(dt: datetime | None) -> str:
        return dt.astimezone(tz).strftime("%A %Y-%m-%d %H:%M") if dt else "unknown time"

    env = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True)
    return env.from_string(PROMPT_PATH.read_text(encoding="utf-8")).render(
        timezone=inp.tz_name,
        max_sentences=MAX_ACCOUNT_SENTENCES,
        things=[{"label": label[t.ref], "name": t.name, "kind": t.kind, "pronouns": t.pronouns} for t in inp.things],
        candidates=[{
            "label": label[c.event.event_id],
            "title": c.event.title,
            "account": [{"text": s.text, "cites": [label[r] for r in s.cites if r in label],
                         "links": [label[x] for x in s.links if x in label]} for s in c.event.account],
            "details": [{"label": label[d.ref], "statement": d.statement} for d in c.details],
            "links": [{"label": label[k.link_id], "from": label[k.from_ref], "relation": k.relation,
                       "to": label[k.to_ref], "basis": k.basis} for k in c.links],
        } for c in inp.candidates],
        turns=[{"label": t.label, "local_time": local(t.created_at), "is_command": t.is_command,
                "prompt": t.prompt, "response": t.response} for t in inp.turns],
        details=[{"label": label[d.ref], "statement": d.statement} for d in inp.conversation.details],
    )


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_answer(text: str) -> EventAnswerV1:
    """The model's text -> its answer. ValueError when there is no JSON object to read: that is a failed
    attempt, never "no events". One malformed event or link is dropped and counted, not the whole answer."""
    raw = _FENCE.sub("", str(text or "").strip()).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("event_answer_no_json")
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"event_answer_bad_json:{exc.msg}") from exc

    malformed = 0

    def keep(items: Any, model: Any) -> list[Any]:
        nonlocal malformed
        out = []
        for item in items if isinstance(items, list) else []:
            try:
                out.append(model.model_validate(item))
            except ValidationError:
                malformed += 1
        return out

    none = data.get("not_in_event")
    answer = EventAnswerV1(events=keep(data.get("events"), AnswerEventV1), links=keep(data.get("links"), AnswerLinkV1),
                           not_in_event=[str(x) for x in none] if isinstance(none, list) else [])
    answer.malformed = malformed
    return answer
