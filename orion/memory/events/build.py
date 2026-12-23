"""Build the events of one conversation, and of a whole test story in time order.

The model call is passed in (``ask``), so tests use recorded answers and the runner uses a leased local
model. Nothing here writes to a database.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Callable, Literal, Optional

from orion.memory.events import checks, prompt
from orion.memory.events.checks import VOTES, Checked, agree, check_answer, finish
from orion.memory.events.prompt import BuildInput, Candidate, parse_answer, render_prompt
from orion.schemas import memory_event as contracts
from orion.schemas.memory_event import (
    MAX_CANDIDATES,
    EventGraphV1,
    StoryConversationV1,
    StoryInputV1,
)

# The distiller's temperature for the first answer. The two that must agree with it are asked warmer:
# three near-copies agreeing would prove nothing.
TEMPERATURES = (0.2, 0.7, 0.7)
MAX_TOKENS = 8192
# Here, so that builder_sha covers them: another model, seat or options are another builder.
BUILDER_MODEL = "qwen3.8-flash-next-iq3_s"   # name and quant, as the lane answers: ``model_id`` in config/llm_profiles.yaml
BUILDER_LANE = "agent"                       # gpu1, the only seat the distiller's own route (memory_distill) may use
BUILDER_PROFILE = "qwen38-flash-next-iq3s-strata-1xv100-circe-agent"   # three profiles share the model name, with other defaults
CALL_OPTIONS = {"response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
MAX_ATTEMPTS = 3                          # per answer, as the live step will have
CANDIDATE_RECENT = timedelta(hours=72)
CANDIDATE_WINDOW = timedelta(days=30)


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    prompt_tokens: int = 0     # as the server counted them, 0 when it did not say
    answer_tokens: int = 0


# ask(prompt, temperature) -> Reply. A ValueError it raises is an answer nobody could read, and counts as a
# failed attempt. Any other error is a broken run, not an answer, and passes through.
Ask = Callable[[str, float], Reply]
Outcome = Literal["built", "none", "failed"]


@dataclass
class ConversationBuild:
    conversation_id: str
    outcome: Outcome
    graph: EventGraphV1
    dropped: Counter = field(default_factory=Counter)
    raw: list[str] = field(default_factory=list)       # every answer, private
    models: list[str] = field(default_factory=list)
    longest_prompt: int = 0    # tokens
    longest_answer: int = 0    # tokens, of the answers that were not cut


@dataclass
class StoryBuild:
    story_id: str
    graph: EventGraphV1
    conversations: list[ConversationBuild]

    @property
    def failed(self) -> bool:
        return any(c.outcome == "failed" for c in self.conversations)

    @property
    def dropped(self) -> Counter:
        return sum((c.dropped for c in self.conversations), Counter())


def builder_sha() -> str:
    """The prompt, the model and the code that decides what is kept. The stop rule allows changing these once."""
    digest = hashlib.sha256()
    for path in (prompt.PROMPT_PATH, *(Path(m.__file__) for m in (prompt, checks, contracts)), Path(__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prompt_sha() -> str:
    return hashlib.sha256(prompt.PROMPT_PATH.read_bytes()).hexdigest()


def build_conversation(inp: BuildInput, ask: Ask, *, votes: int = VOTES) -> ConversationBuild:
    """One conversation -> its events. ``votes=1`` skips the agreement step and is for drafts only, where
    Juniper is the check."""
    out = ConversationBuild(inp.conversation.conversation_id, "failed", EventGraphV1())
    text = render_prompt(inp)

    def answer(temperature: float) -> Optional[Checked]:
        for _ in range(MAX_ATTEMPTS):
            try:
                reply = ask(text, temperature)
                out.raw.append(reply.text)
                out.models.append(reply.model)
                out.longest_prompt = max(out.longest_prompt, reply.prompt_tokens)
                out.longest_answer = max(out.longest_answer, reply.answer_tokens)
                return check_answer(parse_answer(reply.text), inp)
            except (ValueError, OverflowError, RecursionError) as exc:   # a date or a nesting no code can hold is a bad answer too
                if getattr(exc, "model", None):   # a cut answer has no text to keep, but someone gave it
                    out.models.append(exc.model)
                out.longest_prompt = max(out.longest_prompt, getattr(exc, "prompt_tokens", 0))
                # The first line only: the rest of a contract's error can quote the answer, and this is printed.
                out.dropped[f"unreadable:{str(exc).partition(chr(10))[0].partition(':')[0]}"] += 1
        return None

    first = answer(TEMPERATURES[0])
    if first is None:
        return out
    if votes > 1:
        others: list[Checked] = []
        if first.is_risky():
            for temperature in TEMPERATURES[1:votes]:
                other = answer(temperature)
                if other is None:
                    return out
                others.append(other)
        first = agree(first, others, inp)
    out.graph = finish(first, inp)
    out.dropped += first.dropped
    out.outcome = "built" if out.graph.event_of() else "none"
    return out


def merge(graph: EventGraphV1, new: EventGraphV1) -> EventGraphV1:
    """The story so far, with one more conversation in it. A continued event takes its new version."""
    return EventGraphV1(
        events=list({**{e.event_id: e for e in graph.events}, **{e.event_id: e for e in new.events}}.values()),
        links=list({**{k.link_id: k for k in graph.links}, **{k.link_id: k for k in new.links}}.values()),
        not_in_event=[*graph.not_in_event, *new.not_in_event])


def candidates_for(conversation: StoryConversationV1, graph: EventGraphV1, story: StoryInputV1) -> tuple[Candidate, ...]:
    """Earlier events this conversation might continue (spec section 3, step 2): active in the last 72
    hours, or in the last 30 days and about someone or somewhere this conversation is about too. Juniper
    and Orion are in everything, so they do not count."""
    everywhere = {t.ref for t in story.things if t.role in ("juniper", "orion")}
    detail = {d.ref: d for d in story.details}
    source = {d.ref: c for c in story.conversations for d in c.details}
    now = conversation.started_at
    mine = {r for d in conversation.details for r in d.things} - everywhere
    parents = graph.parent_of()
    found = []
    for event in graph.events:
        members = sorted(graph.members(event.event_id), key=list(detail).index)
        if not members:
            continue
        chats = {source[m].conversation_id: source[m] for m in members}
        last = max(t.created_at for c in chats.values() for t in c.turns)
        shares = bool(mine & ({r for m in members for r in detail[m].things} - everywhere))
        if now - last <= CANDIDATE_RECENT or (shares and now - last <= CANDIDATE_WINDOW):
            found.append((last, event, members, chats))
    found.sort(key=lambda f: (f[0], f[1].event_id), reverse=True)
    found = found[:MAX_CANDIDATES]
    shown = ({e.event_id for _, e, _, _ in found} | {m for _, _, ms, _ in found for m in ms} | {t.ref for t in story.things})
    # A link to something that is not shown cannot be used, and neither can a sentence that rests on it.
    links = [k for k in graph.links if k.relation != "part_of" and {k.from_ref, k.to_ref} <= shown]
    usable = {k.link_id for k in links}
    out = []
    for _, event, members, chats in found:
        account = [s for s in event.account if set(s.links) <= usable]
        about = {event.event_id, *members}
        cited = {x for s in account for x in s.links}
        out.append(Candidate(
            event=event.model_copy(update={"account": account}), details=tuple(detail[m] for m in members),
            links=tuple(k for k in links if k.link_id in cited or about & {k.from_ref, k.to_ref}),
            turns=tuple(t for c in chats.values() for t in c.turns), has_parent=event.event_id in parents))
    return tuple(out)


def build_story(story: StoryInputV1, ask: Ask, *, votes: int = VOTES) -> StoryBuild:
    """A story in time order. Each conversation may continue the events built from the earlier ones."""
    graph = EventGraphV1()
    builds = []
    for conversation in story.conversations:
        built = build_conversation(
            BuildInput(conversation=conversation, things=tuple(story.things),
                       candidates=candidates_for(conversation, graph, story)), ask, votes=votes)
        builds.append(built)
        if built.outcome != "failed":
            graph = merge(graph, built.graph)
    return StoryBuild(story.story_id, graph, builds)


__all__ = ["Ask", "BUILDER_LANE", "BUILDER_PROFILE", "ConversationBuild", "MAX_TOKENS", "Reply", "StoryBuild", "build_conversation", "build_story",
           "builder_sha", "candidates_for", "merge", "prompt_sha"]
