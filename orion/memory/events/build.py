"""Build the events of one conversation, and of a whole test story in time order.

The model call is passed in (``ask``), so tests use recorded answers and the runner uses a leased local
model. Nothing here writes to a database.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Callable, Iterable, Literal, Optional, Sequence

from orion.memory.events import checks, prompt
from orion.memory.events.checks import VOTES, Checked, agree, check_answer, event_id_for, finish
from orion.memory.events.prompt import BuildInput, Candidate, parse_answer, render_prompt
from orion.schemas import memory_event as contracts
from orion.schemas.memory_event import (
    MAX_CANDIDATES,
    EventGraphV1,
    MemoryEventV1,
    StoryConversationV1,
    StoryDetailV1,
    StoryInputV1,
    StoryThingV1,
    StoryTurnV1,
)

# The distiller's temperature for the first answer. The two that must agree with it are asked warmer:
# three near-copies agreeing would prove nothing.
TEMPERATURES = (0.2, 0.7, 0.7)
MAX_TOKENS = 8192
REPO = Path(__file__).resolve().parents[3]
# Here, so that builder_sha covers them: another model, seat or options are another builder.
BUILDER_MODEL = "qwen3.8-flash-next-iq3_s"   # name and quant, as the lane answers: ``model_id`` in config/llm_profiles.yaml
BUILDER_LANE = "agent"                       # gpu1, the only seat the distiller's own route (memory_distill) may use
BUILDER_PROFILE = "qwen38-flash-next-iq3s-strata-1xv100-circe-agent"   # three profiles share the model name, with other defaults
SERVER_COMPOSE = "services/orion-llamacpp-host/docker-compose.atlas-workers.yml"
CALL_OPTIONS = {"response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
MAX_ATTEMPTS = 3                          # per answer, as the live step will have
CANDIDATE_RECENT = timedelta(hours=72)
CANDIDATE_WINDOW = timedelta(days=30)
OUTSIDE_OFFERED = 3                       # events from other stories offered to each chat, in the test only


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
    outside_offered: int = 0   # events from other stories it was shown
    outside_joined: int = 0    # and how many of those it put something of this chat into
    outside_linked: Counter = field(default_factory=Counter)   # other links to them, by relation
    outside_cited: int = 0     # sentences about this chat that rest on a link from, or to, another story
    with_outside: Optional[EventGraphV1] = None   # the graph before those events were taken out, so the scorer can count again
    outside_details: dict[str, list[str]] = field(default_factory=dict)   # each event of another story it was shown -> its details
    outside_link_ids: list[str] = field(default_factory=list)             # and the links it was shown with them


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


def seat_config_sha() -> str:
    """What this repo says the builder's seat runs with: its profile, the server defaults that profile names, and the line
    the server is launched with. It says nothing about the model's weights, the engine's version, or what a running server
    has loaded. The runner compares what the server itself reports."""
    import yaml

    profile = yaml.safe_load((REPO / "config" / "llm_profiles.yaml").read_text(encoding="utf-8"))["profiles"][BUILDER_PROFILE]
    said = {k: v for k, v in profile.items() if k not in ("display_name", "notes")}
    compose = yaml.safe_load((REPO / SERVER_COMPOSE).read_text(encoding="utf-8"))
    [launch] = [line.strip() for line in compose["x-strata-engine"]["command"][0].splitlines() if "--family" in line]
    return hashlib.sha256(json.dumps([said, launch], sort_keys=True).encode("utf-8") + (REPO / profile["strata"]["defaults"]).read_bytes()).hexdigest()


def builder_sha() -> str:
    """The prompt, the model, its server's settings and the code that decides what is kept. The stop rule allows changing
    these once. Other settings are another builder, so a pass does not cover them (Juniper, 2026-12-23)."""
    digest = hashlib.sha256(seat_config_sha().encode("ascii"))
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
    found = []
    for event in graph.events:
        members = sorted(graph.members(event.event_id), key=list(detail).index)
        if not members:
            continue
        chats = {source[m].conversation_id: source[m] for m in members}
        last = max(t.created_at for c in chats.values() for t in c.turns)
        shares = bool(mine & _things(members, detail))
        if now - last <= CANDIDATE_RECENT or (shares and now - last <= CANDIDATE_WINDOW):
            found.append((last, event, members, chats))
    found.sort(key=lambda f: (f[0], f[1].event_id), reverse=True)
    found = found[:MAX_CANDIDATES]
    return _candidates([(event, members, [t for c in chats.values() for t in c.turns]) for _, event, members, chats in found], graph, detail, story.things)


def _things(members: Iterable[str], detail: dict[str, StoryDetailV1]) -> set[str]:
    return {r for m in members for r in detail[m].things}


def _candidates(found: Sequence[tuple[MemoryEventV1, list[str], list[StoryTurnV1]]], graph: EventGraphV1,
                detail: dict[str, StoryDetailV1], things: Sequence[StoryThingV1]) -> tuple[Candidate, ...]:
    """What the builder is shown of these events of one graph."""
    parents = graph.parent_of()
    shown = {e.event_id for e, _, _ in found} | {m for _, ms, _ in found for m in ms} | {t.ref for t in things}
    # A link to something that is not shown cannot be used, and neither can a sentence that rests on it.
    links = [k for k in graph.links if k.relation != "part_of" and {k.from_ref, k.to_ref} <= shown]
    usable = {k.link_id for k in links}
    out = []
    for event, members, turns in found:
        account = [s for s in event.account if set(s.links) <= usable]
        about = {event.event_id, *members}
        cited = {x for s in account for x in s.links}
        out.append(Candidate(
            event=event.model_copy(update={"account": account}), details=tuple(detail[m] for m in members),
            links=tuple(k for k in links if k.link_id in cited or about & {k.from_ref, k.to_ref}),
            turns=tuple(turns), has_parent=event.event_id in parents))
    return tuple(out)


Outside = Sequence[tuple[StoryInputV1, EventGraphV1]]   # other stories, as the same builder built them


def outside_candidates(conversation: StoryConversationV1, story: StoryInputV1, others: Outside, room: int) -> tuple[Candidate, ...]:
    """Events of other stories, which this chat never continues. Live, the builder is offered events of other
    chats too, and has to refuse the wrong ones. Those about someone or somewhere this chat is about come
    first, because they are the easiest to join by mistake."""
    everywhere = {t.ref for t in story.things if t.role in ("juniper", "orion")}
    mine = {r for d in conversation.details for r in d.things} - everywhere
    here = {d.ref for d in story.details}
    found = []
    for other, graph in others:
        detail = {d.ref: d for d in other.details}
        for event in graph.events:
            members = sorted(graph.members(event.event_id), key=list(detail).index)
            if members and not here & set(members):
                order = hashlib.sha256(f"{conversation.conversation_id}|{event.event_id}".encode("utf-8")).hexdigest()
                found.append((not mine & _things(members, detail), order, event, members, other, graph, detail))
    found.sort(key=lambda f: f[:2])
    return tuple(c for _, _, event, members, other, graph, detail in found[:max(0, min(OUTSIDE_OFFERED, room))]
                 for c in _candidates([(event, members, [t for x in other.conversations if {d.ref for d in x.details} & set(members) for t in x.turns])],
                                      graph, detail, story.things))


def set_outside_apart(built: ConversationBuild, conversation: StoryConversationV1, outside: Sequence[Candidate]) -> None:
    """Count what was joined or linked to events of other stories, and take those events out of the graph, so
    that it can be scored against this story alone. What was joined to one stays together, as an event of its own."""
    graph, theirs = built.graph, {c.event.event_id for c in outside}
    foreign = theirs | {d.ref for c in outside for d in c.details}
    shown = {k.link_id for c in outside for k in c.links}
    statement = {d.ref: d.statement for d in conversation.details}
    joined = [e for e in sorted(theirs) if graph.members(e)]
    new_id = {e: event_id_for(conversation.conversation_id, graph.members(e), "outside") for e in joined}
    built.outside_offered, built.outside_joined = len(outside), len(joined)
    built.with_outside, built.outside_link_ids = graph, sorted(shown)
    built.outside_details = {c.event.event_id: [d.ref for d in c.details] for c in outside}
    links = []
    for k in graph.links:
        ends = {end: new_id.get(getattr(k, end), getattr(k, end)) for end in ("from_ref", "to_ref")}
        if k.link_id in shown:
            continue
        if foreign & set(ends.values()):
            built.outside_linked[k.relation] += 1
        else:
            links.append(k.model_copy(update=ends))
    kept = {k.link_id for k in links}
    own = [e for e in graph.events if e.event_id not in theirs]
    # Such a sentence cannot stay without its link, so it is counted here: nobody would see that it was ever written.
    built.outside_cited = sum(not set(s.links) <= kept for e in own for s in e.account)
    events = [e.model_copy(update={"account": [s for s in e.account if set(s.links) <= kept]}) for e in own]
    events += [MemoryEventV1(event_id=new_id[e], title=statement[min(graph.members(e), key=list(statement).index)]) for e in joined]
    built.graph = EventGraphV1(events=events, links=links, not_in_event=graph.not_in_event)


def build_story(story: StoryInputV1, ask: Ask, *, votes: int = VOTES, others: Outside = ()) -> StoryBuild:
    """A story in time order. Each conversation may continue the events built from the earlier ones. ``others`` are
    stories whose events it is offered too, and must not join."""
    graph = EventGraphV1()
    builds = []
    for conversation in story.conversations:
        own = candidates_for(conversation, graph, story)
        outside = outside_candidates(conversation, story, others, MAX_CANDIDATES - len(own))
        built = build_conversation(
            BuildInput(conversation=conversation, things=tuple(story.things), candidates=(*outside, *own)), ask, votes=votes)
        if outside:
            set_outside_apart(built, conversation, outside)
        builds.append(built)
        if built.outcome != "failed":
            graph = merge(graph, built.graph)
    return StoryBuild(story.story_id, graph, builds)


__all__ = ["Ask", "BUILDER_LANE", "BUILDER_PROFILE", "ConversationBuild", "MAX_TOKENS", "Reply", "StoryBuild", "build_conversation", "build_story",
           "builder_sha", "candidates_for", "merge", "prompt_sha", "seat_config_sha"]
