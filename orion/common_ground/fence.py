"""The fence: a turn for anybody but Juniper starts empty, and a producer gets in only when the list names this listener.

Juniper's own turns never come here (``is_fenced``). Every drop is counted under the producer's name in one log line per gate,
so a thin answer can be explained: ``docker logs <service> 2>&1 | grep listener_fence``.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from orion.common_ground.producers import FULL_CONTEXT_DOORS, MECHANICS, PRODUCER_OF_SLOT
from orion.schemas.carried import is_carried_line
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.listener import ListenerV1, is_fenced
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1, ThoughtEventV1

logger = logging.getLogger("orion.common_ground.fence")

# Where Hub sends a run request for a fenced turn. An orion-harness-governor from before the fence does not listen here, so such a turn
# can never reach one that would give it tools: Hub finds nobody there and ends the turn. Part of the contract, not a setting.
FENCED_RUN_REQUEST_CHANNEL = "orion:harness:run:request:fenced"


class NobodyRunsFencedTurns(Exception):
    """No orion-harness-governor listens on FENCED_RUN_REQUEST_CHANNEL. The message says why."""


# Doors where the speaker hears the answer. At "hub" the answer goes to Juniper's page, also when the words are somebody else's.
_ANSWERED_THERE = frozenset({"car", "game", "town", "reddit"})

# Every id one person's words may be stored under. The person model fills it in; without it, only the id itself.
StoredIds = Callable[[str], Iterable[str]]


def turn_listener(
    listener: Optional[ListenerV1], *, utterance_origin: Optional[str], door: Optional[str] = None, fence_on: bool,
) -> Optional[ListenerV1]:
    """The listener to fence this turn for, or None for a turn that loads everything. Hub decides it once; the other services
    fence whatever arrives with a listener.

    A caller that gives neither a listener nor Juniper's or Orion's own origin does not know who is there: ``unknown``."""
    if not fence_on or door in FULL_CONTEXT_DOORS:
        return None
    if listener is None:
        return None if utterance_origin in ("juniper", "orion") else ListenerV1(kind="unknown")
    return listener if is_fenced(listener) else None


def listener_words(listener: ListenerV1) -> str:
    """Who the prompts say is there. No id in it."""
    return {"juniper": "Juniper", "someone": "someone you know (not Juniper)", "several": "several people",
            "unknown": "someone you do not know", "public": "anyone who reads it"}[listener.kind]


def _empty(value: Any) -> Any:
    for kind, empty in ((str, ""), (Mapping, {}), ((list, tuple), []), (bool, False)):
        if isinstance(value, kind):
            return empty
    return None


class Fence:
    """One gate of one fenced turn."""

    def __init__(self, listener: ListenerV1, gate: str, correlation_id: Any) -> None:
        self.listener, self.gate, self.correlation_id = listener, gate, str(correlation_id or "-")
        self.dropped: Counter[str] = Counter()

    def moved_to(self, listener: ListenerV1) -> "Fence":
        """The same gate, once it is known who is there. What was left out so far stays counted."""
        out = Fence(listener, self.gate, self.correlation_id)
        out.dropped = self.dropped
        return out

    def allows(self, slot: str) -> bool:
        producer = PRODUCER_OF_SLOT.get(slot)
        return slot in MECHANICS or (producer is not None and self.listener.kind in producer.listeners)

    def drop(self, slot: str) -> None:
        producer = PRODUCER_OF_SLOT.get(slot)
        self.dropped[producer.name if producer else f"unlisted:{slot}"] += 1

    def keep(self, slot: str, value: Any, empty: Any = None) -> Any:
        """``value`` when the list lets it in, else ``empty``. Something empty is not counted as a drop."""
        if self.allows(slot):
            return value
        if value:
            self.drop(slot)
        return empty

    def mapping(self, space: str, values: Mapping[str, Any]) -> dict[str, Any]:
        """Every key kept, a dropped one emptied: the templates still find the name."""
        return {k: self.keep(f"{space}:{k}", v, _empty(v)) for k, v in values.items()}

    def log(self) -> None:
        logger.info("listener_fence corr=%s gate=%s listener=%s dropped=%s", self.correlation_id, self.gate, self.listener.kind,
                    ",".join(f"{name}:{n}" for name, n in sorted(self.dropped.items())) or "none")


def _fence_model(fence: Fence, space: str, model: Any, replace: Mapping[str, Any]) -> Any:
    update: dict[str, Any] = {}
    for name, field in type(model).model_fields.items():
        slot = f"{space}:{name}"
        if fence.allows(slot):
            continue
        value = getattr(model, name)
        empty = replace[name] if name in replace else field.get_default(call_default_factory=True)
        if value and value != empty:
            fence.drop(slot)
        update[name] = empty
    return model.model_copy(update=update)


def fence_thought(fence: Fence, thought: ThoughtEventV1) -> ThoughtEventV1:
    return _fence_model(fence, "thought", thought, {"strain_refs": []})


def fence_stance_request(request: StanceReactRequestV1, listener: ListenerV1, *, gate: str) -> StanceReactRequestV1:
    fence = Fence(listener, gate, request.correlation_id)
    out = _fence_model(fence, "stance_request", request, {
        "repair_bundle": None,
        "association": HubAssociationBundleV1(
            correlation_id=request.correlation_id, broadcast=None, broadcast_stale=True, read_source="hub_sql_fallback")})
    inputs = {k: v for k, v in fence.mapping("stance_inputs", request.stance_inputs or {}).items() if v}
    fence.log()
    return out.model_copy(update={"stance_inputs": inputs, "listener": listener})


def fence_run_request(request: HarnessRunRequestV1, listener: ListenerV1, *, gate: str) -> HarnessRunRequestV1:
    fence = Fence(listener, gate, request.correlation_id)
    out = _fence_model(fence, "run_request", request, {"permissions": ContextExecPermissionV1(
        read_memory=False, read_graph=False, read_recall=False, read_repo=False, read_runtime_logs=False, read_redis_traces=False)})
    # A history line with words that Juniper brought has a role of its own. It sits in a slot somebody else may have, so it is looked for.
    theirs = [t for t in out.recent_turns if not is_carried_line(t)]
    for _ in range(len(out.recent_turns) - len(theirs)):
        fence.drop("stance_inputs:words_juniper_brought")
    out = out.model_copy(update={"thought_event": fence_thought(fence, request.thought_event), "listener": listener, "recent_turns": theirs})
    fence.log()
    return out


def fence_context(context: Mapping[str, Any], listener: ListenerV1, *, space: str, correlation_id: Any) -> dict[str, Any]:
    """A prompt context (``stance``, ``finalize`` or ``quick``), with who is there added for the template."""
    fence = Fence(listener, space, correlation_id)
    out = fence.mapping(space, context)
    fence.log()
    return {**out, "listener_words": listener_words(listener)}


def fence_exec_ctx(ctx: dict[str, Any]) -> bool:
    """orion-cortex-exec, before it builds anything for a plan. True when this plan is for a fenced turn: then there is no brain
    context, no recall and no grounding capsule. In place, because the rest of the plan reads ``ctx``."""
    raw = ctx.get("listener")
    if raw is None:
        return False
    listener = ListenerV1.model_validate(raw)
    if not is_fenced(listener):
        return False
    fence = Fence(listener, "exec", ctx.get("correlation_id"))
    for slot in [s for s in PRODUCER_OF_SLOT if s.startswith("stance:")]:
        key = slot.partition(":")[2]
        if key in ctx and not fence.allows(slot):
            if ctx.pop(key):
                fence.drop(slot)
    ctx["skip_brain_reply_context"] = True
    ctx["recall"] = {"enabled": False}
    ctx["listener_applied"] = listener.kind    # goes back with the result: an older cortex-exec does not say it
    fence.log()
    return True


def fenced_cortex_client(client: Callable[[Any], Awaitable[Any]], listener: ListenerV1) -> Callable[[Any], Awaitable[Any]]:
    """Every model call of the finalize chain goes through here, so a judge, a re-check or a repair cannot read past the fence."""
    async def call(plan_request: Any) -> Any:
        context = fence_context(plan_request.context or {}, listener, space="finalize", correlation_id=plan_request.args.request_id)
        return await client(plan_request.model_copy(update={"context": {**context, "listener": listener.model_dump(mode="json")}}))
    return call


def their_lines(rows: Sequence[Mapping[str, Any]], listener: ListenerV1, *, stored_ids: Optional[StoredIds] = None,
                limit: int) -> list[TurnWindowMessageV1]:
    """The exchanges the listener was part of, from stored chat rows, oldest first. By the stored speaker id only.

    A row names one speaker and nobody else who was there, so two people listening share no row, and get none. Orion's answer counts
    only when it was given to that person: for words that Juniper brought, it was given to her."""
    if listener.kind != "someone":
        return []
    mine = {listener.people[0], *(stored_ids(listener.people[0]) if stored_ids else ())}
    out: list[TurnWindowMessageV1] = []
    for row in rows:
        if row.get("speaker") not in mine:
            continue
        heard = row.get("door") in _ANSWERED_THERE and row.get("speaker_basis") != "carrier_said"
        for role, words in (("user", row.get("prompt")), ("assistant", row.get("response") if heard else None)):
            if str(words or "").strip():
                out.append(TurnWindowMessageV1(role=role, content=str(words).strip(), at=row.get("created_at")))
    return out[-limit:] if limit > 0 else []


__all__ = ["FENCED_RUN_REQUEST_CHANNEL", "Fence", "NobodyRunsFencedTurns", "StoredIds", "fence_context", "fence_exec_ctx", "fence_run_request", "fence_stance_request", "fence_thought",
           "fenced_cortex_client", "is_fenced", "listener_words", "their_lines", "turn_listener"]
