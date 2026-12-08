"""Current names on a unified turn (cognition-walls Epic 1b, generation side).

Orion spoke a dog's former name as its living name in 4 of 20 replies on 2026-12-03, unprompted
(docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md). The records
already say the two names are one (``orion/memory/episode/name_aliases.py``). This module applies
that map at two places in the governor, in order:

1. Before the motor: the memory the motor reads (``memory_digest``, ``continuity_digest``,
   ``belief_digest``, core page text on the grounding capsule) has each living former name
   replaced by the current name, so PCR and the pages do not hand the motor a stale name.
2. Before the reply leaves (``bus_listener._gate_claims``, the gate every reader-facing text
   passes): the same rewrite on the draft preview, the finalize input and the final text.

Rewrite, not repair. Repair is another call to the same flash model that produced the slip, may
slip again, and costs a GPU lease. The rewrite is exact: the records say the referent is the same,
so the current name is true wherever the former one was spoken as living. It writes the current
name alone, not "current (formerly former)": a rename can be a person's, and the reply must not
repeat a name nobody asked for. A past-tense or quoted mention is left alone.

The trace is ``HarnessRunV1.lived_name_check`` (``harness_turn_trace.run_artifact``):
status, how many pairs were read, and the names rewritten in the memory and in the reply.
Names only, from the records; never reply text.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Sequence

from orion.memory.episode.name_aliases import (
    AliasesUnavailable, NameAlias, load_aliases, names_a_former, rewrite_living_former_names, two_name_sentences,
)

logger = logging.getLogger(__name__)

RAN = "ran"
UNAVAILABLE = "unavailable"
# Juniper's own message says a former name: the turn is about the name, so the reply is not rewritten
# (the motor's memory still is). Live 2026-12-03 rename turn: "did he ever turn around for Arturo?"
USER_NAMED_FORMER = "user_named_former"
_DIGEST_FIELDS = ("memory_digest", "continuity_digest", "belief_digest")


# The most a turn waits for the pairs. A cached read returns at once; a cold read is one small query.
# Past this the turn goes on without them (trace: unavailable); the read keeps running in its thread
# and fills the cache for the next turn.
LOAD_BUDGET_SEC = 1.0


async def load_turn_aliases(budget_sec: float = LOAD_BUDGET_SEC) -> tuple[list[NameAlias], str]:
    """The record pairs for this turn and whether the read worked. Never raises: a failed or slow read
    means no rewrite this turn, and the trace says ``unavailable``."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(load_aliases), timeout=budget_sec), RAN
    except asyncio.TimeoutError:
        logger.warning("lived_names_load_slow budget_sec=%s", budget_sec)
        return [], UNAVAILABLE
    except AliasesUnavailable:
        return [], UNAVAILABLE
    except Exception:  # noqa: BLE001 -- a name rewrite is never worth a failed turn
        logger.warning("lived_names_load_failed", exc_info=True)
        return [], UNAVAILABLE


def _merge(into: dict[tuple[str, str], int], hits: Sequence[dict[str, Any]]) -> None:
    for h in hits:
        key = (str(h["current"]), str(h["former"]))
        into[key] = into.get(key, 0) + int(h["count"])


def _as_hits(counts: dict[tuple[str, str], int]) -> list[dict[str, Any]]:
    return [{"current": c, "former": f, "count": n} for (c, f), n in sorted(counts.items())]


def rewrite_capsule(capsule: Any, aliases: Sequence[NameAlias]) -> tuple[Any, list[dict[str, Any]]]:
    """A grounding capsule with living former names replaced in its digests and core page text."""
    if capsule is None or not aliases:
        return capsule, []
    counts: dict[tuple[str, str], int] = {}
    update: dict[str, Any] = {}
    for name in _DIGEST_FIELDS:
        value = getattr(capsule, name, None)
        if isinstance(value, str) and value:
            new, hits = rewrite_living_former_names(value, aliases)
            if hits:
                update[name] = new
                _merge(counts, hits)
    pages = list(getattr(capsule, "core_pages", None) or [])
    new_pages = []
    changed = False
    for page in pages:
        text = getattr(page, "text", None)
        if isinstance(text, str) and text:
            new, hits = rewrite_living_former_names(text, aliases)
            if hits:
                page = page.model_copy(update={"text": new})
                changed = True
                _merge(counts, hits)
        new_pages.append(page)
    if changed:
        update["core_pages"] = new_pages
    if not update:
        return capsule, []
    return capsule.model_copy(update=update), _as_hits(counts)


def rewrite_request(request: Any, aliases: Sequence[NameAlias]) -> tuple[Any, list[dict[str, Any]]]:
    """The run request with its thought's grounding capsule rewritten (a copy; the original is kept)."""
    thought = getattr(request, "thought_event", None)
    capsule = getattr(thought, "grounding_capsule", None) if thought is not None else None
    new_capsule, hits = rewrite_capsule(capsule, aliases)
    if not hits:
        return request, []
    new_thought = thought.model_copy(update={"grounding_capsule": new_capsule})
    return request.model_copy(update={"thought_event": new_thought}), hits


def rewrite_reply(text: str | None, aliases: Sequence[NameAlias]) -> tuple[str | None, list[dict[str, Any]]]:
    if not text or not aliases:
        return text, []
    return rewrite_living_former_names(text, aliases)


def reply_aliases(aliases: Sequence[NameAlias], user_message: str | None) -> list[NameAlias]:
    """The pairs the reply gate may use this turn: none when the user's own message says a former name."""
    if aliases and names_a_former(user_message or "", aliases):
        return []
    return list(aliases)


def name_check_trace(status: str, aliases: Sequence[NameAlias], *, digest: Sequence[dict[str, Any]] = (),
                     reply: Sequence[dict[str, Any]] = (), reply_text: str | None = None,
                     user_named_former: bool = False) -> dict[str, Any]:
    """The run-artifact field. ``fired`` is True when any name was rewritten, in the memory or the reply.
    ``two_name_sentences``: final-reply sentences that still say the current and a former name side by
    side as living (left as written; counted so the slip is queryable)."""
    return {
        "status": USER_NAMED_FORMER if (status == RAN and user_named_former) else status,
        "aliases": len(aliases),
        "digest_rewrites": list(digest),
        "reply_rewrites": list(reply),
        "two_name_sentences": two_name_sentences(reply_text or "", aliases) if aliases else 0,
        "fired": bool(digest) or bool(reply),
    }
