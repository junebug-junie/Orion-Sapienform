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
    MAX_SPANS, AliasesUnavailable, NameAlias, load_aliases, names_a_former, rewrite_detail,
    rewrite_living_former_names, two_name_sentences,
)

logger = logging.getLogger(__name__)

RAN = "ran"
UNAVAILABLE = "unavailable"
# The read worked and found no pairs. Distinct from ran, so an idle guard never reads as a healthy one.
EMPTY = "empty"
# Juniper's own message says a former name: the turn is about the name, so the reply is not rewritten
# (the motor's memory still is). Live 2026-12-03 rename turn: "did he ever turn around for [old name]?"
USER_NAMED_FORMER = "user_named_former"
_DIGEST_FIELDS = ("memory_digest", "continuity_digest", "belief_digest")
_LIST_FIELDS = ("relationship_summary", "identity_summary")


# The most a turn waits for the pairs. A cached read returns at once; a cold read is one small query.
# Past this the turn goes on without them (trace: unavailable); the read keeps running in its thread
# and fills the cache for the next turn.
LOAD_BUDGET_SEC = 1.0


async def load_turn_aliases(budget_sec: float = LOAD_BUDGET_SEC) -> tuple[list[NameAlias], str]:
    """The record pairs for this turn and whether the read worked. Never raises: a failed or slow read
    means no rewrite this turn, and the trace says ``unavailable``."""
    try:
        aliases = await asyncio.wait_for(asyncio.to_thread(load_aliases), timeout=budget_sec)
        if not aliases:
            logger.warning("lived_names_empty: the alias read returned no pairs; the name check is idle")
        return aliases, RAN
    except asyncio.TimeoutError:
        logger.warning("lived_names_load_slow budget_sec=%s", budget_sec)
        return [], UNAVAILABLE
    except AliasesUnavailable:
        return [], UNAVAILABLE
    except Exception:  # noqa: BLE001 -- a name rewrite is never worth a failed turn
        logger.warning("lived_names_load_failed", exc_info=True)
        return [], UNAVAILABLE


def _merge(into: dict[tuple[str, str], list[int]], hits: Sequence[dict[str, Any]]) -> None:
    for h in hits:
        c = into.setdefault((str(h["current"]), str(h["former"])), [0, 0])
        c[0] += int(h["count"])
        c[1] += int(h.get("annotated") or 0)


def _as_hits(counts: dict[tuple[str, str], list[int]]) -> list[dict[str, Any]]:
    return [{"current": c, "former": f, "count": n[0], "annotated": n[1]} for (c, f), n in sorted(counts.items())]


def rewrite_capsule(capsule: Any, aliases: Sequence[NameAlias]) -> tuple[Any, dict[str, Any]]:
    """A grounding capsule with living former names replaced in its digests and core page text.
    Returns (capsule, {"hits": [...], "spans": [{"field", "before", "after"}, ...]}). The spans keep
    what the motor would have read, so the audit can compare (run_artifact.memory_digest keeps what
    cortex-exec sent)."""
    empty: dict[str, Any] = {"hits": [], "spans": []}
    if capsule is None or not aliases:
        return capsule, empty
    counts: dict[tuple[str, str], list[int]] = {}
    spans: list[dict[str, str]] = []
    update: dict[str, Any] = {}
    for name in _DIGEST_FIELDS:
        value = getattr(capsule, name, None)
        if isinstance(value, str) and value:
            r = rewrite_detail(value, aliases)
            if r.hits:
                update[name] = r.text
                _merge(counts, r.hits)
                spans.extend({"field": name, **sp} for sp in r.spans)
    pages = list(getattr(capsule, "core_pages", None) or [])
    new_pages = []
    changed = False
    for page in pages:
        text = getattr(page, "text", None)
        if isinstance(text, str) and text:
            r = rewrite_detail(text, aliases)
            if r.hits:
                page = page.model_copy(update={"text": r.text})
                changed = True
                _merge(counts, r.hits)
                spans.extend({"field": f"core_page:{getattr(page, 'concept_id', '')}", **sp} for sp in r.spans)
        new_pages.append(page)
    if changed:
        update["core_pages"] = new_pages
    # Lists of prose lines the prefix renders (Orion r3 q1): the relationship and identity bullets.
    for name in _LIST_FIELDS:
        items = list(getattr(capsule, name, None) or [])
        new_items, hit = [], False
        for item in items:
            if isinstance(item, str) and item:
                r = rewrite_detail(item, aliases)
                if r.hits:
                    item, hit = r.text, True
                    _merge(counts, r.hits)
                    spans.extend({"field": name, **sp} for sp in r.spans)
            new_items.append(item)
        if hit:
            update[name] = new_items
    # Recalled lived answers (Orion r3 q1): each gist, and the one full answer.
    gists = list(getattr(capsule, "lived_gists", None) or [])
    new_gists, gist_hit = [], False
    for g in gists:
        text = getattr(g, "gist", None)
        if isinstance(text, str) and text:
            r = rewrite_detail(text, aliases)
            if r.hits:
                g, gist_hit = g.model_copy(update={"gist": r.text}), True
                _merge(counts, r.hits)
                spans.extend({"field": f"lived_gist:{getattr(g, 'question_id', '')}", **sp} for sp in r.spans)
        new_gists.append(g)
    if gist_hit:
        update["lived_gists"] = new_gists
    full = getattr(capsule, "lived_full", None)
    full_text = getattr(full, "text", None) if full is not None else None
    if isinstance(full_text, str) and full_text:
        r = rewrite_detail(full_text, aliases)
        if r.hits:
            update["lived_full"] = full.model_copy(update={"text": r.text})
            _merge(counts, r.hits)
            spans.extend({"field": f"lived_full:{getattr(full, 'question_id', '')}", **sp} for sp in r.spans)
    if not update:
        return capsule, empty
    return capsule.model_copy(update=update), {"hits": _as_hits(counts), "spans": spans[:MAX_SPANS]}


def rewrite_request(request: Any, aliases: Sequence[NameAlias]) -> tuple[Any, dict[str, Any]]:
    """The run request with its thought's grounding capsule and its queued curiosity focus question
    rewritten (a copy; the original is kept)."""
    thought = getattr(request, "thought_event", None)
    capsule = getattr(thought, "grounding_capsule", None) if thought is not None else None
    new_capsule, digest = rewrite_capsule(capsule, aliases)
    update: dict[str, Any] = {}
    if digest["hits"]:
        update["thought_event"] = thought.model_copy(update={"grounding_capsule": new_capsule})
    # The queued focus question that seeds a curiosity run (Orion r3 q1: the arriving side).
    focus = getattr(request, "curiosity_focus", None)
    question = getattr(focus, "question", None) if focus is not None else None
    if aliases and isinstance(question, str) and question:
        r = rewrite_detail(question, aliases)
        if r.hits:
            update["curiosity_focus"] = focus.model_copy(update={"question": r.text})
            counts: dict[tuple[str, str], list[int]] = {}
            _merge(counts, list(digest["hits"]))
            _merge(counts, r.hits)
            digest = {"hits": _as_hits(counts),
                      "spans": (list(digest["spans"]) + [{"field": "curiosity_focus", **sp} for sp in r.spans])[:MAX_SPANS]}
    if not update:
        return request, digest
    return request.model_copy(update=update), digest


def rewrite_reply(text: str | None, aliases: Sequence[NameAlias]) -> tuple[str | None, list[dict[str, Any]]]:
    if not text or not aliases:
        return text, []
    return rewrite_living_former_names(text, aliases)


def reply_aliases(aliases: Sequence[NameAlias], user_message: str | None) -> list[NameAlias]:
    """The pairs the reply gate may use this turn: none when the user's own message says a former name."""
    if aliases and names_a_former(user_message or "", aliases):
        return []
    return list(aliases)


def name_check_trace(status: str, aliases: Sequence[NameAlias], *, digest: Any = None,
                     reply_before: str | None = None, reply_aliases_used: Sequence[NameAlias] | None = None,
                     user_named_former: bool = False) -> dict[str, Any]:
    """The run-artifact field (HarnessRunV1.lived_name_check).

    status: ``ran``; ``empty`` (the read worked and found no pairs: the guard is idle, not healthy);
    ``unavailable`` (the read failed or was slow); ``user_named_former`` (her message said a former
    name, so the reply was not rewritten). ``reply_before`` is the reply text before the gate;
    ``reply_spans`` keep its changed sentences as they were. ``left`` counts mentions left as
    written by reason; ``skipped_user_named`` counts the rewrites the user_named_former exemption held
    back. ``two_name_sentences``: sentences that say both names as living (issue #4670)."""
    if status == RAN and not aliases:
        status = EMPTY
    elif status == RAN and user_named_former:
        status = USER_NAMED_FORMER
    used = list(aliases) if reply_aliases_used is None else list(reply_aliases_used)
    detail = rewrite_detail(reply_before or "", used)
    held = rewrite_detail(reply_before or "", aliases) if (user_named_former and aliases) else None
    if isinstance(digest, dict):
        digest_hits, digest_spans = list(digest.get("hits") or []), list(digest.get("spans") or [])
    else:
        digest_hits, digest_spans = list(digest or []), []
    return {
        "status": status,
        "aliases": len(aliases),
        "digest_rewrites": digest_hits,
        "digest_spans": digest_spans,
        "reply_rewrites": detail.hits,
        "reply_spans": detail.spans,
        "left": detail.left,
        # Sentences whose subject is the former name before a being verb ("[old name] is no more"): left
        # as written, counted here so a reader can find them (Orion r2 b).
        "kept_name_subject": detail.left.get("name_subject", 0),
        "skipped_user_named": sum(h["count"] for h in held.hits) if held else 0,
        "two_name_sentences": two_name_sentences(reply_before or "", aliases) if aliases else 0,
        "fired": bool(digest_hits) or bool(detail.hits),
    }
