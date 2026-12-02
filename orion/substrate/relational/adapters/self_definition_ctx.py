"""Self-definition adapter -- graphdb_durable tier.

Orion's own answer to "what am I", written as a `:SelfDefinition` node during
a self-inquiry curiosity run and mirrored by Hub into `self_concept_history`
(`concept_id="self:definition"`, `produced_by="curiosity_self_inquiry"`;
see orion/curiosity/self_inquiry.py). The felt-state reader's
`orion_self_definition` lane (orion/substrate/felt_state_reader.py) hydrates
the latest row into ctx; this adapter turns it into one
``StateSnapshotNodeV1`` anchored to ``orion`` so
``chat_stance.py:_project_identity_from_beliefs`` can put Orion's own words
into the identity kernel next to the operator-authored card.

Same shape and same rule as ``identity_yaml.py``: one snapshot, no concept
nodes, source is ctx and never disk. Tier 2 rather than 1 because it is
Orion-authored and revisable, not operator config -- the authored card still
wins a collision, but nothing here collides with it: the snapshot has its own
node_id and its own ``snapshot_source``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from orion.core.schemas.cognitive_substrate import (
    StateSnapshotNodeV1,
    SubstrateGraphRecordV1,
    SubstrateProvenanceV1,
    SubstrateSignalBundleV1,
)

from orion.substrate.adapters._common import make_temporal

CTX_KEY = "orion_self_definition"
# The prefix of the ONE line Orion's own definition contributes to
# `orion_identity_summary`. Shared here (not in chat_stance) because the
# identity_yaml adapter must strip it: that adapter reads the ctx list and
# persists it as the operator-authored snapshot, and the prepend now happens
# before that read on every path. Review finding on PR #2169.
SELF_DEFINITION_MARKER = "In my own words"


def strip_self_definition_lines(lines) -> list[str]:
    """Drop the marker line(s) so an authored list stays authored."""
    return [str(line) for line in (lines or []) if not str(line).startswith(SELF_DEFINITION_MARKER)]


# Pinned lived answers ride on the same key, one line each. The marker starts
# with SELF_DEFINITION_MARKER on purpose: the identity_yaml adapter's strip
# keeps them out of the authored snapshot too.
LIVED_MARKER_PREFIX = "In my own words (lived /"
# Total characters all lived lines may take in the prompt. 7 pinned answers
# live (seed YAML, 2026-12-02), each fitted by Orion to ~1150-1200 chars, so
# whole answers would need ~8.7k. 5600 gives each ~800 (about 2/3 of an
# answer, cut at a sentence end) for ~1.4k tokens on a motor prompt whose
# median is ~31k chars. The old 800 total fit one answer (issue #4119).
LIVED_ANSWERS_CHAR_BUDGET = 5600
# Below this many characters of answer per line, drop the last pinned
# answers instead of showing every one as a stub.
LIVED_ANSWER_MIN_CHARS = 240


def _lived_slug(question_id: str) -> str:
    return question_id.split(".", 1)[1] if "." in question_id else question_id


def _lived_stamp(answer: dict) -> str:
    """", v13, 2026-11-29" from the row's version and date, like the self-definition's
    stamp, so a changed answer reads as changed. Empty when the row carries neither."""
    parts: list[str] = []
    version = answer.get("version")
    if isinstance(version, int) and not isinstance(version, bool):
        parts.append(f"v{version}")
    created = str(answer.get("created_at") or "")[:10]
    if len(created) == 10 and created[4] == "-" and created[7] == "-":
        parts.append(created)
    return "".join(f", {p}" for p in parts)


def lived_answer_lines(
    answers,
    budget: int = LIVED_ANSWERS_CHAR_BUDGET,
    min_chars: int = LIVED_ANSWER_MIN_CHARS,
) -> list[str]:
    """One prompt line per lived answer, in the order given, sharing ``budget``.

    The felt-state reader returns answers in seed-YAML pinned order, so that
    order is kept. Each answer gets a fair share: short answers take only what
    they need and the rest is split among the longer ones. An answer over its
    share is cut at a sentence end (``fit_to_budget``) and marked with "…".
    If the share would leave fewer than ``min_chars`` of answer per line, the
    last answers in order are left out."""
    from orion.text_fit import fit_to_budget
    from orion.curiosity.self_question_pool import is_voice_question

    min_chars = max(1, int(min_chars))

    items: list[tuple[str, str]] = []
    for answer in answers or []:
        if not isinstance(answer, dict):
            continue
        # Second guard for the voice note, which renders whole in WHO YOU ARE. The reader is not
        # the only source of this list: a caller that sets ctx["orion_lived_answers"] itself makes
        # apply_lived_self_to_ctx skip the reader, and model replay renders stored
        # brief.lived_answers. Neither is filtered by the pinned set, so the guard lives here too.
        if is_voice_question(str(answer.get("question_id") or "")):
            continue
        content = str(answer.get("content") or "").strip().replace("\n", " ")
        if not content:
            continue
        slug = _lived_slug(str(answer.get("question_id") or ""))
        items.append((f"{LIVED_MARKER_PREFIX} {slug}{_lived_stamp(answer)}): ", content))
    while items and budget // len(items) - max(len(p) for p, _ in items) < min_chars:
        items.pop()
    if not items:
        return []
    # Water-fill: the smallest needs are met in full first.
    needs = [len(p) + len(c) for p, c in items]
    alloc = [0] * len(items)
    remaining = budget
    for k, idx in enumerate(sorted(range(len(items)), key=needs.__getitem__)):
        alloc[idx] = min(needs[idx], remaining // (len(items) - k))
        remaining -= alloc[idx]
    lines: list[str] = []
    for (prefix, content), room in zip(items, alloc):
        text = fit_to_budget(content, room - len(prefix))
        if text:
            lines.append(prefix + text)
    return lines


SNAPSHOT_SOURCE = "self_definition"
NODE_ID = "sub-self-definition-orion"
_TIER_RANK = 2  # graphdb_durable


def _provenance() -> SubstrateProvenanceV1:
    return SubstrateProvenanceV1(
        authority="local_inferred",
        source_kind="self_concept_history.self_definition",
        source_channel="self_definition_ctx.adapter",
        producer="self_definition_ctx_adapter",
        tier_rank=_TIER_RANK,
    )


def _parse_created_at(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def map_self_definition_ctx_to_substrate(ctx: dict[str, Any]) -> SubstrateGraphRecordV1 | None:
    """``ctx["orion_self_definition"]`` -> one snapshot node, or None.

    The ctx value is the felt-state lane's payload: a dict with ``content``,
    ``version``, ``evidence_refs``, ``entry_id`` and ``created_at``. Empty
    content is None (nothing this turn), not an empty snapshot -- a blank
    self-definition must not displace the authored card's lines.
    """
    ctx = ctx if isinstance(ctx, dict) else {}
    raw = ctx.get(CTX_KEY)
    if not isinstance(raw, dict):
        return None
    content = str(raw.get("content") or "").strip()
    if not content:
        return None
    evidence = [str(v).strip() for v in (raw.get("evidence_refs") or []) if str(v).strip()]
    try:
        version = int(raw.get("version") or 1)
    except (TypeError, ValueError):
        version = 1
    observed_at = _parse_created_at(raw.get("created_at")) or datetime.now(timezone.utc)

    snapshot = StateSnapshotNodeV1(
        node_id=NODE_ID,
        anchor_scope="orion",
        temporal=make_temporal(observed_at=observed_at),
        provenance=_provenance(),
        signals=SubstrateSignalBundleV1(confidence=0.8, salience=0.8),
        snapshot_source=SNAPSHOT_SOURCE,
        dimensions={"identity_weight": 0.8, "evidence_count": float(len(evidence))},
        metadata={
            "content": content,
            "version": version,
            "evidence_refs": evidence,
            "entry_id": str(raw.get("entry_id") or ""),
            "created_at": observed_at.isoformat(),
        },
        promotion_state="canonical",
    )
    return SubstrateGraphRecordV1(anchor_scope="orion", nodes=[snapshot])
