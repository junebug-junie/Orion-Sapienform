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


# Until PR #4138's successor (lived gists, 2026-12-02 spec), pinned lived answers rode on
# `orion_identity_summary` as lines starting with this marker. Nothing writes them there now;
# `apply_lived_self_to_ctx` still strips any such line, so an old cached list cannot linger.
LIVED_MARKER_PREFIX = "In my own words (lived /"

# The lived block in WHO YOU ARE and in the stance prompt (spec
# docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 5).
LIVED_GISTS_HEADER = "What I found when I asked myself (pinned lived questions; my own short versions):"
LIVED_FULL_HEADER = "In full, because this turn touches it"
# A full answer that code cut at a sentence to fit never sits under a header that promises "in full".
LIVED_FULL_CUT_HEADER = "Cut at a sentence to fit, because this turn touches it"
# Near-tie: winner and runner-up within NEAR_TIE_MARGIN (Orion's PR #4348 round 2, Q1).
LIVED_FULL_NEAR_TIE_HEADER = "Closest of several, because this turn touches it"
NEAR_TIE_MARGIN = 0.02
# Line note for a code-cut stand-in (no current short version of Orion's own for that answer).
LIVED_CODE_CUT_NOTE = "no short version of mine yet; my answer, cut by code to fit"


def _lived_slug(question_id: str) -> str:
    return question_id.split(".", 1)[1] if "." in question_id else question_id


def _field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _day(raw: Any) -> str:
    """"2026-11-29" from an ISO timestamp or date, or "" when it is not one."""
    text = str(raw or "")[:10]
    return text if len(text) == 10 and text[4] == "-" and text[7] == "-" else ""


def lived_gists_from_answers(answers) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """The reader's answer dicts -> ``(gists, states)``.

    ``gists``: ``{"question_id", "gist", "written_at"}`` for each answer whose gist is current, in
    the order given (the reader's seed-YAML order). ``written_at`` is the date of the answer the
    gist belongs to. ``states``: question ids whose gist is ``missing``, ``stale`` or ``retired``.
    The voice question is skipped: its answer renders whole as the voice note (#4096). An answer
    with no ``gist_state`` (an old cached reader payload, or a stored eval brief) counts as
    ``missing``; code never makes a gist out of an answer."""
    from orion.curiosity.self_question_pool import is_voice_question

    gists: list[dict[str, Any]] = []
    states: dict[str, list[str]] = {"missing": [], "stale": [], "retired": []}
    for answer in answers or []:
        if not isinstance(answer, dict):
            continue
        qid = str(answer.get("question_id") or "").strip()
        if not qid or is_voice_question(qid):
            continue
        gist = str(answer.get("gist") or "").strip()
        state = str(answer.get("gist_state") or "")
        if state == "current" and gist:
            gists.append({"question_id": qid, "gist": gist, "written_at": answer.get("created_at")})
        elif state in ("stale", "retired"):
            states[state].append(qid)
        else:
            states["missing"].append(qid)
    return gists, states


# Fallback for an answer with no current gist of Orion's own (missing or stale; never retired --
# a retire is Orion's own withdrawal). PR #4138's code cut, which is what reached the prompt before
# gists existed: without it, the day this ships with 0 gist rows every lived line would vanish
# instead of shrinking (Orion's review of PR #4320, round 3, Q2). Same total budget as PR #4138.
LIVED_FALLBACK_CHAR_BUDGET = 5600
LIVED_FALLBACK_MIN_CHARS = 240


def lived_fallback_gists(
    answers,
    question_ids,
    budget: int = LIVED_FALLBACK_CHAR_BUDGET,
    min_chars: int = LIVED_FALLBACK_MIN_CHARS,
) -> list[dict[str, Any]]:
    """Code-cut stand-ins for the answers named in ``question_ids``, in the answers' order.

    Each item is ``{"question_id", "gist", "written_at", "code_cut": True}``. The answers share
    ``budget`` by water-fill (short answers take only what they need); an answer over its share is
    cut at a sentence end and marked "…" (``fit_to_budget``). If a share would fall under
    ``min_chars``, the last answers are left out rather than shown as stubs. The voice question is
    never a stand-in."""
    from orion.curiosity.self_question_pool import is_voice_question
    from orion.text_fit import fit_to_budget

    wanted = {str(q) for q in question_ids or []}
    items: list[tuple[str, str, Any]] = []
    for answer in answers or []:
        if not isinstance(answer, dict):
            continue
        qid = str(answer.get("question_id") or "").strip()
        if qid not in wanted or is_voice_question(qid):
            continue
        content = " ".join(str(answer.get("content") or "").split())
        if content:
            items.append((qid, content, answer.get("created_at")))
    min_chars = max(1, int(min_chars))
    while items and budget // len(items) < min_chars:
        items.pop()
    if not items:
        return []
    needs = [len(c) for _, c, _ in items]
    alloc = [0] * len(items)
    remaining = budget
    for k, idx in enumerate(sorted(range(len(items)), key=needs.__getitem__)):
        alloc[idx] = min(needs[idx], remaining // (len(items) - k))
        remaining -= alloc[idx]
    out: list[dict[str, Any]] = []
    for (qid, content, written), room in zip(items, alloc):
        text = fit_to_budget(content, room)
        if text:
            out.append({"question_id": qid, "gist": text, "written_at": written, "code_cut": True})
    return out


def lived_gist_lines(gists, full: Any = None) -> list[str]:
    """THE lived-block renderer: the WHO YOU ARE prefix, the stance prompt and the model-replay
    eval all call this, so the three cannot drift.

    One line per gist, in the order given, never cut: a gist is Orion's own short version and the
    producer already refused any outside 30-200 characters. Then, when ``full`` is given, the one
    full answer this turn touches. The voice question is skipped in both (its note renders whole,
    #4096). Empty when there is nothing to show. ``gists`` items and ``full`` may be dicts or
    ``LivedGistV1`` / ``LivedFullAnswerV1``."""
    from orion.curiosity.self_question_pool import is_voice_question

    body: list[str] = []
    for item in gists or []:
        qid = str(_field(item, "question_id") or "").strip()
        if not qid or is_voice_question(qid):
            continue
        text = " ".join(str(_field(item, "gist") or "").split())
        if not text:
            continue
        day = _day(_field(item, "written_at"))
        if _field(item, "code_cut"):
            # Not Orion's own short version: code's sentence cut of the answer, said so on the line.
            note = f"{day}, " if day else ""
            body.append(f"- {_lived_slug(qid)} ({note}{LIVED_CODE_CUT_NOTE}): {text}")
        else:
            body.append(f"- {_lived_slug(qid)}{f' ({day})' if day else ''}: {text}")
    lines = [LIVED_GISTS_HEADER, *body] if body else []
    if full is not None:
        qid = str(_field(full, "question_id") or "").strip()
        text = str(_field(full, "text") or "").strip()
        if qid and text and not is_voice_question(qid):
            day = _day(_field(full, "written_at"))
            margin = _field(full, "margin")
            try:
                margin_f = float(margin) if margin is not None else None
            except (TypeError, ValueError):
                margin_f = None
            if _field(full, "full_cut"):
                header = LIVED_FULL_CUT_HEADER
            elif margin_f is not None and margin_f < NEAR_TIE_MARGIN:
                header = LIVED_FULL_NEAR_TIE_HEADER
            else:
                header = LIVED_FULL_HEADER
            bits = [f"lived / {_lived_slug(qid)}"]
            if day:
                bits.append(f"answer of {day}")
            if margin_f is not None:
                bits.append(f"margin {margin_f:.3f}")
            lines.append(f"{header} ({', '.join(bits)}):")
            lines.append(text)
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


def hydrated_definition_stamp(ctx: dict[str, Any] | None) -> dict[str, Any] | None:
    """The entry the turn's ``orion_self_definition`` ctx hydrated, or None.

    Written onto the grounding capsule when the capsule is built. That is the
    hydration, not the moment a later scorer asks which definition is current.
    """
    if not isinstance(ctx, dict):
        return None
    raw = ctx.get(CTX_KEY)
    if not isinstance(raw, dict):
        return None
    entry_id = str(raw.get("entry_id") or "").strip()
    if not entry_id:
        return None
    stamp: dict[str, Any] = {"entry_id": entry_id}
    version = raw.get("version")
    if version is not None and not isinstance(version, bool):
        try:
            stamp["version"] = int(version)
        except (TypeError, ValueError):
            pass
    return stamp


def definition_stamp_from_capsule(capsule: Any) -> tuple[str | None, int | None]:
    """(entry_id, version) the capsule recorded at hydration. Missing is (None, None)."""
    prov = getattr(capsule, "provenance", None)
    stamp = prov.get("self_definition") if isinstance(prov, dict) else None
    if not isinstance(stamp, dict):
        return None, None
    entry_id = str(stamp.get("entry_id") or "").strip() or None
    version = stamp.get("version")
    if isinstance(version, bool) or version is None:
        return entry_id, None
    try:
        return entry_id, int(version)
    except (TypeError, ValueError):
        return entry_id, None


def definition_read_status_from_capsule(capsule: Any) -> tuple[str | None, str | None]:
    """(status, read_error) of this turn's self:definition read, from capsule provenance.

    cortex-exec writes the status only on a degraded read (old | cached_after_read_failure |
    read_failed), so (None, None) means the read was healthy, or the capsule predates it."""
    prov = getattr(capsule, "provenance", None)
    if not isinstance(prov, dict):
        return None, None
    status = str(prov.get("self_definition_status") or "").strip() or None
    error = str(prov.get("self_definition_read_error") or "").strip() or None
    return status, (error if status else None)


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
            **(
                {"status": str(raw["status"])}
                if isinstance(raw.get("status"), str) and raw.get("status")
                else {}
            ),
            **({"is_old": bool(raw["is_old"])} if isinstance(raw.get("is_old"), bool) else {}),
            **(
                {"age_days": float(raw["age_days"])}
                if isinstance(raw.get("age_days"), (int, float)) and not isinstance(raw.get("age_days"), bool)
                else {}
            ),
            **(
                {"last_read_at": str(raw["last_read_at"])}
                if isinstance(raw.get("last_read_at"), str) and raw.get("last_read_at")
                else {}
            ),
            **(
                {"status_note": str(raw["status_note"])}
                if isinstance(raw.get("status_note"), str) and raw.get("status_note")
                else {}
            ),
        },
        promotion_state="canonical",
    )
    return SubstrateGraphRecordV1(anchor_scope="orion", nodes=[snapshot])


def lived_block_report(capsule: Any, prompt: str) -> dict[str, Any]:
    """What the governor's compiled motor prompt actually holds of the lived block, next to what
    cortex-exec sent (``capsule.provenance["lived"]``, a plain dict that survives an old schema).

    ``skew`` is True when cortex-exec sent gists (or a full answer) and the compiled prompt has no
    block (or no full answer): an image in the chain dropped them. Counts and flags only, no text.
    Stored on the governor's own run record (``harness_turn_trace.run_artifact.lived_block``)."""
    lived = {}
    if capsule is not None:
        prov = getattr(capsule, "provenance", None)
        if isinstance(prov, dict) and isinstance(prov.get("lived"), dict):
            lived = prov["lived"]
    sent_ids = [str(q) for q in (lived.get("gists") or []) if str(q).strip()]
    sent_gists = len(sent_ids)
    full_meta = lived.get("full")
    sent_full = bool(full_meta)
    # Read only from the WHO YOU ARE line on, and match whole lines, never a substring anywhere:
    # the header words can come back inside recalled or pasted text later in the prompt (PR #4326
    # Orion round 2, Q3). A copy of the block placed inside WHO YOU ARE itself (for example quoted
    # in a core page) can still not be told apart from the real one.
    lines = (prompt or "").splitlines()
    try:
        start = lines.index("WHO YOU ARE")
    except ValueError:
        start = len(lines)
    region = lines[start:]
    rendered: set[str] = set()
    block = False
    for i, line in enumerate(region):
        if line != LIVED_GISTS_HEADER:
            continue
        block = True
        for follow in region[i + 1:]:
            if not follow.startswith("- "):
                break
            slug = follow[2:].split(":", 1)[0].split(" (", 1)[0]
            rendered.add(slug)
        break
    rendered_gists = sum(1 for q in sent_ids if _lived_slug(q) in rendered)
    full_cut = any(line.startswith(f"{LIVED_FULL_CUT_HEADER} (lived / ") for line in region)
    full = full_cut or any(line.startswith(f"{LIVED_FULL_HEADER} (lived / ") for line in region)
    # Only a turn that read positions reports them. The lines carry Orion's words, so only whether they arrived is said.
    read = lived.get("positions")
    want = list(getattr(capsule, "positions", None) or [])
    positions = {"positions_in_prompt": bool(want) and all(line in region for line in want)} if isinstance(read, dict) else {}
    sent_positions = bool(positions) and bool(read.get("shown") or read.get("read_error"))
    return {
        **positions,
        "sent_gists": sent_gists,
        "capsule_gists": len(getattr(capsule, "lived_gists", None) or []) if capsule is not None else 0,
        "block_in_prompt": block,
        "rendered_gists": rendered_gists,
        "sent_full": sent_full,
        "full_in_prompt": full,
        "full_cut_in_prompt": full_cut,
        # Fewer rendered than sent is skew too: seven sent, three shown is not healthy.
        "skew": (rendered_gists < sent_gists) or (sent_full and not full)
        or (sent_positions and not positions["positions_in_prompt"]),
    }
