from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.context_provenance import CONTEXT_PROVENANCE_REGISTRY
from orion.memory.pages.anchor import CTX_KEY_ANCHOR as CORE_PAGE_ANCHOR_CTX_KEY, anchor_page_from_payload
from orion.memory.pages.juniper import CTX_KEY_JUNIPER as CORE_PAGE_JUNIPER_CTX_KEY, core_page_from_payload
from orion.memory.pages.origin import CTX_KEY_ORIGIN as CORE_PAGE_ORIGIN_CTX_KEY
from orion.memory.pages.origin import core_page_from_payload as origin_page_from_payload
from orion.memory.pages.lately import CTX_KEY_LATELY as CORE_PAGE_LATELY_CTX_KEY
from orion.memory.pages.lately import core_page_from_payload as lately_page_from_payload
from orion.personality.voice_mirror import (
    VOICE_NOTE_CTX_KEY,
    VOICE_NOTE_STALE_CTX_KEY,
    voice_note_page_from_payload,
    voice_note_status,
)
from orion.schemas.thought import CorePageV1, GroundingCapsuleV1, LivedFullAnswerV1, LivedGistV1, SelfRecordV1
from orion.self_state.operational import OPERATIONAL_SELF_CTX_KEY, operational_lines, operational_provenance
from orion.self_state.reader import (
    SELF_BODY_CONCEPT_ID,
    SELF_BODY_CTX_KEY,
    SELF_DEFINITION_CTX_KEY,
    SELF_SHOWING_CHAT_CTX_KEY,
    self_record_from_ctx_payload,
)
from orion.curiosity.self_showing import SHOWING_CHAT_CONCEPT_ID
from orion.substrate.relational.adapters.self_definition_ctx import hydrated_definition_stamp
from orion.curiosity.self_question_pool import is_voice_question
from orion.curiosity.wonder_shown import POSITIONS_CTX_KEY
from orion.thought.json_extract import extract_first_json_object_text
from orion.thought.stance_quality import stance_flag_supplied

from .chat_stance import publish_chat_stance_classification
from .lived_relevance import run_lived_relevance
from .pcr_chat_memory import pcr_phase01_complete, run_pcr_phase0_and_1, run_pcr_phase3
from .settings import Settings, settings

logger = logging.getLogger("orion.cortex.grounding_capsule")


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x) for x in value if x]


def _clean(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


class _HarnessSliceBrief:
    """Regime, mode, and the self-model flag from a stance_react slice.

    publish_chat_stance_classification reads these attributes. The full
    ChatStanceBrief is not on this path."""

    def __init__(self, data: Dict[str, Any]) -> None:
        from orion.schemas.thought import coerce_needs_self_model_check

        self.interaction_regime = _clean(data.get("interaction_regime"))
        self.task_mode = _clean(data.get("task_mode"))
        self.needs_self_model_check = coerce_needs_self_model_check(
            data.get("needs_self_model_check")
        )


def stance_slice_brief_from_step_text(text: str) -> Dict[str, Any]:
    """Minimal stance brief parsed from stance_react JSON.

    Feeds run_pcr_phase3's retrieval-intent derivation, which reads
    ctx['chat_stance_brief'], and the classification publish on this same
    hop. interaction_regime rides along with task_mode and conversation_frame
    so the belief log can store what the classifier wrote. Tolerant of
    markdown wrappers and non-JSON.
    """
    import json

    raw = (text or "").strip()
    if not raw:
        return {}
    parsed: Any = None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        blob = extract_first_json_object_text(raw)
        if blob:
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                parsed = None
    if not isinstance(parsed, dict):
        return {}
    sl = parsed.get("stance_harness_slice")
    if not isinstance(sl, dict):
        return {}
    from orion.schemas.thought import coerce_needs_self_model_check, coerce_stance_flag

    return {
        "task_mode": str(sl.get("task_mode") or "").strip(),
        "conversation_frame": str(sl.get("conversation_frame") or "").strip(),
        "interaction_regime": str(sl.get("interaction_regime") or "").strip(),
        "needs_self_model_check": coerce_needs_self_model_check(sl.get("needs_self_model_check")),
        # Epic 3: the chat-path enforce and speech contract read this off the brief.
        "invites_emergence": coerce_stance_flag(sl.get("invites_emergence")),
    }


def _has_content(value: Any) -> bool:
    """True unless the value carries no evidence at all (None, or an empty
    dict/list/tuple/set/str). A key present in ctx only via a fallback like
    ``ctx["biometrics"] = biometrics_result or {}`` degrades to an empty
    container when the live computation didn't run or failed -- classifying
    that as "live_runtime_projection" would be exactly the false-liveness
    claim this registry exists to prevent. Falsy scalars (0, 0.0, False) are
    deliberately NOT excluded here -- e.g. a real eventfulness score of 0.0 is
    a genuine live result, not evidence of absence.
    """
    if value is None:
        return False
    if isinstance(value, (dict, list, tuple, set, str)) and len(value) == 0:
        return False
    return True


def context_provenance_for_ctx(ctx: Dict[str, Any]) -> Dict[str, str]:
    """Map every ctx key present this turn (with actual content) to its
    registered source kind.

    Keys with no registry entry (unclassified, not plumbing-exempt) are
    omitted rather than guessed — see CONTEXT_PROVENANCE_REGISTRY's coverage
    test for the gate that catches new ctx keys shipping unclassified.

    Cached on ctx itself: this and the chat_stance.py provenance hazard both
    scan the full registry against ctx once per turn on the live default
    path (ORION_UNIFIED_GROUNDING_ENABLED=True) -- caching avoids doing that
    scan twice for the same ctx.
    """
    cached = ctx.get("_context_provenance_cache")
    if isinstance(cached, dict):
        return cached
    computed = {
        key: entry.source_kind
        for key, entry in CONTEXT_PROVENANCE_REGISTRY.items()
        if key in ctx and _has_content(ctx.get(key))
    }
    ctx["_context_provenance_cache"] = computed
    return computed


def core_pages_for_ctx(
    ctx: Dict[str, Any], *, enabled: bool, voice_note_enabled: bool = False
) -> list[CorePageV1]:
    """The core pages ctx carries, anchor first: Juniper's fixed page:anchor lines, Orion's
    page:juniper, then Orion's page:origin (issue #3462), then page:lately (issue #3463). Any may be missing. Empty when the flag is
    off or no row was hydrated, so the prefix falls back to the identity-yaml bullets. Orion's voice
    note (``self:lived:lived.voice``) rides along under its own flag (VOICE_NOTE_RENDER_ENABLED)."""
    pages = []
    if enabled:
        pages += [
            anchor_page_from_payload(ctx.get(CORE_PAGE_ANCHOR_CTX_KEY)),
            core_page_from_payload(ctx.get(CORE_PAGE_JUNIPER_CTX_KEY)),
            origin_page_from_payload(ctx.get(CORE_PAGE_ORIGIN_CTX_KEY)),
            lately_page_from_payload(ctx.get(CORE_PAGE_LATELY_CTX_KEY)),
        ]
    if voice_note_enabled:
        pages.append(voice_note_page_from_payload(ctx.get(VOICE_NOTE_CTX_KEY)))
    return [p for p in pages if p is not None]


_CORE_PAGE_CTX_KEYS = (CORE_PAGE_ANCHOR_CTX_KEY, CORE_PAGE_JUNIPER_CTX_KEY, CORE_PAGE_ORIGIN_CTX_KEY,
                       CORE_PAGE_LATELY_CTX_KEY)
CONCEPT_PAGE_TITLES_CTX_KEY = "orion_concept_page_titles"


def hydrate_core_pages(ctx: Dict[str, Any], *, pages: bool = True, voice_note: bool = False) -> None:
    """Pull ONLY the core-page felt-state lanes (page:anchor, page:juniper, page:origin, page:lately; cached 5 min;
    fail-open, never raises), and the voice-note lane when ``voice_note``. Lanes already in ctx are
    not read again."""
    keys = (_CORE_PAGE_CTX_KEYS if pages else ()) + ((VOICE_NOTE_CTX_KEY,) if voice_note else ())
    if pages:
        keys = keys + (CONCEPT_PAGE_TITLES_CTX_KEY,)
    missing = tuple(k for k in keys if ctx.get(k) is None)
    if not missing:
        return
    from app.substrate_felt_state_reader import hydrate_felt_state_ctx

    hydrate_felt_state_ctx(ctx, lanes=missing)
    if any(ctx.get(k) is not None for k in missing):
        # The provenance map may already be cached from earlier in the turn; recompute so the
        # pages' keys are listed in CONTEXT PROVENANCE.
        ctx.pop("_context_provenance_cache", None)


# ctx keys of the lived lane (services/orion-cortex-exec/app/chat_stance.py apply_lived_self_to_ctx;
# ``orion_lived_full`` comes from the relevance pick, build patch 3).
LIVED_GISTS_CTX_KEY = "orion_lived_gists"
LIVED_TRACE_CTX_KEY = "orion_lived_trace"
LIVED_FULL_CTX_KEY = "orion_lived_full"


def lived_gists_for_ctx(ctx: Dict[str, Any]) -> list[LivedGistV1]:
    """``ctx["orion_lived_gists"]`` as capsule items, in order; the voice question and blank or
    malformed items are dropped."""
    out: list[LivedGistV1] = []
    raw = ctx.get(LIVED_GISTS_CTX_KEY)
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("question_id") or "").strip()
        gist = str(item.get("gist") or "").strip()
        if not qid or not gist or is_voice_question(qid):
            continue
        written = item.get("written_at")
        out.append(
            LivedGistV1(
                question_id=qid,
                gist=gist,
                written_at=str(written) if written else None,
                code_cut=bool(item.get("code_cut")),
            )
        )
    return out


def lived_full_for_ctx(ctx: Dict[str, Any]) -> LivedFullAnswerV1 | None:
    """``ctx["orion_lived_full"]`` as the capsule's one full answer, or None (absent, blank,
    malformed, or the voice question)."""
    raw = ctx.get(LIVED_FULL_CTX_KEY)
    if not isinstance(raw, dict):
        return None
    qid = str(raw.get("question_id") or "").strip()
    if not qid or not str(raw.get("text") or "").strip() or is_voice_question(qid):
        return None
    try:
        return LivedFullAnswerV1.model_validate(raw)
    except Exception:  # noqa: BLE001 -- a malformed pick is no full answer, never a failed turn
        logger.warning("lived_full_malformed question_id=%s", qid, exc_info=True)
        return None


def lived_trace_for_ctx(ctx: Dict[str, Any], full: LivedFullAnswerV1 | None) -> Dict[str, Any]:
    """``capsule.provenance["lived"]``: what the lived lane showed this turn and why (spec section
    7). ``lane_absent`` when identity injection never ran the lane on this ctx."""
    raw = ctx.get(LIVED_TRACE_CTX_KEY)
    trace: Dict[str, Any] = dict(raw) if isinstance(raw, dict) else {
        "hydrated": 0,
        "gists": [],
        "gist_missing": [],
        "gist_stale": [],
        "gist_retired": [],
        "reason": "lane_absent",
    }
    return {
        "carrier": "capsule",
        **trace,
        "full": full.question_id if full is not None else None,
        "full_cut": bool(full.full_cut) if full is not None else False,
    }


def log_lived_answers_turn(correlation_id: str, lived: Dict[str, Any]) -> None:
    """One line per turn: ``lived_answers_turn corr= hydrated= gists= gist_missing= full= score=
    best= margin= embed_ms= threshold= fire_rate= center_age_h= warm_failed= reason=``. Question
    ids, counts and scores only, never text. WARNING when the lane or the pick is off for a reason
    someone has to fix (no lane, a failed read, the band check, a stale center)."""
    reason = str(lived.get("reason") or "")
    off = ("lane_absent", "read_failed", "center_out_of_band", "center_stale")
    log = logger.warning if reason in off or lived.get("warm_failed") else logger.info

    def _num(key: str) -> str:
        value = lived.get(key)
        return f"{value:.3f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"

    log(
        "lived_answers_turn corr=%s hydrated=%s gists=%d gist_missing=%s gist_stale=%s gist_retired=%s "
        "full=%s full_cut=%s score=%s best=%s margin=%s embed_ms=%s threshold=%s fire_rate=%s "
        "center_age_h=%s warm_failed=%s reason=%s",
        correlation_id,
        lived.get("hydrated", 0),
        len(lived.get("gists") or []),
        ",".join(lived.get("gist_missing") or []) or "-",
        ",".join(lived.get("gist_stale") or []) or "-",
        ",".join(lived.get("gist_retired") or []) or "-",
        lived.get("full") or "-",
        str(bool(lived.get("full_cut"))).lower(),
        _num("score"),
        lived.get("best") or "-",
        _num("margin"),
        lived.get("message_embed_ms") if lived.get("message_embed_ms") is not None else "-",
        _num("threshold"),
        _num("fire_rate"),
        lived.get("center_age_h") if lived.get("center_age_h") is not None else "-",
        lived.get("warm_failed") or "-",
        reason or "-",
    )


def _self_record_v1(concept_id: str, raw: Any, *, keep_text: bool) -> SelfRecordV1 | None:
    rec = self_record_from_ctx_payload(concept_id, raw)
    if rec is None or rec.status in ("absent", "read_failed"):
        return None
    if keep_text and not rec.text.strip():
        return None
    if not keep_text and rec.version is None and not rec.day and not rec.entry_id:
        return None
    return SelfRecordV1(
        concept_id=rec.concept_id,
        text=rec.text if keep_text else "",
        version=rec.version,
        entry_id=rec.entry_id,
        written_at=rec.written_at,
        age_days=rec.age_days,
        is_old=rec.is_old,
        status=rec.status,
        last_read_at=rec.last_read_at,
        status_note=rec.status_note,
    )


def build_grounding_capsule(
    ctx: Dict[str, Any], *, pcr_ran: bool, core_pages_enabled: bool = False,
    voice_note_enabled: bool = False,
) -> GroundingCapsuleV1:
    """Assemble the capsule from identity summaries + PCR digests + lived gists already in ctx."""
    lived_full = lived_full_for_ctx(ctx)
    showing_note = _self_record_v1(SHOWING_CHAT_CONCEPT_ID, ctx.get(SELF_SHOWING_CHAT_CTX_KEY), keep_text=True)
    self_body = _self_record_v1(SELF_BODY_CONCEPT_ID, ctx.get(SELF_BODY_CTX_KEY), keep_text=False)
    provenance: Dict[str, Any] = {
        "identity_source": str(ctx.get("identity_kernel_source") or "unknown"),
        "pcr_ran": bool(pcr_ran),
        # v<N> | absent | stale:<days>d | off -- copied to the motor_boot trace by Hub. v<N> means
        # "on the capsule"; the prefix skips the whole self block when identity_summary is empty,
        # so the measurement (Patch 4) reads the header from the prompt itself, not this value.
        "voice_note": voice_note_status(ctx, enabled=voice_note_enabled),
        "lived": lived_trace_for_ctx(ctx, lived_full),
        # Epic 4: who wrote the continuity thread + whether the self-echo bound fired
        # (orion-recall app/continuity_authorship.py). Absent when phase 1 did not run.
        **(
            {"continuity_authorship": dict(ctx["continuity_authorship"])}
            if isinstance(ctx.get("continuity_authorship"), dict)
            else {}
        ),
        **(
            {"felt_state_read_failures": dict(ctx["felt_state_read_failures"])}
            if isinstance(ctx.get("felt_state_read_failures"), dict) and ctx["felt_state_read_failures"]
            else {}
        ),
    }
    # The definition this turn hydrated. Absent when the lane was empty, so an
    # old reader of provenance sees no new key on those turns.
    stamp = hydrated_definition_stamp(ctx)
    if stamp is not None:
        provenance["self_definition"] = stamp
    raw_def = ctx.get(SELF_DEFINITION_CTX_KEY)
    if isinstance(raw_def, dict) and raw_def.get("status") in ("old", "cached_after_read_failure", "read_failed"):
        provenance["self_definition_status"] = str(raw_def["status"])
        if raw_def.get("read_error"):
            # permission_denied (a grant wall) vs unreachable (an outage), Orion's review of PR #5577 Q7.
            provenance["self_definition_read_error"] = str(raw_def["read_error"])
    if isinstance(raw_def, dict) and raw_def.get("read_role"):
        # Which Postgres role read Orion's self record on this turn (current_user in the same
        # SELECT): live evidence for issue #5601 (Orion's review of PR #5577, round 3, Q5).
        provenance["self_definition_read_role"] = str(raw_def["read_role"])
    if showing_note is not None:
        provenance["self_showing"] = {
            "concept_id": showing_note.concept_id,
            "entry_id": showing_note.entry_id,
            "version": showing_note.version,
            "status": showing_note.status,
        }
    if self_body is not None:
        provenance["self_body"] = {
            "entry_id": self_body.entry_id,
            "version": self_body.version,
            "status": self_body.status,
        }
    operational_self = operational_lines(ctx.get(OPERATIONAL_SELF_CTX_KEY))
    # Always, also when nothing prints: "the switch is off" and "an old image" must not look the same.
    provenance["operational_self"] = operational_provenance(ctx)
    return GroundingCapsuleV1(
        core_pages=core_pages_for_ctx(ctx, enabled=core_pages_enabled, voice_note_enabled=voice_note_enabled),
        lived_gists=lived_gists_for_ctx(ctx),
        lived_full=lived_full,
        showing_note=showing_note,
        self_body=self_body,
        operational_self=operational_self,
        positions=list((ctx.get(POSITIONS_CTX_KEY) or {}).get("lines") or []),
        concept_page_titles=[
            str(t).strip() for t in (ctx.get(CONCEPT_PAGE_TITLES_CTX_KEY) or []) if str(t).strip()
        ],
        identity_summary=_str_list(ctx.get("orion_identity_summary")),
        relationship_summary=_str_list(ctx.get("juniper_relationship_summary")),
        response_policy_summary=_str_list(ctx.get("response_policy_summary")),
        continuity_digest=_clean(ctx.get("continuity_digest")),
        belief_digest=_clean(ctx.get("belief_digest")),
        memory_digest=_clean(ctx.get("memory_digest")),
        provenance=provenance,
        context_provenance=_rendered_provenance(
            ctx, core_pages_enabled=core_pages_enabled, voice_note_enabled=voice_note_enabled),
    )


def _rendered_provenance(ctx: Dict[str, Any], *, core_pages_enabled: bool, voice_note_enabled: bool) -> Dict[str, str]:
    """CONTEXT PROVENANCE without the page keys whose flag is off. Other steps (stance, metacog,
    Hub association) hydrate every lane, so ctx can hold a page the prompt does not carry; listing
    it would claim a memory the prompt does not contain. ctx itself is not changed."""
    hidden = set()
    if not core_pages_enabled:
        hidden.update(_CORE_PAGE_CTX_KEYS)
    if not voice_note_enabled:
        hidden.update((VOICE_NOTE_CTX_KEY, VOICE_NOTE_STALE_CTX_KEY))
    return {k: v for k, v in context_provenance_for_ctx(ctx).items() if k not in hidden}


async def assemble_stance_grounding(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    ctx: Dict[str, Any],
    correlation_id: str,
    recall_cfg: Dict[str, Any],
    stance_step_text: str,
    exec_settings: Settings | None = None,
) -> GroundingCapsuleV1 | None:
    """Run PCR phase-3 for the unified turn, then assemble the grounding capsule.

    Returns None when the flag is off. On PCR failure the capsule still ships
    with identity only (graceful degradation) — the turn never blocks on recall.
    """
    cfg = exec_settings or settings
    if not cfg.orion_unified_grounding_enabled:
        # Router also skips this call when the flag is off, so a turn log
        # never appears. The process startup line is the one that names the
        # flag on a container that is up and not publishing.
        logger.info(
            "unified_grounding_skip flag=ORION_UNIFIED_GROUNDING_ENABLED enabled=false corr=%s",
            correlation_id,
        )
        return None

    pcr_ran = False
    # The lived relevance pick runs beside PCR phase 3 (spec section 6): one CPU embed on a Juniper
    # turn, none on a workflow turn. It only adds latency when it is slower than PCR.
    try:
        redis = bus.redis
    except Exception:  # noqa: BLE001 -- no Redis: the center lives in this process only
        redis = None
    lived_task = asyncio.create_task(
        run_lived_relevance(
            ctx,
            enabled=bool(getattr(cfg, "lived_relevance_enabled", False)),
            embed_url=str(getattr(cfg, "lived_relevance_embed_url", "") or ""),
            redis=redis,
        )
    )
    try:
        try:
            ctx["chat_stance_brief"] = stance_slice_brief_from_step_text(stance_step_text)
            # Epic 3 (Orion r2 on PR #4680, q6): the flag this hop forwards to PCR
            # and the belief log. supplied=False means the stance text had no key.
            logger.info(
                "stance_contract_forwarded corr=%s invites_emergence=%s supplied=%s needs_self_model_check=%s",
                correlation_id,
                bool((ctx["chat_stance_brief"] or {}).get("invites_emergence")),
                stance_flag_supplied(stance_step_text),
                bool((ctx["chat_stance_brief"] or {}).get("needs_self_model_check")),
            )
            # Hub unified turns classify in stance_react, then land here.
            # The executor synthesize path is a different route and does not
            # run for these turns, so this is the publish that makes
            # interaction_regime / task_mode queryable. Best-effort: a
            # publish failure must not skip PCR.
            if ctx["chat_stance_brief"]:
                try:
                    # This hop does not run enforce. Omit raw_* so they stay
                    # null instead of copying the effective regime and mode.
                    await publish_chat_stance_classification(
                        ctx, _HarnessSliceBrief(ctx["chat_stance_brief"])
                    )
                except Exception:  # noqa: BLE001 -- publish never raises; belt so PCR still runs
                    logger.warning(
                        "chat_stance_classification_publish_skip corr=%s",
                        correlation_id,
                        exc_info=True,
                    )
            if cfg.chat_pcr_enabled:
                if not pcr_phase01_complete(ctx):
                    await run_pcr_phase0_and_1(
                        bus,
                        source=source,
                        ctx=ctx,
                        correlation_id=correlation_id,
                        recall_cfg=recall_cfg,
                        exec_settings=cfg,
                    )
                _pcr, _step, _debug = await run_pcr_phase3(
                    bus,
                    source=source,
                    ctx=ctx,
                    correlation_id=correlation_id,
                    recall_cfg=recall_cfg,
                    exec_settings=cfg,
                )
                pcr_ran = True
        except Exception:
            logger.warning(
                "unified_grounding_pcr_failed corr=%s (shipping identity-only capsule)",
                correlation_id,
                exc_info=True,
            )
            pcr_ran = False
    except BaseException:
        lived_task.cancel()  # the turn was cancelled during PCR: do not leave the pick running
        raise
    try:
        await lived_task
    except Exception:  # noqa: BLE001 -- run_lived_relevance never raises; belt only
        logger.warning("lived_relevance_task_failed corr=%s", correlation_id, exc_info=True)

    core_pages_on = bool(getattr(cfg, "orion_core_pages_enabled", False))
    voice_note_on = bool(getattr(cfg, "voice_note_render_enabled", False))
    if core_pages_on or voice_note_on:
        try:
            await asyncio.to_thread(hydrate_core_pages, ctx, pages=core_pages_on, voice_note=voice_note_on)
        except Exception:  # noqa: BLE001 -- a page is never worth a failed turn
            logger.warning("core_page_hydrate_failed corr=%s", correlation_id, exc_info=True)
    capsule = build_grounding_capsule(
        ctx, pcr_ran=pcr_ran, core_pages_enabled=core_pages_on, voice_note_enabled=voice_note_on
    )
    logger.info(
        "unified_grounding_capsule_ready corr=%s identity=%s relationship=%s policy=%s pcr_ran=%s memory_chars=%s "
        "core_pages=%s voice_note=%s",
        correlation_id,
        len(capsule.identity_summary),
        len(capsule.relationship_summary),
        len(capsule.response_policy_summary),
        pcr_ran,
        len(capsule.memory_digest or ""),
        ",".join(f"{p.concept_id}@v{p.version}" for p in capsule.core_pages) or "-",
        capsule.provenance.get("voice_note"),
    )
    log_lived_answers_turn(correlation_id, capsule.provenance.get("lived") or {})
    return capsule
