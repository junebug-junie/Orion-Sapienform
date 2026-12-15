from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from app.models import EnrichmentSpec
from app.services.taxonomy import load_taxonomy
from app.services.bus_events import get_bus_publisher
from app.services.kg_edges import generate_edges_for_run
from app.services.llm_client import get_llm_client
from app.settings import settings
from app.services.run_recovery import terminal_status_for_enrichment
from app.services.enrichment_contract import (
    coerce_aspects,
    coerce_meaning,
    coerce_sentiment,
    describe_enrichment_shape,
)
from app.storage.repository import (
    DEFERRED_VERSION_PREFIX,
    create_event,
    fetch_enrichment_cache,
    fetch_model,
    fetch_run,
    fetch_segments,
    insert_enrichment_cache,
    mark_segment_deferred,
    update_run,
    update_segment_enrichment,
    utc_now,
)
from orion.schemas.topic_foundry import TopicFoundryEnrichCompleteV1


logger = logging.getLogger("topic-foundry.enrichment")

# Bump to throw away every cached enrichment, e.g. when _finalize_enrichment
# changes what it keeps. Prompt, taxonomy and text changes need no bump: they
# are already part of the key.
ENRICHMENT_CACHE_VERSION = "v1"
_LLM_SYSTEM_PROMPT = "You are an analyst. Return STRICT JSON only."
_LLM_TEMPERATURE = 0.2


def enrichment_cache_key(text: str, taxonomy: List[str], enricher: str) -> Optional[str]:
    """Key for reusing an LLM enrichment across runs, or None if not cacheable.

    The key is a hash of the exact LLM request: system prompt, user prompt
    (which holds the segment text, the taxonomy and the output shape), bus
    route and temperature. The same text under the same prompt gets the
    same key in every run. Heuristic enrichment is cheap, so it is not cached.
    """
    if enricher != "llm" or not settings.topic_foundry_llm_enable or not text:
        return None
    payload = {
        "v": ENRICHMENT_CACHE_VERSION,
        "system": _LLM_SYSTEM_PROMPT,
        "user": _llm_prompt(text, taxonomy),
        "route": settings.topic_foundry_llm_bus_route or "",
        "temperature": _LLM_TEMPERATURE,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def enqueue_enrichment(background_tasks, run_id: UUID, *, force: bool, enricher: Optional[str], limit: Optional[int]) -> None:
    background_tasks.add_task(_run_enrichment, run_id, force=force, enricher=enricher, limit=limit)


def run_enrichment_sync(run_id: UUID, *, force: bool, enricher: Optional[str], limit: Optional[int]) -> None:
    """Inline enrichment, called by ``_run_training`` as a step of the run it
    already owns.

    ``owns_run=True`` because by this point training has deliberately written
    ``status="running", stage="enriching"`` for its OWN run and is calling
    straight into this function -- exactly the state the reentrancy guard
    exists to reject. Without the distinction, the guard would silently turn
    the enrichment step of every training run into a no-op. The caller is the
    only thing that knows whether it holds the run; the row cannot tell.
    """
    _run_enrichment(run_id, force=force, enricher=enricher, limit=limit, owns_run=True)


def _run_enrichment(
    run_id: UUID,
    *,
    force: bool,
    enricher: Optional[str],
    limit: Optional[int],
    owns_run: bool = False,
) -> None:
    run_row = fetch_run(run_id)
    if not run_row:
        return
    stats = run_row.get("stats") or {}
    started = utc_now()
    status = str(run_row.get("status") or "").strip().lower()
    if status == "failed":
        logger.warning("Skipping enrichment for failed run_id=%s", run_id)
        return
    # Reentrancy guard. NOT reachable from the Hub scheduler -- it resolves
    # its target through GET /runs?status=complete&limit=1, so the moment a
    # first pass writes status="running" the run leaves that result set and
    # cannot be handed to a second pass. Reachable from a concurrent manual
    # or smoke-script POST /runs/{id}/enrich, which is why the guard stays.
    # Refusing outright is correct, not merely safer: the in-flight pass is
    # already covering this run's segments.
    if not owns_run and run_row.get("stage") == "enriching" and status == "running":
        logger.warning(
            "enrichment_already_in_flight run_id=%s -- refusing to start a second pass", run_id
        )
        return

    # Computed BEFORE the "running" write and never read back from the row,
    # so a concurrent writer cannot make this echo a non-terminal status.
    terminal_status = terminal_status_for_enrichment(run_row)

    update_run_payload = _build_run_record_for_update(run_row, stage="enriching", status="running")
    update_run(update_run_payload)

    enriched_count = 0
    failed_count = 0
    deferred_count = 0
    fallback_count = 0
    deferral_capped = 0
    cache_hits = 0
    enriched_payloads: List[Dict[str, Any]] = []
    # try/finally starts HERE, immediately after the status="running" write,
    # not just around the segment loop. Without it ANY raise below left the
    # run pinned at status="running" with nothing anywhere that would ever
    # move it -- and fetch_latest_completed_run filters on status='complete',
    # so a single stranded run silently removes itself from every consumer.
    # The spec load, taxonomy load, segment fetch and text-map load are all
    # inside deliberately: each does real I/O and each can raise.
    try:
        spec = _load_enrichment_spec(run_row)
        taxonomy = load_taxonomy(spec.aspect_taxonomy)
        chosen_enricher = enricher or ("llm" if settings.topic_foundry_llm_enable else "heuristic")

        segments = fetch_segments(UUID(run_row["run_id"]), has_enrichment=None)
        if not force:
            segments = [seg for seg in segments if seg.get("enriched_at") is None]
        text_map = _load_segment_text_map(run_row)

        # Every new training run makes new segment_ids, so enriched_at never
        # carries over between runs. Before 2026-10-30 that meant the chat
        # model's ~409 segments went back through the LLM after every Hub
        # restart, and Self Atlas (~14,553 segments, only ~1,984 distinct
        # texts) never finished. A segment whose exact LLM request was already
        # answered now reuses that answer. `limit` caps fresh enrichments
        # only; cache hits do not count against it.
        cache_keys = {
            str(seg.get("segment_id")): enrichment_cache_key(
                _segment_text(seg, text_map), taxonomy, chosen_enricher
            )
            for seg in segments
        }
        # force=True means "redo it": skip the cache read, overwrite on write.
        cache: Dict[str, Dict[str, Any]] = (
            {} if force else fetch_enrichment_cache([k for k in cache_keys.values() if k])
        )
        fresh_attempts = 0

        for segment in segments:
            segment_id = str(segment.get("segment_id"))
            key = cache_keys.get(segment_id)
            try:
                if key and key in cache:
                    enrichment = copy.deepcopy(cache[key])
                    update_segment_enrichment(UUID(segment_id), enrichment=enrichment, enrichment_version="v1")
                    cache_hits += 1
                    enriched_count += 1
                    enriched_payloads.append({"segment_id": segment_id, "enrichment": enrichment})
                    continue
                if limit and fresh_attempts >= limit:
                    continue
                fresh_attempts += 1
                enrichment, source = _enrich_segment(segment, taxonomy, chosen_enricher, text_map)
                if enrichment is None:
                    # The model was chosen and gave no answer for a reason that clears by itself (pool
                    # refusal, shed, transport). Nothing is written, so enriched_at stays null and the
                    # next pass retries it. Before Orion's review of #4265 a keyword guess was stored here
                    # as if it were the answer, and never retried (#4293).
                    shed_skip = source.startswith("deferred:shed_skip")
                    if shed_skip:
                        fresh_attempts -= 1   # no model call was made; it does not use up the limit
                    # Round 3, Q5: a per-segment cap, so no segment stays unenriched forever. A shed never
                    # counts: neither the local skip nor the pool's shed refusal of the backoff's probe call
                    # (which lands on the same first unenriched segment every pass, so counting it would
                    # give that segment the guess after a long shed -- code review of r3).
                    shed = shed_skip or source.startswith(SHED_REFUSAL_PREFIX)
                    deferrals = segment_deferrals(segment) + (0 if shed else 1)
                    if deferrals < MAX_SEGMENT_DEFERRALS:
                        deferred_count += 1
                        if not shed:
                            mark_segment_deferred(UUID(segment_id), deferrals=deferrals)
                        logger.warning("enrichment_deferred segment_id=%s deferrals=%s reason=%s",
                                       segment_id, deferrals, source)
                        continue
                    deferral_capped += 1
                    enrichment = _finalize_enrichment(
                        _heuristic_enrich(_segment_text(segment, text_map), taxonomy))
                    source = f"heuristic_fallback:deferral_cap:{source.split(':', 1)[-1]}"
                version = HEURISTIC_FALLBACK_VERSION if source.startswith("heuristic_fallback") else "v1"
                if version != "v1":
                    fallback_count += 1
                    logger.warning("enrichment_heuristic_fallback segment_id=%s reason=%s", segment_id, source)
                # Copy BEFORE update_segment_enrichment: it stamps enriched_at
                # into the dict, which must not be reused by another segment.
                cacheable = (
                    copy.deepcopy(enrichment)
                    if key and source == "llm" and _is_substantive(enrichment)
                    else None
                )
                update_segment_enrichment(UUID(segment_id), enrichment=enrichment, enrichment_version=version)
                enriched_count += 1
                enriched_payloads.append({"segment_id": segment_id, "enrichment": enrichment})
                if cacheable is not None:
                    # A cache write failure must not fail a segment that is
                    # already enriched; the next run just pays for it again.
                    try:
                        insert_enrichment_cache(key, enrichment=cacheable, enricher="llm")
                        cache[key] = cacheable
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("enrichment_cache_write_failed segment_id=%s error=%s", segment_id, exc)
            except Exception as exc:  # noqa: BLE001
                failed_count += 1
                logger.warning("Enrichment failed segment_id=%s error=%s", segment_id, exc)
        logger.info(
            # One stable line per pass (round 3, Q4/Q5): the counts Orion can read from the container log
            # without a grant on the foundry tables. Field names are part of the contract; append only.
            "enrichment_pass run_id=%s enriched=%s cache_hits=%s fresh=%s failed=%s deferred=%s "
            "heuristic_fallback=%s deferral_capped=%s",
            run_id,
            enriched_count,
            cache_hits,
            fresh_attempts,
            failed_count,
            deferred_count,
            fallback_count,
            deferral_capped,
        )
    except Exception:  # noqa: BLE001
        # Deliberately re-raised, not swallowed: before this patch there was
        # no try at all, so a raise here already propagated out of the
        # BackgroundTask, and _run_training's own except still needs to see
        # it to mark the run failed. The only thing that changes is that the
        # run no longer stays pinned at status="running" on the way out.
        logger.exception("enrichment_run_failed run_id=%s", run_id)
        raise
    finally:
        # This block is itself wrapped, because a raise in HERE re-creates the
        # exact bug being fixed and hides it better: _build_run_record_for_update
        # subscripts specs["dataset"]/["windowing"]/["model"] bare, and
        # update_run does real I/O. An unguarded failure would replace the
        # original exception AND leave the run pinned at status="running",
        # indistinguishable from the pre-patch behaviour in code that now
        # looks protected.
        try:
            stats["segments_enriched"] = stats.get("segments_enriched", 0) + enriched_count
            stats["enrichment_failed"] = stats.get("enrichment_failed", 0) + failed_count
            stats["enrichment_deferred"] = stats.get("enrichment_deferred", 0) + deferred_count
            stats["enrichment_heuristic_fallback"] = stats.get("enrichment_heuristic_fallback", 0) + fallback_count
            stats["enrichment_deferral_capped"] = stats.get("enrichment_deferral_capped", 0) + deferral_capped
            stats["enrichment_cache_hits"] = stats.get("enrichment_cache_hits", 0) + cache_hits
            stats["enrichment_secs"] = stats.get("enrichment_secs", 0) + _elapsed_secs(started)

            # Only claim "enriched" if something actually was. On the raise
            # path enriched_count is 0 and nothing was read at all; recording
            # that as a completed enrichment pass would be the same class of
            # lie as an empty semantic projection reported as success.
            final_stage = "enriched" if enriched_count else (run_row.get("stage") or "trained")
            update_run_payload = _build_run_record_for_update(
                run_row, stage=final_stage, status=terminal_status
            )
            update_run_payload.stats = stats
            update_run(update_run_payload)
        except Exception:  # noqa: BLE001
            logger.exception(
                "enrichment_terminal_write_failed run_id=%s -- run may still be pinned at "
                "status=running; the startup reaper in app/services/run_recovery.py will "
                "close it on the next restart",
                run_id,
            )

    _write_enrichment_artifacts(run_row, enriched_payloads, taxonomy, chosen_enricher, enriched_count, failed_count)
    _publish_enrich_complete(run_row, enriched_count, failed_count)
    _generate_edges(run_row)


def _publish_enrich_complete(run_row: Dict[str, Any], enriched_count: int, failed_count: int) -> None:
    model_row = fetch_model(UUID(run_row["model_id"]))
    model_name = model_row["name"] if model_row else "unknown"
    model_version = model_row["version"] if model_row else "unknown"
    payload = TopicFoundryEnrichCompleteV1(
        run_id=UUID(run_row["run_id"]),
        model_id=UUID(run_row["model_id"]),
        dataset_id=UUID(run_row["dataset_id"]),
        model_name=model_name,
        model_version=model_version,
        status=run_row.get("status", "complete"),
        enriched_count=enriched_count,
        failed_count=failed_count,
        completed_at=run_row.get("completed_at"),
    )
    get_bus_publisher().publish_enrich_complete(payload)
    create_event(
        event_id=uuid4(),
        kind="enrich.complete",
        run_id=UUID(run_row["run_id"]),
        model_id=UUID(run_row["model_id"]),
        drift_id=None,
        payload=payload.model_dump(mode="json"),
        bus_status="queued" if settings.orion_bus_enabled else "disabled",
        bus_error=None,
        created_at=utc_now(),
    )


def _generate_edges(run_row: Dict[str, Any]) -> None:
    try:
        generate_edges_for_run(UUID(run_row["run_id"]))
    except Exception as exc:  # noqa: BLE001
        logger.warning("KG edge generation failed run_id=%s error=%s", run_row.get("run_id"), exc)


def _build_run_record_for_update(run_row: Dict[str, Any], *, stage: str, status: str):
    from app.models import RunRecord, RunSpecSnapshot, EnrichmentSpec, ModelSpec, WindowingSpec, DatasetSpec

    specs = run_row.get("specs") or {}
    run = RunRecord(
        run_id=UUID(run_row["run_id"]),
        model_id=UUID(run_row["model_id"]),
        dataset_id=UUID(run_row["dataset_id"]),
        specs=RunSpecSnapshot(
            dataset=DatasetSpec(**specs["dataset"]),
            windowing=WindowingSpec(**specs["windowing"]),
            model=ModelSpec(**specs["model"]),
            enrichment=EnrichmentSpec(**specs.get("enrichment", {})),
        ),
        spec_hash=run_row.get("spec_hash"),
        status=status,
        stage=stage,
        stats=run_row.get("stats") or {},
        artifact_paths=run_row.get("artifact_paths") or {},
        created_at=run_row.get("created_at"),
        started_at=run_row.get("started_at"),
        completed_at=run_row.get("completed_at"),
        error=run_row.get("error"),
    )
    return run


def _load_enrichment_spec(run_row: Dict[str, Any]) -> EnrichmentSpec:
    specs = run_row.get("specs") or {}
    enrichment = specs.get("enrichment") or {}
    return EnrichmentSpec(**enrichment)


def _enrich_segment(
    segment: Dict[str, Any], taxonomy: List[str], enricher: str, text_map: Dict[str, str]
) -> tuple[Optional[Dict[str, Any]], str]:
    """Return ``(enrichment, source)``; source is ``"llm"`` or ``"heuristic"``.

    When the LLM enricher was chosen and the model gave no answer for a non-empty text, return
    ``(None, "deferred:<why>")``: the caller writes nothing and the next pass retries (#4293). A
    keyword guess stored in its place looked finished (title = first sentence, confident sentiment)
    and was never retried. The heuristic runs only when it was chosen, or for an empty text.
    """
    text = _segment_text(segment, text_map)
    if enricher == "llm" and settings.topic_foundry_llm_enable:
        result = _llm_enrich(text, taxonomy)
        if result is not None:
            return _finalize_enrichment(result), "llm"
        why = _last_llm_failure() or "unknown"
        if text and why.split(":", 1)[0] in TRANSIENT_LLM_FAILURES:
            return None, f"deferred:{why}"
        if text:
            # A failure that will not clear by waiting (bus off, a reply that never parses): the keyword
            # guess, marked as such in enrichment_version, never cached (code review of #4265 r2).
            return _finalize_enrichment(_heuristic_enrich(text, taxonomy)), f"heuristic_fallback:{why}"
    return _finalize_enrichment(_heuristic_enrich(text, taxonomy)), "heuristic"


# Model failures that clear by themselves: the segment is deferred to the next pass, not guessed.
TRANSIENT_LLM_FAILURES = frozenset({"pool_refused", "shed_skip", "transport_error", "no_result"})
# enrichment_version of a keyword guess stored because the model could not answer for good.
HEURISTIC_FALLBACK_VERSION = "v1-heuristic-fallback"
# Model failures one segment may have before it gets the marked keyword guess (Orion's review of #4265, r3
# Q5): the row holds at most 'deferred:4', and the 5th failure stores 'v1-heuristic-fallback', so no segment
# stays NULL forever. A shed never counts (a local shed skip, or the pool's shed refusal): sheds end by
# themselves and are capped at 1 h/day, so a shed alone only defers and retries.
MAX_SEGMENT_DEFERRALS = 5
# source of a deferral the pool refused because it was shedding (llm_client: pool_refused:shed:<name>).
SHED_REFUSAL_PREFIX = "deferred:pool_refused:shed:"


def segment_deferrals(segment: Dict[str, Any]) -> int:
    """How many times this unenriched segment was deferred, from enrichment_version 'deferred:<n>'."""
    version = str(segment.get("enrichment_version") or "")
    if segment.get("enriched_at") is not None or not version.startswith(DEFERRED_VERSION_PREFIX):
        return 0
    try:
        return max(0, int(version[len(DEFERRED_VERSION_PREFIX):]))
    except ValueError:
        return 0
_enrich_why = threading.local()


def _last_llm_failure() -> Optional[str]:
    """Why the model gave no answer, from the client (pool refusal, shed skip, transport, parse)."""
    local_reason = getattr(_enrich_why, "reason", None)
    _enrich_why.reason = None
    if local_reason:
        return local_reason
    try:
        return get_llm_client().last_failure()
    except Exception:  # noqa: BLE001 -- a reason is a label; never fail the segment over it
        return "client_error"


def _is_substantive(enrichment: Dict[str, Any]) -> bool:
    """True when an LLM enrichment carries real content worth reusing.

    The LLM path counts as "llm" whenever it returns any parsed JSON, so
    ``{}`` becomes title="untitled" with empty fields. Caching that would pin
    an empty answer to this text for every later run, so it is not cached;
    the next run gets a fresh try.
    """
    title = str(enrichment.get("title") or "").strip().lower()
    if not title or title == "untitled":
        return False
    return any(enrichment.get(field) for field in ("aspects", "meaning", "sentiment"))


def _segment_text(segment: Dict[str, Any], text_map: Dict[str, str]) -> str:
    segment_id = str(segment.get("segment_id"))
    return text_map.get(segment_id, "")


def _heuristic_enrich(text: str, taxonomy: List[str]) -> Dict[str, Any]:
    lower = text.lower()
    aspects = [aspect for aspect in taxonomy if aspect.lower() in lower][:5]
    title = text.split(".")[0][:60].strip() if text else "untitled"
    sentiment = {
        "valence": -0.2 if "error" in lower or "fail" in lower else 0.2,
        "arousal": 0.4 if "!" in text else 0.2,
        "stance": 0.0,
        "uncertainty": 0.6 if any(word in lower for word in ["maybe", "guess", "unsure"]) else 0.2,
        "friction": 0.7 if any(word in lower for word in ["stuck", "blocked", "angry", "frustrated"]) else 0.1,
    }
    meaning = {
        "intent": "debug" if "error" in lower else "explore",
        "outcome": "unknown",
        "questions": [],
        "claims": [],
        "next_steps": [],
        "entities": [],
    }
    return {
        "title": title,
        "aspects": aspects,
        "aspect_scores": {aspect: 0.6 for aspect in aspects},
        "sentiment": sentiment,
        "meaning": meaning,
        "evidence_spans": _extract_evidence(text),
    }


def _llm_enrich(text: str, taxonomy: List[str]) -> Optional[Dict[str, Any]]:
    _enrich_why.reason = None
    if not text:
        return None
    try:
        return get_llm_client().request_json(
            system_prompt=_LLM_SYSTEM_PROMPT,
            user_prompt=_llm_prompt(text, taxonomy),
            temperature=_LLM_TEMPERATURE,
            max_tokens=None,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM enrichment failed error=%s", exc)
        _enrich_why.reason = "client_error"
        return None


def _llm_prompt(text: str, taxonomy: List[str]) -> str:
    # The `meaning`/`sentiment` shape block is generated by
    # describe_enrichment_shape() from the same constants
    # _finalize_enrichment validates against, so the two cannot drift. Before
    # this, the prompt named the keys but never their shapes, and the model
    # answered with prose strings -- 552 of 554 enriched rows in the live
    # database, which 500'd GET /segments outright. See
    # app/services/enrichment_contract.py's module docstring.
    return (
        "Enrich this segment. Provide JSON with keys: title, aspects, aspect_scores, sentiment, meaning, evidence_spans."
        + describe_enrichment_shape()
        + f"\nTaxonomy: {taxonomy}\nText:\n{text}\n"
    )


def _extract_evidence(text: str) -> List[str]:
    words = text.split()
    if not words:
        return []
    span = " ".join(words[:20])
    return [span]


def _finalize_enrichment(raw: Dict[str, Any]) -> Dict[str, Any]:
    result = raw.copy()
    result.setdefault("title", "untitled")
    result.setdefault("aspect_scores", {})
    result.setdefault("evidence_spans", [])
    # `aspects` carries the identical latent defect: SegmentRecord declares
    # Optional[List[str]] and would 500 the same endpoint the same way. Live
    # check 2026-08-29 found jsonb_typeof(aspects)='array' on all 701
    # enriched rows, so this is latent rather than live -- fixed because it
    # is one line and the same bug.
    result["aspects"] = coerce_aspects(result.get("aspects")) or []
    # setdefault is a NO-OP for a key that is present but wrong-typed, which
    # is exactly the failure that put 552 prose strings into two jsonb
    # columns declared Dict[str, Any]. Coerce, do not default: a string that
    # is really JSON becomes the object it encodes, and genuine prose is
    # preserved under `summary` + `unstructured` rather than dropped or
    # dressed up as structure it does not have.
    result["meaning"] = coerce_meaning(result.get("meaning")) or {}
    result["sentiment"] = coerce_sentiment(result.get("sentiment")) or {}
    return result


def _write_enrichment_artifacts(
    run_row: Dict[str, Any],
    enriched_payloads: List[Dict[str, Any]],
    taxonomy: List[str],
    enricher: str,
    enriched_count: int,
    failed_count: int,
) -> None:
    run_dir = (run_row.get("artifact_paths") or {}).get("run_dir")
    if not run_dir:
        return
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    enriched_path = run_path / "segments_enriched.jsonl"
    with enriched_path.open("w", encoding="utf-8") as handle:
        for payload in enriched_payloads:
            handle.write(json.dumps(payload) + "\n")

    meta = {
        "enricher": enricher,
        "taxonomy": taxonomy,
        "segments_enriched": enriched_count,
        "failed": failed_count,
        "generated_at": utc_now().isoformat(),
    }
    (run_path / "enrichment_meta.json").write_text(json.dumps(meta, indent=2))


def _load_segment_text_map(run_row: Dict[str, Any]) -> Dict[str, str]:
    run_dir = (run_row.get("artifact_paths") or {}).get("run_dir")
    if not run_dir:
        return {}
    docs_path = Path(run_dir) / "documents.jsonl"
    if not docs_path.exists():
        return {}
    mapping: Dict[str, str] = {}
    with docs_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            segment_id = str(payload.get("segment_id") or payload.get("doc_id"))
            text = str(payload.get("text", ""))
            if segment_id and text:
                mapping[segment_id] = text
    return mapping


def _elapsed_secs(started: datetime) -> float:
    return (utc_now() - started).total_seconds()
