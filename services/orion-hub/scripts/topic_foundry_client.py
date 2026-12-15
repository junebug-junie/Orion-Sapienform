"""Small HTTP client for topic-foundry's read-only run/topic/keyword endpoints.

Phase 9 of ``docs/superpowers/specs/2026-07-15-concept-atlas-graph-pipeline-design.md``.

This module performs the actual network calls that
``orion.substrate.adapters.topic_foundry.map_topic_foundry_run_to_substrate``
expects its caller to have already made (that adapter is a pure conversion
function with no HTTP/bus I/O of its own -- see its docstring). It is
deliberately thin: a handful of small functions, capped work, short
timeouts, and a single exception type callers can catch. No retries, no
connection pooling beyond ``requests``'s defaults, no general-purpose
external-source plugin framework.

Every function here either raises ``TopicFoundryClientError`` (for failures
that make the overall result unusable) or degrades to an empty/default value
(for failures scoped to a single topic's keywords, where the adapter already
tolerates missing keywords). Nothing here ever lets a raw ``requests``
exception escape -- callers (route handlers) should only ever need to catch
``TopicFoundryClientError``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import requests

logger = logging.getLogger("orion-hub.topic_foundry_client")

DEFAULT_TIMEOUT_SEC = 5.0

# Bounds worst-case fan-out of the per-topic keywords calls -- mirrors the
# "cap all collections" instruction and the adapter's own
# MAX_TOPICS_PER_RUN-style caps (orion/substrate/adapters/topic_foundry.py).
MAX_TOPICS_FOR_KEYWORDS = 50

# HDBSCAN's noise/outlier bucket. The adapter already excludes it, but there
# is no reason to spend an HTTP call fetching keywords for it either.
OUTLIER_TOPIC_ID = -1


class TopicFoundryClientError(Exception):
    """Raised for a topic-foundry HTTP/parsing failure that makes the result unusable.

    Callers (route handlers) should catch this and degrade to an honest
    error response -- never let it propagate to a raw 500.
    """


class TopicFoundryMillBusyError(TopicFoundryClientError):
    """``POST /runs/train`` returned HTTP 409 ``reason=vector_host_busy``.

    The shared vector-host mill is held by another run. ``detail`` is the
    topic-foundry JSON body (``reason``, ``holding_run_id``, ``status``,
    ``stage``). Callers must preserve ``reason=vector_host_busy`` so Hub's
    AI Town catch-up path can fire (PR #4455 / Orion review).
    """

    def __init__(self, detail: Any):
        self.detail = detail if isinstance(detail, dict) else {}
        reason = str(self.detail.get("reason") or "vector_host_busy")
        holding = self.detail.get("holding_run_id")
        super().__init__(f"topic_foundry_mill_busy reason={reason} holding_run_id={holding}")


def fetch_latest_completed_run(
    base_url: str, *, model_name: str | None = None, timeout: float = DEFAULT_TIMEOUT_SEC
) -> dict[str, Any]:
    """Return the most recently completed run's summary dict (``RunListItem`` shape).

    ``model_name`` scopes the lookup to one model's runs
    (``services/orion-topic-foundry/app/routers/runs.py``'s ``GET /runs``
    already supports this query param). Without it, this returns the
    globally-latest completed run across *every* model topic-foundry knows
    about -- correctness bug caught by code review 2026-08-18 on the PR that
    introduced a second, filtered model
    (``orion-hub-autonomous-v2``) alongside the pre-existing, unfiltered
    ``orion-hub-autonomous``: unscoped, this call could keep resolving to the
    old model's (AI-Town-polluted) runs indefinitely, silently defeating the
    point of adding the new model. Every caller in this codebase should pass
    the specific model it cares about.

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure, or
    if no completed run exists yet.
    """
    url = f"{base_url.rstrip('/')}/runs"
    params: dict[str, Any] = {"format": "wrapped", "status": "complete", "limit": 1}
    if model_name:
        params["model_name"] = model_name
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_runs_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_runs_invalid_json: {exc}") from exc

    items = payload.get("items") if isinstance(payload, dict) else None
    if not items:
        raise TopicFoundryClientError("topic_foundry_no_completed_run")
    run = items[0]
    if not isinstance(run, dict) or not run.get("run_id"):
        raise TopicFoundryClientError("topic_foundry_run_missing_run_id")
    return run


def fetch_topics_for_run(
    base_url: str,
    run_id: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Return the raw ``TopicSummaryItem`` dicts for ``run_id``.

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure or a
    response missing the expected ``items`` list. An empty ``items`` list
    (a real run with zero topics) is not an error -- returns ``[]``.
    """
    url = f"{base_url.rstrip('/')}/topics"
    try:
        resp = requests.get(url, params={"run_id": run_id, "limit": limit}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_topics_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_topics_invalid_json: {exc}") from exc

    items = payload.get("items") if isinstance(payload, dict) else None
    if items is None:
        raise TopicFoundryClientError("topic_foundry_topics_malformed_response")
    return [item for item in items if isinstance(item, dict)]


def fetch_keywords_for_topic(
    base_url: str,
    run_id: str,
    topic_id: int,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> list[str]:
    """Best-effort per-topic keyword fetch.

    Returns ``[]`` on any failure rather than raising -- one topic's
    keywords being unavailable should not abort the whole ingestion; the
    adapter already tolerates an empty keyword list for a topic (it falls
    back to a synthetic ``topic_{id}`` label).
    """
    url = f"{base_url.rstrip('/')}/topics/{topic_id}/keywords"
    try:
        resp = requests.get(url, params={"run_id": run_id}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        logger.warning("topic_foundry_keywords_fetch_failed topic_id=%s error=%s", topic_id, exc)
        return []
    except ValueError as exc:
        logger.warning("topic_foundry_keywords_invalid_json topic_id=%s error=%s", topic_id, exc)
        return []

    keywords = payload.get("keywords") if isinstance(payload, dict) else None
    if not isinstance(keywords, list):
        return []
    return [str(k) for k in keywords if isinstance(k, (str, int, float))]


def list_datasets(base_url: str, *, timeout: float = DEFAULT_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Return every ``DatasetSpec`` dict topic-foundry currently has.

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    An empty list (no datasets yet) is not an error.
    """
    url = f"{base_url.rstrip('/')}/datasets"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_datasets_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_datasets_invalid_json: {exc}") from exc

    datasets = payload.get("datasets") if isinstance(payload, dict) else None
    if datasets is None:
        raise TopicFoundryClientError("topic_foundry_datasets_malformed_response")
    return [d for d in datasets if isinstance(d, dict)]


def list_models(base_url: str, *, timeout: float = DEFAULT_TIMEOUT_SEC) -> list[dict[str, Any]]:
    """Return every ``ModelSummary`` dict topic-foundry currently has.

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    An empty list (no models yet) is not an error.
    """
    url = f"{base_url.rstrip('/')}/models"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_models_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_models_invalid_json: {exc}") from exc

    models = payload.get("models") if isinstance(payload, dict) else None
    if models is None:
        raise TopicFoundryClientError("topic_foundry_models_malformed_response")
    return [m for m in models if isinstance(m, dict)]


def create_dataset(
    base_url: str, payload: dict[str, Any], *, timeout: float = DEFAULT_TIMEOUT_SEC
) -> dict[str, Any]:
    """Create a topic-foundry dataset (``DatasetCreateRequest`` shape).

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    Returns the raw ``DatasetCreateResponse`` dict (``dataset_id``, ``created_at``).
    """
    url = f"{base_url.rstrip('/')}/datasets"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_create_dataset_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_create_dataset_invalid_json: {exc}") from exc


def create_model(
    base_url: str, payload: dict[str, Any], *, timeout: float = DEFAULT_TIMEOUT_SEC
) -> dict[str, Any]:
    """Create a topic-foundry model (``ModelCreateRequest`` shape).

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    Returns the raw ``ModelCreateResponse`` dict (``model_id``, ``created_at``).
    """
    url = f"{base_url.rstrip('/')}/models"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_create_model_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_create_model_invalid_json: {exc}") from exc


# Census calls hit topic-foundry while the mill may already be loaded; the
# default 5s list timeout is too tight then (Orion PR #4420 R3) and would
# mis-label a busy host as ``active_runs_census_unavailable``.
ACTIVE_RUNS_TIMEOUT_SEC = 15.0


def list_runs(
    base_url: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    model_name: str | None = None,
    limit: int = 50,
    offset: int = 0,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> tuple[list[dict[str, Any]], int]:
    """``GET /runs?format=wrapped`` -- returns ``(items, total)``.

    Always requests wrapped ``RunListPage`` and **requires** the ``items`` key.
    Accepting an unwrapped ``runs`` body when wrapped was asked for is the same
    "shape miss looks idle" failure Orion caught in PR #4420 R2/R3.

    Raises ``TopicFoundryClientError`` on network/HTTP/parse failure, wrong
    shape, or a truncated page (``total > len(items)`` for this request's
    window -- caller must page or treat as incomplete census).
    """
    url = f"{base_url.rstrip('/')}/runs"
    page_limit = max(1, min(int(limit), 200))
    params: dict[str, Any] = {
        "format": "wrapped",
        "limit": page_limit,
        "offset": max(0, int(offset)),
    }
    if status:
        params["status"] = status
    if stage:
        params["stage"] = stage
    if model_name:
        params["model_name"] = model_name
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_list_runs_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_list_runs_invalid_json: {exc}") from exc
    if not isinstance(payload, dict) or "items" not in payload:
        raise TopicFoundryClientError("topic_foundry_list_runs_unexpected_shape")
    rows = payload["items"]
    if not isinstance(rows, list):
        raise TopicFoundryClientError("topic_foundry_list_runs_unexpected_shape")
    items = [r for r in rows if isinstance(r, dict)]
    raw_total = payload.get("total")
    try:
        total = int(raw_total) if raw_total is not None else len(items)
    except (TypeError, ValueError) as exc:
        raise TopicFoundryClientError("topic_foundry_list_runs_unexpected_shape") from exc
    # This page window is incomplete relative to the request limit: more rows
    # exist than we received. Fail closed so the census cannot look idle.
    if total > (params["offset"] + len(items)) and len(items) < page_limit:
        raise TopicFoundryClientError(
            f"topic_foundry_list_runs_truncated total={total} got={len(items)} "
            f"offset={params['offset']} limit={page_limit}"
        )
    return items, total


def list_active_runs(
    base_url: str, *, timeout: float = ACTIVE_RUNS_TIMEOUT_SEC
) -> list[dict[str, Any]]:
    """Queued + running runs across every model (the shared vector-host mill).

    Pages each status until ``total`` is covered (cap 200 rows/status) so a
    busy host with >50 active rows cannot hide the mill holder off-page.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    page_limit = 50
    max_rows_per_status = 200
    for status in ("queued", "running"):
        offset = 0
        while offset < max_rows_per_status:
            items, total = list_runs(
                base_url,
                status=status,
                limit=page_limit,
                offset=offset,
                timeout=timeout,
            )
            for row in items:
                run_id = str(row.get("run_id") or "")
                if run_id and run_id in seen:
                    continue
                if run_id:
                    seen.add(run_id)
                out.append(row)
            offset += len(items)
            if offset >= total or not items:
                break
            if offset >= max_rows_per_status and total > max_rows_per_status:
                raise TopicFoundryClientError(
                    f"topic_foundry_list_active_runs_overflow status={status} total={total}"
                )
    return out


def trigger_training_run(
    base_url: str,
    *,
    model_id: str,
    dataset_id: str,
    start_at: str,
    end_at: str,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """``POST /runs/train`` (``RunTrainRequest`` shape) -- starts training as a
    background task on topic-foundry's side and returns immediately with
    ``{"run_id": ..., "status": "queued"}`` (or an existing run's id/status
    if topic-foundry's own ``spec_hash`` dedup finds an identical
    dataset+model+window run already exists -- see
    ``services/orion-topic-foundry/app/routers/runs.py::train_run_endpoint``,
    not duplicated here).

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    """
    url = f"{base_url.rstrip('/')}/runs/train"
    payload = {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "start_at": start_at,
        "end_at": end_at,
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code == 409:
            try:
                body = resp.json()
            except ValueError as exc:
                raise TopicFoundryClientError(
                    f"topic_foundry_train_trigger_failed: 409 with non-JSON body: {exc}"
                ) from exc
            detail = body.get("detail", body) if isinstance(body, dict) else {}
            if isinstance(detail, dict) and str(detail.get("reason") or "") == "vector_host_busy":
                raise TopicFoundryMillBusyError(detail)
            raise TopicFoundryClientError(
                f"topic_foundry_train_trigger_failed: 409 detail={detail!r}"
            )
        resp.raise_for_status()
        return resp.json()
    except TopicFoundryMillBusyError:
        raise
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_train_trigger_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_train_trigger_invalid_json: {exc}") from exc


def trigger_enrichment_for_run(
    base_url: str,
    run_id: str,
    *,
    limit: Optional[int] = None,
    force: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """``POST /runs/{run_id}/enrich`` (``RunEnrichRequest`` shape) -- added
    2026-07-28. Enrichment (and, as a same-request side effect on
    topic-foundry's side, typed KG edge generation -- see
    ``app/services/enrichment.py::_run_enrichment``'s trailing
    ``_generate_edges`` call) runs as a background task on topic-foundry's
    side; this returns as soon as it's queued, with the run's *pre-call*
    enriched/failed counts (not the completed result -- topic-foundry's own
    response model reflects state at request time, same as
    ``trigger_training_run`` above).

    ``force=False`` (the default) only enriches segments with no prior
    enrichment (``enriched_at IS NULL`` server-side) -- safe to call on every
    scheduler tick without re-processing already-enriched segments.

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure.
    """
    url = f"{base_url.rstrip('/')}/runs/{run_id}/enrich"
    payload: dict[str, Any] = {"force": force}
    if limit is not None:
        payload["limit"] = limit
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_enrich_trigger_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_enrich_trigger_invalid_json: {exc}") from exc


def fetch_segments_for_run(
    base_url: str,
    run_id: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Return the raw ``SegmentRecord`` dicts for ``run_id`` (``GET /segments``,
    ``format=wrapped`` for the paginated ``SegmentListPage`` shape,
    ``include_bounds=True`` so each item carries ``start_at``/``end_at``).

    Raises ``TopicFoundryClientError`` on any network/HTTP/parse failure or a
    response missing the expected ``items`` list. An empty ``items`` list (a
    real run with zero segments) is not an error -- returns ``[]``.

    ``limit`` is capped by the API itself at 1000 (``ge=1, le=1000`` on
    ``GET /segments``); this function's own default matches that ceiling
    since the caller (segment_topic_map construction) wants the whole run's
    segments, not a page. No pagination loop -- a run with more than 1000
    segments silently only gets co-occurrence built from the first 1000
    (API's default `sort_by=created_at, sort_dir=desc`, a near-arbitrary
    subset for same-run segments). Logs a warning (not silent) when the
    response's own `total` exceeds what was fetched, so this is at least
    visible in logs even though nothing here backfills the rest via
    pagination.
    """
    url = f"{base_url.rstrip('/')}/segments"
    try:
        resp = requests.get(
            url,
            params={"run_id": run_id, "format": "wrapped", "include_bounds": True, "limit": limit},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_segments_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_segments_invalid_json: {exc}") from exc

    items = payload.get("items") if isinstance(payload, dict) else None
    if items is None:
        raise TopicFoundryClientError("topic_foundry_segments_malformed_response")
    result = [item for item in items if isinstance(item, dict)]

    total = payload.get("total") if isinstance(payload, dict) else None
    if isinstance(total, int) and total > len(result):
        logger.warning(
            "topic_foundry_segments_truncated run_id=%s fetched=%s total=%s limit=%s -- "
            "segment_topic_map co-occurrence will only reflect the fetched subset",
            run_id,
            len(result),
            total,
            limit,
        )

    return result


# Mirrors GET /kg/edges's own API ceiling (`ge=1, le=500` on the route).
MAX_KG_EDGES_LIMIT = 500


def fetch_mention_edges_for_run(
    base_url: str,
    run_id: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    limit: int = MAX_KG_EDGES_LIMIT,
) -> list[dict[str, Any]]:
    """Return `KgEdgeRecord` dicts for `run_id` filtered to `predicate=mentions`
    (`GET /kg/edges`) -- topic-foundry's real, LLM-enriched entity-mention
    triples, added 2026-07-28 to feed `EntityNodeV1` construction in
    `orion.substrate.adapters.topic_foundry.map_topic_foundry_run_to_substrate`
    (see that module's docstring for why: the old `orion:kg:edge:ingest.v1`
    bus publish this data used to go out on had zero live consumers).

    Same degrade-not-abort contract as `fetch_segments_for_run`: raises
    `TopicFoundryClientError` on network/HTTP/parse failure or a malformed
    response; an empty `items` list (a real run with zero mentions) is not an
    error. No pagination loop -- `limit` matches the API's own ceiling, so a
    run with more than 500 mention edges only gets the first page (API's
    default `sort_by=created_at, sort_dir=desc` -- no `total` field on this
    endpoint to compare against, unlike `/segments`, so truncation here is
    silent by construction, not just by omission).
    """
    url = f"{base_url.rstrip('/')}/kg/edges"
    try:
        resp = requests.get(
            url,
            params={"run_id": run_id, "predicate": "mentions", "limit": limit},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise TopicFoundryClientError(f"topic_foundry_kg_edges_request_failed: {exc}") from exc
    except ValueError as exc:
        raise TopicFoundryClientError(f"topic_foundry_kg_edges_invalid_json: {exc}") from exc

    items = payload.get("items") if isinstance(payload, dict) else None
    if items is None:
        raise TopicFoundryClientError("topic_foundry_kg_edges_malformed_response")
    return [item for item in items if isinstance(item, dict)]


def fetch_run_topics_and_keywords(
    base_url: str,
    *,
    model_name: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_topics_for_keywords: int = MAX_TOPICS_FOR_KEYWORDS,
) -> dict[str, Any]:
    """Orchestrate the 3-call sequence: latest run -> topics -> per-topic keywords.

    ``model_name``, when given, scopes "latest run" to that model only --
    see ``fetch_latest_completed_run``'s docstring for why this matters
    whenever more than one model exists in topic-foundry.

    Raises ``TopicFoundryClientError`` only for the two calls that make the
    whole result unusable (no completed run, or the topics list itself is
    unreachable/malformed). Individual keyword-fetch failures degrade to an
    empty keyword list for that topic (see ``fetch_keywords_for_topic``)
    rather than aborting the run.

    Returns:
        ``{"run_id": str, "run": dict, "topics": list[dict], "keywords_by_topic": {int: [str]}}``
    """
    run = fetch_latest_completed_run(base_url, model_name=model_name, timeout=timeout)
    run_id = str(run["run_id"])
    topics = fetch_topics_for_run(base_url, run_id, timeout=timeout)

    real_topic_ids: list[int] = []
    for item in topics:
        raw_topic_id = item.get("topic_id")
        try:
            topic_id = int(raw_topic_id)
        except (TypeError, ValueError):
            continue
        if topic_id == OUTLIER_TOPIC_ID:
            continue
        real_topic_ids.append(topic_id)

    keywords_by_topic: dict[int, list[str]] = {}
    for topic_id in real_topic_ids[:max_topics_for_keywords]:
        keywords_by_topic[topic_id] = fetch_keywords_for_topic(base_url, run_id, topic_id, timeout=timeout)

    return {
        "run_id": run_id,
        "run": run,
        "topics": topics,
        "keywords_by_topic": keywords_by_topic,
    }
