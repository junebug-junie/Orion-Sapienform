from __future__ import annotations

import functools
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, text

logger = logging.getLogger("orion.substrate.felt_state_reader")

LIVED_ANSWERS_CTX_KEY = "orion_lived_answers"
CONCEPT_PAGE_TITLES_CTX_KEY = "orion_concept_page_titles"
# Set True on ctx when the lived-answers read FAILED (error, not "no rows"), so
# the turn's projection log says "read_failed" instead of "no answers" (#4119).
LIVED_ANSWERS_READ_FAILED_KEY = "orion_lived_answers_read_failed"
# The exception type of the last failed read (e.g. "ProgrammingError", "FileNotFoundError"), so a
# grant wall or a missing seed file never reads as "Orion has nothing to say" (PR #4326 review, Q5).
LIVED_ANSWERS_READ_ERROR_KEY = "orion_lived_answers_read_error"
# Per-lane read failure reasons (e.g. {"attention_broadcast": "permission_denied"}) stamped on ctx
# whenever a lane query raises, so callers and traces can separate failure from empty rows (#5634).
FELT_STATE_READ_FAILURES_CTX_KEY = "felt_state_read_failures"
_LIVED_ANSWERS_CACHE_TTL_SEC = 300
# A failed read is retried after this long, not after the full cache TTL.
_LIVED_ANSWERS_FAIL_RETRY_SEC = 30
_LIVED_ANSWERS_MAX_AGE_SEC = 30 * 86400

_TRUTHY = {"1", "true", "yes", "on"}

_DEFAULT_MAX_AGE_SEC = 120


@dataclass(frozen=True)
class LaneSpec:
    ctx_key: str
    table: str
    payload_col: str
    ts_col: str
    projection_id: str | None
    max_age_sec: int | None = None
    # Optional extra WHERE (no leading `WHERE`/`AND`), for lanes that pick a
    # row by something other than projection_id. Constant SQL from this
    # module only -- never interpolated from ctx.
    where_sql: str | None = None
    # How long a fetched payload is reused before re-querying. Defaults to
    # `max_age_sec`; separate for lanes whose ROW may be days old and still
    # valid but whose cache should still refresh within minutes.
    cache_ttl_sec: int | None = None
    # When set, a row older than max_age is not silently dropped: ctx[stale_ctx_key] gets
    # {"age_days": <float>} so the turn can say the row was stale, not absent (voice note).
    stale_ctx_key: str | None = None
    # Optional custom ORDER BY clause (no leading `ORDER BY`). Defaults to `{ts_col} DESC`.
    order_by_sql: str | None = None


LATEST_REVERIE_QUESTION_CTX_KEY = "latest_reverie_question"

_LANES: tuple[LaneSpec, ...] = (
    # self_state lane removed 2026-07-22, SelfStateV1 burn
    # (docs/superpowers/specs/2026-07-22-self-state-phi-endo-origination-burn-
    # spec.md): substrate_self_state no longer has a producer.
    LaneSpec(
        ctx_key="execution_trajectory_projection",
        table="substrate_execution_trajectory_projection",
        payload_col="projection_json",
        ts_col="generated_at",
        projection_id="active_execution_trajectory",
    ),
    LaneSpec(
        ctx_key="transport_bus_projection",
        table="substrate_transport_bus_projection",
        payload_col="projection_json",
        ts_col="updated_at",
        projection_id="active_transport_bus_projection",
    ),
    LaneSpec(
        ctx_key="active_node_pressure_projection",
        table="substrate_active_node_pressure_projection",
        payload_col="projection_json",
        ts_col="generated_at",
        projection_id="active_node_pressure_projection",
    ),
    LaneSpec(
        ctx_key="attention_broadcast",
        table="substrate_attention_broadcast_projection",
        payload_col="projection_json",
        ts_col="generated_at",
        projection_id="substrate.attention.broadcast.v1",
    ),
    LaneSpec(
        ctx_key="episode_summary",
        table="substrate_episode_summaries",
        payload_col="episode_json",
        ts_col="created_at",
        projection_id=None,
        max_age_sec=1800,
    ),
    LaneSpec(
        ctx_key="curiosity_signals",
        table="substrate_endogenous_curiosity_candidates",
        payload_col="candidates_json",
        ts_col="generated_at",
        projection_id=None,
        # 2× the substrate-runtime curiosity tick (60s) so the lane can
        # actually observe a fresh candidate row between writes.
        max_age_sec=120,
    ),
    # Orion's current self (self:definition, self:showing:chat, self:body) is NOT a LaneSpec here:
    # it is hydrated through the one shared reader (orion/self_state/reader.py::SelfStateReader)
    # so old rows are stated as old instead of dropped, text is never cut, and read failures follow
    # the 3-step fallback (fresh -> last-good marked -> "my self record could not be read").
    # Orion's core page "who Juniper is to me" (orion/memory/pages/juniper.py), folded nightly by
    # orion-durable-runs. Read by cortex-exec's grounding capsule (core_pages) into the harness
    # RELATIONSHIP slot. A page stays current until the next fold replaces it, so the row may be
    # old; a year bounds a page nothing has refreshed. Cache refreshes every 5 min.
    # A full hydrate (lanes=None) reads this lane whatever ORION_CORE_PAGES_ENABLED says (this reader
    # has no per-lane flags): the flag gates USE, in cortex-exec's core_pages_for_ctx, not the read.
    # With the flag off the ctx key may be present (and listed in CONTEXT PROVENANCE) but no prompt
    # renders the page.
    LaneSpec(
        ctx_key="orion_core_page_juniper",
        table="self_concept_history",
        payload_col=(
            "json_build_object('entry_id', entry_id, 'concept_id', concept_id, 'content', content, "
            "'version', version, 'evidence_refs', evidence_refs, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=365 * 86400,
        where_sql="concept_id = 'page:juniper' AND produced_by = 'core_page_fold'",
        cache_ttl_sec=300,
    ),
    # Orion's core page "how I came to be" (orion/memory/pages/origin.py, issue #3462), folded nightly by
    # orion-durable-runs. Read by cortex-exec's grounding capsule (core_pages) into the harness WHO YOU
    # ARE slot, right after the self-definition. Same one-year bound, 5 min cache and flag as page:juniper.
    LaneSpec(
        ctx_key="orion_core_page_origin",
        table="self_concept_history",
        payload_col=(
            "json_build_object('entry_id', entry_id, 'concept_id', concept_id, 'content', content, "
            "'version', version, 'evidence_refs', evidence_refs, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=365 * 86400,
        where_sql="concept_id = 'page:origin' AND produced_by = 'core_page_fold'",
        cache_ttl_sec=300,
    ),
    # Orion's core page "what has mattered lately" (orion/memory/pages/lately.py, issue #3463), folded
    # nightly by orion-durable-runs. Read by cortex-exec's grounding capsule into the harness DURABLE
    # MEMORY slot, above the recall digest. It is about the last two weeks, so a page nothing has
    # refreshed for 21 days (the window plus a week) is not shown. Same 5 min cache and flag as page:juniper.
    LaneSpec(
        ctx_key="orion_core_page_lately",
        table="self_concept_history",
        payload_col=(
            "json_build_object('entry_id', entry_id, 'concept_id', concept_id, 'content', content, "
            "'version', version, 'evidence_refs', evidence_refs, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=21 * 86400,
        where_sql="concept_id = 'page:lately' AND produced_by = 'core_page_fold'",
        cache_ttl_sec=300,
    ),
    # Orion's voice note (voice mirror, docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md):
    # the newest self:lived:lived.voice row Hub mirrored from a self-inquiry run. Rendered whole in WHO
    # YOU ARE after page:origin (cortex-exec core_pages_for_ctx, VOICE_NOTE_RENDER_ENABLED). A note
    # Orion has not renewed in 30 days drops out, so a stale note does not keep steering.
    LaneSpec(
        ctx_key="orion_voice_note",
        table="self_concept_history",
        payload_col=(
            "json_build_object('entry_id', entry_id, 'concept_id', concept_id, 'content', content, "
            "'version', version, 'evidence_refs', evidence_refs, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=30 * 86400,
        where_sql="concept_id = 'self:lived:lived.voice' AND produced_by = 'curiosity_self_inquiry'",
        cache_ttl_sec=300,
        stale_ctx_key="orion_voice_note_stale",
    ),
    # Juniper's fixed anchor lines (orion/memory/pages/anchor.py, issue #3460): one hand-written
    # row, concept_id 'page:anchor', produced_by 'juniper_anchor' (a value no bus producer may
    # publish). Shown first in RELATIONSHIP, above page:juniper. It never goes stale: the bound
    # is ten years so an old anchor still shows. Same 5 min cache and same flag as page:juniper.
    LaneSpec(
        ctx_key="orion_core_page_anchor",
        table="self_concept_history",
        payload_col=(
            "json_build_object('concept_id', concept_id, 'content', content, "
            "'version', version, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=10 * 365 * 86400,
        where_sql="concept_id = 'page:anchor' AND produced_by = 'juniper_anchor'",
        cache_ttl_sec=300,
    ),
    # The newest question a quiet-stretch reverie left and code accepted (reveries that ask, 2026-11-24;
    # replaces the retired narration's latest_reverie_thought lane over substrate_reverie_thought).
    # A reverie runs only when Juniper has been away 45 min or more (the quiet gate), so the old
    # 180 s "fresh" bound would never overlap a chat turn: a question from the last 6 h is shown when
    # she comes back. Cache 2 min, so a new question reaches the next turns quickly.
    LaneSpec(
        ctx_key=LATEST_REVERIE_QUESTION_CTX_KEY,
        table="reverie_question",
        payload_col=(
            "json_build_object('question_id', question_id, 'question', question, 'seed_kind', seed_kind, "
            "'routed_to', routed_to, 'created_at', created_at)"
        ),
        ts_col="created_at",
        projection_id=None,
        max_age_sec=6 * 3600,
        where_sql="question IS NOT NULL AND refused_reason IS NULL AND none_reason IS NULL",
        cache_ttl_sec=120,
    ),
)


def _flag_enabled() -> bool:
    return os.getenv("ENABLE_SUBSTRATE_FELT_STATE_CTX", "false").strip().lower() in _TRUTHY


def _max_age_sec() -> int:
    raw = os.getenv("SUBSTRATE_FELT_STATE_MAX_AGE_SEC", str(_DEFAULT_MAX_AGE_SEC))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_AGE_SEC


def _database_url() -> str:
    """The DSN from the environment. No built-in superuser fallback (issue #5601): a missing
    key fails loudly instead of silently connecting as postgres."""
    url = (
        os.getenv("SUBSTRATE_FELT_STATE_DATABASE_URL", "").strip()
        or os.getenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", "").strip()
    )
    if not url:
        raise RuntimeError(
            "felt_state_reader has no database URL: set SUBSTRATE_FELT_STATE_DATABASE_URL "
            "or ENDOGENOUS_RUNTIME_SQL_DATABASE_URL"
        )
    return url


def _pinned_lived_concept_ids() -> tuple[str, ...]:
    """Seed YAML pinned lived questions -> self_concept_history concept_ids.

    The voice question is left out: its answer renders whole as the voice note, never in the shared
    lived lane (``rendered_lived_concept_ids``). A seed that cannot load raises: the read fails
    loudly (``read_failed`` with the error type), never as an empty lane."""
    from orion.curiosity.self_question_pool import rendered_lived_concept_ids

    return rendered_lived_concept_ids()


def _lived_question_texts() -> dict[str, str]:
    """question_id -> the seed YAML question text. Raises when the seed cannot load."""
    from orion.curiosity.self_question_pool import load_seed_questions

    return {q.question_id: q.text for q in load_seed_questions()}


def _row_recency(row: Any) -> tuple[float, int]:
    """Sort key, newest last: created_at then version. A row without a time sorts oldest."""
    ts = row.get("created_at")
    if isinstance(ts, datetime):
        stamp = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()
    else:
        stamp = float("-inf")
    version = row.get("version")
    return stamp, version if isinstance(version, int) and not isinstance(version, bool) else 0


@functools.lru_cache(maxsize=None)
def _shared_engine(database_url: str) -> Any:
    """One pool per database URL for every reader in the process.

    orion/hub/association.py builds a new reader on every hub chat turn; a
    per-instance create_engine() left each turn's pool (and its connection)
    open until garbage collection.
    """
    return create_engine(database_url, pool_pre_ping=True)


class SubstrateFeltStateReader:
    def __init__(self, *, enabled: bool, database_url: str, max_age_sec: int) -> None:
        self._enabled = enabled
        clean_url = (database_url or "").strip()
        if enabled and not clean_url:
            raise RuntimeError(
                "felt_state_reader has no database URL: set SUBSTRATE_FELT_STATE_DATABASE_URL "
                "or ENDOGENOUS_RUNTIME_SQL_DATABASE_URL"
            )
        self._database_url = clean_url
        self._max_age_sec = max_age_sec
        self._engine = _shared_engine(clean_url) if enabled else None
        from orion.self_state.reader import SelfStateReader

        self._self_reader = SelfStateReader(database_url=clean_url, engine_provider=lambda: self._engine)
        self._cache: dict[str, tuple[Any, float]] = {}
        # ctx_key -> (row age in seconds when seen, monotonic time seen), for lanes with stale_ctx_key.
        self._stale: dict[str, tuple[float, float]] = {}
        # ctx_keys whose last read raised. Cleared by the next read that succeeds.
        # While set, stale markers say read_failed and felt_state_read_failures records the reason.
        self._read_failed: set[str] = set()
        self._read_failure_reason: dict[str, str] = {}
        self._lived_read_failed_at: float | None = None
        self._lived_read_error: str = ""
        self._positions: tuple[dict[str, Any], float] | None = None  # (payload, monotonic time it is good until)
        self._concept_titles_failed_at: float | None = None

    def _fetch_lived_answers(self) -> list[dict[str, Any]] | None:
        """Latest row per pinned lived concept_id, each paired with its gist, or None when nothing
        to serve.

        One query reads the answer lineages and the gist lineages (``self:lived_gist:<qid>``) by an
        exact ``IN`` list, never ``LIKE``. Each answer dict carries ``entry_id``, ``question_text``
        (seed YAML), ``gist`` ("" unless current), ``gist_state`` and ``gist_entry_id``; the gist
        pairing is ``current_gist`` (orion/curiosity/self_inquiry.py): only the newest gist row
        counts, and only when it names this answer's entry id. Seed-YAML order."""
        if self._engine is None:
            return None
        concept_ids = _pinned_lived_concept_ids()
        if not concept_ids:
            return None
        from orion.curiosity.self_inquiry import (
            GIST_STATE_CURRENT,
            current_gist,
            gist_row_written_by,
            lived_gist_concept_id,
        )

        qid_by_concept = {cid: cid.removeprefix("self:lived:") for cid in concept_ids}
        gist_concept_by_qid = {qid: lived_gist_concept_id(qid) for qid in qid_by_concept.values()}
        all_ids = list(concept_ids) + list(gist_concept_by_qid.values())
        placeholders = ", ".join(f":cid{i}" for i in range(len(all_ids)))
        params = {f"cid{i}": cid for i, cid in enumerate(all_ids)}
        query = text(
            # Newest row per concept only: an answer uses its newest row, and the gist pairing
            # (`current_gist`) reads only the newest gist-lineage row.
            "SELECT DISTINCT ON (concept_id) concept_id, entry_id, content, evidence_refs, created_at, version "
            "FROM self_concept_history "
            f"WHERE concept_id IN ({placeholders}) "
            "AND produced_by = 'curiosity_self_inquiry' "
            "ORDER BY concept_id, created_at DESC NULLS LAST, version DESC"
        )
        with self._engine.connect() as conn:
            rows = conn.execute(query, params).mappings().all()
        if not rows:
            return None
        gist_rows: dict[str, list[Any]] = {cid: [] for cid in gist_concept_by_qid.values()}
        latest_by_concept: dict[str, dict[str, Any]] = {}
        now = datetime.now(timezone.utc)
        for row in rows:
            concept_id = str(row.get("concept_id") or "")
            if concept_id in gist_rows:
                # A plain dict: the pairing helpers read refs off a dict (a SQLAlchemy RowMapping is
                # not one, and attribute access on it finds nothing).
                gist_rows[concept_id].append(dict(row))
                continue
            if concept_id not in qid_by_concept or concept_id in latest_by_concept:
                continue
            ts = row.get("created_at")
            if ts is None:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age = (now - ts).total_seconds()
            if age > _LIVED_ANSWERS_MAX_AGE_SEC:
                continue
            question_id = qid_by_concept[concept_id]
            evidence = row.get("evidence_refs")
            if not isinstance(evidence, list):
                evidence = []
            latest_by_concept[concept_id] = {
                "question_id": question_id,
                "entry_id": str(row.get("entry_id") or ""),
                "content": str(row.get("content") or ""),
                "evidence_refs": [str(v) for v in evidence],
                "created_at": ts.isoformat(),
                "version": row.get("version"),
            }
        if not latest_by_concept:
            return None
        texts = _lived_question_texts()
        for answer in latest_by_concept.values():
            qid = answer["question_id"]
            lineage = sorted(gist_rows[gist_concept_by_qid[qid]], key=_row_recency, reverse=True)
            state, newest = current_gist(answer["entry_id"], lineage)
            current = state == GIST_STATE_CURRENT
            answer["question_text"] = texts.get(qid, "")
            answer["gist"] = str(newest.get("content") or "").strip() if current else ""
            answer["gist_state"] = state
            answer["gist_entry_id"] = str(newest.get("entry_id") or "") if current else ""
            answer["gist_written_by"] = gist_row_written_by(newest) if current else ""
        return [latest_by_concept[cid] for cid in concept_ids if cid in latest_by_concept]

    def _hydrate_lived_answers(self, ctx: dict) -> None:
        if ctx.get(LIVED_ANSWERS_CTX_KEY) is not None:
            return
        failed_at = self._lived_read_failed_at
        if failed_at is not None and (time.monotonic() - failed_at) <= _LIVED_ANSWERS_FAIL_RETRY_SEC:
            ctx[LIVED_ANSWERS_READ_FAILED_KEY] = True
            ctx[LIVED_ANSWERS_READ_ERROR_KEY] = self._lived_read_error
            return
        cached = self._cache.get(LIVED_ANSWERS_CTX_KEY)
        if failed_at is None and cached is not None:
            payload, fetched_at = cached
            if (time.monotonic() - fetched_at) <= _LIVED_ANSWERS_CACHE_TTL_SEC:
                if payload is not None:
                    ctx[LIVED_ANSWERS_CTX_KEY] = payload
                return
        try:
            payload = self._fetch_lived_answers()
        except Exception as exc:
            from orion.postgres.dsn import is_permission_denied, is_statement_timeout

            sqlstate = "42501" if is_permission_denied(exc) else ("57014" if is_statement_timeout(exc) else "other")
            logger.warning(
                "felt-state lived answers read failed sqlstate=%s err=%s; retry in %ss",
                sqlstate, type(exc).__name__, _LIVED_ANSWERS_FAIL_RETRY_SEC, exc_info=True,
            )
            self._lived_read_failed_at = time.monotonic()
            self._lived_read_error = type(exc).__name__
            self._cache.pop(LIVED_ANSWERS_CTX_KEY, None)
            ctx[LIVED_ANSWERS_READ_FAILED_KEY] = True
            ctx[LIVED_ANSWERS_READ_ERROR_KEY] = self._lived_read_error
            return
        self._lived_read_failed_at = None
        if payload is None:
            self._cache[LIVED_ANSWERS_CTX_KEY] = (None, time.monotonic())
            return
        ctx[LIVED_ANSWERS_CTX_KEY] = payload
        self._cache[LIVED_ANSWERS_CTX_KEY] = (payload, time.monotonic())

    def _fetch_concept_page_titles(self) -> list[str] | None:
        """Active guarded concept-page slugs, titles only. None when the engine is off.

        Fail-open if ``memory_page_status`` is not migrated yet: treat every ``page:concept:*``
        row as active. Scratch wiki pages are files, never rows here.
        """
        if self._engine is None:
            return None
        sql_with_status = (
            "SELECT DISTINCT ON (h.concept_id) h.concept_id "
            "FROM self_concept_history h "
            "LEFT JOIN memory_page_status st ON st.concept_id = h.concept_id "
            "WHERE h.concept_id LIKE 'page:concept:%' "
            "AND coalesce(st.status, 'active') <> 'archived' "
            "ORDER BY h.concept_id, h.version DESC"
        )
        sql_no_status = (
            "SELECT DISTINCT ON (concept_id) concept_id "
            "FROM self_concept_history "
            "WHERE concept_id LIKE 'page:concept:%' "
            "ORDER BY concept_id, version DESC"
        )
        try:
            with self._engine.connect() as conn:
                rows = conn.execute(text(sql_with_status)).mappings().all()
        except Exception as exc:
            err = f"{type(exc).__name__} {exc}".lower()
            missing_status = "memory_page_status" in err and (
                "does not exist" in err or "undefinedtable" in err
            )
            if not missing_status:
                raise
            with self._engine.connect() as conn:
                rows = conn.execute(text(sql_no_status)).mappings().all()
        titles: list[str] = []
        for row in rows:
            cid = str(row.get("concept_id") or "")
            if cid.startswith("page:concept:") and len(cid) > len("page:concept:"):
                titles.append(cid[len("page:concept:"):])
        return titles

    def _hydrate_concept_page_titles(self, ctx: dict) -> None:
        if ctx.get(CONCEPT_PAGE_TITLES_CTX_KEY) is not None:
            return
        failed_at = self._concept_titles_failed_at
        if failed_at is not None and (time.monotonic() - failed_at) <= _LIVED_ANSWERS_FAIL_RETRY_SEC:
            return
        cached = self._cache.get(CONCEPT_PAGE_TITLES_CTX_KEY)
        if failed_at is None and cached is not None:
            payload, fetched_at = cached
            if (time.monotonic() - fetched_at) <= _LIVED_ANSWERS_CACHE_TTL_SEC:
                if payload is not None:
                    ctx[CONCEPT_PAGE_TITLES_CTX_KEY] = payload
                return
        try:
            payload = self._fetch_concept_page_titles()
        except Exception as exc:
            logger.warning(
                "felt-state concept page titles read failed err=%s",
                type(exc).__name__, exc_info=True,
            )
            self._concept_titles_failed_at = time.monotonic()
            self._cache.pop(CONCEPT_PAGE_TITLES_CTX_KEY, None)
            return
        self._concept_titles_failed_at = None
        if payload is None:
            self._cache[CONCEPT_PAGE_TITLES_CTX_KEY] = (None, time.monotonic())
            return
        ctx[CONCEPT_PAGE_TITLES_CTX_KEY] = payload
        self._cache[CONCEPT_PAGE_TITLES_CTX_KEY] = (payload, time.monotonic())

    def _hydrate_positions(self, ctx: dict) -> None:
        """The positions that are *mine* (orion/curiosity/wonder_mine.py). A failed read is a payload that says so."""
        from orion.curiosity.wonder_mine import MEETINGS_SQL, STANDS_SQL, mine_from_rows
        from orion.curiosity.wonder_shown import POSITIONS_CTX_KEY, chat_payload, read_failed_payload

        if ctx.get(POSITIONS_CTX_KEY) is not None:
            return
        if self._positions is None or time.monotonic() > self._positions[1]:
            try:
                with self._engine.connect() as conn:
                    stands, meetings = (conn.execute(text(sql), {}).mappings().all() for sql in (STANDS_SQL, MEETINGS_SQL))
                payload, keep = chat_payload(mine_from_rows(stands, meetings, now=datetime.now(timezone.utc))), _LIVED_ANSWERS_CACHE_TTL_SEC
            except Exception as exc:  # noqa: BLE001 -- said in the prompt, never "Orion holds nothing"
                logger.warning("felt-state positions read failed err=%s", type(exc).__name__, exc_info=True)
                payload, keep = read_failed_payload(type(exc).__name__), _LIVED_ANSWERS_FAIL_RETRY_SEC
            self._positions = (payload, time.monotonic() + keep)
        ctx[POSITIONS_CTX_KEY] = dict(self._positions[0])

    def _fetch_lane(self, lane: LaneSpec) -> tuple[Any, datetime] | None:
        if self._engine is None:
            return None
        if lane.projection_id is None:
            where = f"WHERE {lane.where_sql} " if lane.where_sql else ""
            order_by = lane.order_by_sql or f"{lane.ts_col} DESC"
            query = text(
                f"SELECT {lane.payload_col} AS payload, {lane.ts_col} AS ts "
                f"FROM {lane.table} "
                f"{where}"
                f"ORDER BY {order_by} LIMIT 1"
            )
            params: dict[str, Any] = {}
        else:
            query = text(
                f"SELECT {lane.payload_col} AS payload, {lane.ts_col} AS ts "
                f"FROM {lane.table} "
                f"WHERE projection_id = :pid"
            )
            params = {"pid": lane.projection_id}
        with self._engine.connect() as conn:
            row = conn.execute(query, params).mappings().first()
        if row is None:
            return None
        return (row.get("payload"), row.get("ts"))

    def _mark_stale(self, ctx: dict, lane: LaneSpec) -> None:
        """Write the lane's marker. Three shapes (Orion's review of PR #4346, Q3 and Q4):
        ``{"age_days": N}`` the newest row is older than max_age (age as seen at the last good read
        plus time since); ``{"age_days": N, "estimated": True, "read_failed": True}`` the last read
        failed after a stale row was seen, so N is extrapolated, not read; ``{"read_failed": True}``
        the last read failed and no row was ever seen. Nothing is written after a clean miss."""
        failed = lane.ctx_key in self._read_failed
        if failed:
            reason = self._read_failure_reason.get(lane.ctx_key, "error")
            failures = ctx.get(FELT_STATE_READ_FAILURES_CTX_KEY)
            if not isinstance(failures, dict):
                failures = {}
                ctx[FELT_STATE_READ_FAILURES_CTX_KEY] = failures
            failures[lane.ctx_key] = reason
        if not lane.stale_ctx_key:
            return
        seen = self._stale.get(lane.ctx_key)
        if seen is None:
            if failed:
                ctx[lane.stale_ctx_key] = {
                    "read_failed": True,
                    "reason": self._read_failure_reason.get(lane.ctx_key, "error"),
                }
            return
        age, at = seen
        marker: dict[str, Any] = {"age_days": round((age + time.monotonic() - at) / 86400, 1)}
        if failed:
            marker["estimated"] = True
            marker["read_failed"] = True
            marker["reason"] = self._read_failure_reason.get(lane.ctx_key, "error")
        ctx[lane.stale_ctx_key] = marker

    def _remember_miss(self, lane: LaneSpec) -> None:
        """Negative cache, ONLY for lanes that declare their own `cache_ttl_sec`.

        A lane whose expected steady state is "no row yet" (the self-definition
        lane until the first self-inquiry run lands) would otherwise re-query
        on every chat turn and gate tick, because a miss never reached the
        cache. Lanes without an explicit TTL keep the old behaviour on purpose:
        their max_age doubles as their cache TTL, and remembering a miss for
        `curiosity_signals`' 120s would delay a fresh candidate by that long.
        """
        if lane.cache_ttl_sec is None:
            return
        self._cache[lane.ctx_key] = (None, time.monotonic())

    def hydrate(self, ctx: dict, *, lanes: tuple[str, ...] | None = None) -> None:
        """Hydrate every lane, or only the ctx_keys named in `lanes`.

        The subset form exists for callers on the quick lane, which must not
        pay eight blocking SELECTs for one key (review finding on PR #2169).

        ``orion_positions`` is read only when it is named: a caller that wants every lane is not chat."""
        from orion.curiosity.wonder_mine import positions_open
        from orion.curiosity.wonder_shown import POSITIONS_CTX_KEY
        from orion.self_state.reader import (
            CURRENT_SELF_CTX_KEYS,
            READ_ERROR_OTHER,
            READ_ERROR_READER_OFF,
            SELF_DEFINITION_CONCEPT_ID,
            SELF_DEFINITION_CTX_KEY,
            reader_off_definition_payload,
        )

        want_definition = (lanes is None or SELF_DEFINITION_CTX_KEY in lanes) and ctx.get(SELF_DEFINITION_CTX_KEY) is None
        if not self._enabled:
            # A lane that reports its own staleness also reports that the reader is off, so a
            # disabled reader never reads as "no note" (Orion's review of PR #4346, Q3).
            for lane in _LANES:
                if lane.stale_ctx_key and (lanes is None or lane.ctx_key in lanes):
                    ctx.setdefault(lane.stale_ctx_key, {"reader_off": True})
            # Same for Orion's self-definition: an off reader says so in chat and in provenance,
            # instead of leaving WHO YOU ARE silently without it (PR #5577, round 3, Q4).
            if want_definition:
                logger.warning(
                    "self_state_read_failed concept_id=%s kind=%s err=%s",
                    SELF_DEFINITION_CONCEPT_ID, READ_ERROR_READER_OFF, "felt_state_reader_disabled",
                )
                ctx[SELF_DEFINITION_CTX_KEY] = reader_off_definition_payload(READ_ERROR_READER_OFF)
            _hydrate_operational_self(ctx, lanes)
            return

        requested_self = (
            CURRENT_SELF_CTX_KEYS
            if lanes is None
            else tuple(k for k in CURRENT_SELF_CTX_KEYS if k in lanes)
        )
        if requested_self:
            try:
                self._self_reader.hydrate_ctx(ctx, surface="chat", keys=requested_self)
            except Exception as exc:
                # The reader catches every query failure itself; reaching here means something
                # outside the query raised. Stamp it like a read failure, at warning (Q4).
                logger.warning(
                    "self_state_read_failed concept_id=%s kind=%s err=%s",
                    SELF_DEFINITION_CONCEPT_ID, READ_ERROR_OTHER, type(exc).__name__, exc_info=True,
                )
                if want_definition and ctx.get(SELF_DEFINITION_CTX_KEY) is None:
                    ctx[SELF_DEFINITION_CTX_KEY] = reader_off_definition_payload(READ_ERROR_OTHER)
        if lanes is None or CONCEPT_PAGE_TITLES_CTX_KEY in lanes:
            try:
                self._hydrate_concept_page_titles(ctx)
            except Exception as exc:
                logger.warning(
                    "felt-state concept page titles lane failed err=%s",
                    type(exc).__name__, exc_info=True,
                )
        if lanes is None or LIVED_ANSWERS_CTX_KEY in lanes:
            try:
                self._hydrate_lived_answers(ctx)
            except Exception as exc:
                from orion.postgres.dsn import is_permission_denied, is_statement_timeout

                sqlstate = "42501" if is_permission_denied(exc) else ("57014" if is_statement_timeout(exc) else "other")
                logger.warning(
                    "felt-state lived answers lane failed sqlstate=%s err=%s",
                    sqlstate, type(exc).__name__, exc_info=True,
                )
                ctx[LIVED_ANSWERS_READ_FAILED_KEY] = True
                ctx[LIVED_ANSWERS_READ_ERROR_KEY] = type(exc).__name__
        if lanes is not None and POSITIONS_CTX_KEY in lanes and positions_open():
            self._hydrate_positions(ctx)
        for lane in _LANES:
            if lanes is not None and lane.ctx_key not in lanes:
                continue
            try:
                max_age = lane.max_age_sec if lane.max_age_sec is not None else self._max_age_sec
                if ctx.get(lane.ctx_key) is not None:
                    continue
                cached = self._cache.get(lane.ctx_key)
                if cached is not None:
                    payload, fetched_at = cached
                    cache_ttl = lane.cache_ttl_sec if lane.cache_ttl_sec is not None else max_age
                    if (time.monotonic() - fetched_at) <= cache_ttl:
                        # A cached None is a remembered MISS (see below): skip
                        # the query, leave ctx untouched, until the TTL lapses.
                        if payload is not None:
                            ctx[lane.ctx_key] = payload
                        else:
                            self._mark_stale(ctx, lane)
                        continue
                # The remembered stale age is cleared only after a read SUCCEEDS: a failed read
                # (the except below) keeps it, so "could not read" never shows as "no note".
                result = self._fetch_lane(lane)
                self._read_failed.discard(lane.ctx_key)
                self._read_failure_reason.pop(lane.ctx_key, None)
                if result is None:
                    self._stale.pop(lane.ctx_key, None)
                    self._remember_miss(lane)
                    continue
                payload, ts = result
                if ts is None:
                    self._stale.pop(lane.ctx_key, None)
                    self._remember_miss(lane)
                    continue
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - ts).total_seconds()
                if age > max_age:
                    if lane.stale_ctx_key:
                        self._stale[lane.ctx_key] = (age, time.monotonic())
                        self._mark_stale(ctx, lane)
                    self._remember_miss(lane)
                    continue
                self._stale.pop(lane.ctx_key, None)
                ctx[lane.ctx_key] = payload
                self._cache[lane.ctx_key] = (payload, time.monotonic())
            except Exception as exc:
                from orion.postgres.dsn import is_permission_denied, is_statement_timeout

                if is_permission_denied(exc):
                    reason, sqlstate = "permission_denied", "42501"
                elif is_statement_timeout(exc):
                    reason, sqlstate = "timeout", "57014"
                else:
                    reason, sqlstate = "error", "other"
                logger.warning(
                    "felt_state_lane_read_failed lane=%s table=%s reason=%s sqlstate=%s err=%s",
                    lane.ctx_key, lane.table, reason, sqlstate, type(exc).__name__, exc_info=True,
                )
                self._read_failed.add(lane.ctx_key)
                self._read_failure_reason[lane.ctx_key] = reason
                self._mark_stale(ctx, lane)
                # A failing query is a miss too: without this an unreachable DB
                # is re-tried on every turn for lanes that opted into the TTL.
                self._remember_miss(lane)
                continue


_READER: SubstrateFeltStateReader | None = None
# cortex-exec now hydrates from its stance-build worker thread as well as from
# the event loop (identity injection, metacog); without this two first calls
# could each build a reader and leak one SQLAlchemy engine.
_READER_LOCK = threading.Lock()


def _get_reader() -> SubstrateFeltStateReader:
    global _READER
    if _READER is None:
        with _READER_LOCK:
            if _READER is None:
                enabled = _flag_enabled()
                _READER = SubstrateFeltStateReader(
                    enabled=enabled,
                    database_url=_database_url() if enabled else "",
                    max_age_sec=_max_age_sec(),
                )
    return _READER


def _hydrate_operational_self(ctx: dict, lanes: tuple[str, ...] | None) -> None:
    """The live operational self-state is a Redis read, so it does not go away with this Postgres reader."""
    from orion.self_state.operational import OPERATIONAL_SELF_CTX_KEY, read_operational_payload

    if (lanes is None or OPERATIONAL_SELF_CTX_KEY in lanes) and ctx.get(OPERATIONAL_SELF_CTX_KEY) is None:
        ctx[OPERATIONAL_SELF_CTX_KEY] = read_operational_payload()


def _mark_hydrate_unavailable(ctx: dict, *, lanes: tuple[str, ...] | None, exc: BaseException, reason: str) -> None:
    """Stamp explicit failure markers when reader construction itself fails (e.g. missing DSN, #5601)."""
    failures = ctx.get(FELT_STATE_READ_FAILURES_CTX_KEY)
    if not isinstance(failures, dict):
        failures = {}
        ctx[FELT_STATE_READ_FAILURES_CTX_KEY] = failures
    for lane in _LANES:
        if lanes is None or lane.ctx_key in lanes:
            failures[lane.ctx_key] = reason
            if lane.stale_ctx_key:
                ctx.setdefault(lane.stale_ctx_key, {"read_failed": True, "reason": reason})
    if (lanes is None or LIVED_ANSWERS_CTX_KEY in lanes) and ctx.get(LIVED_ANSWERS_CTX_KEY) is None:
        ctx[LIVED_ANSWERS_READ_FAILED_KEY] = True
        ctx[LIVED_ANSWERS_READ_ERROR_KEY] = type(exc).__name__
    try:
        _hydrate_operational_self(ctx, lanes)
        from orion.self_state.reader import (
            READ_ERROR_OTHER,
            SELF_DEFINITION_CONCEPT_ID,
            SELF_DEFINITION_CTX_KEY,
            reader_off_definition_payload,
        )

        if (lanes is None or SELF_DEFINITION_CTX_KEY in lanes) and ctx.get(SELF_DEFINITION_CTX_KEY) is None:
            logger.warning(
                "self_state_read_failed concept_id=%s kind=%s err=%s",
                SELF_DEFINITION_CONCEPT_ID, READ_ERROR_OTHER, type(exc).__name__,
            )
            ctx[SELF_DEFINITION_CTX_KEY] = reader_off_definition_payload(READ_ERROR_OTHER)
    except Exception:
        logger.warning("felt_state_reader failed to mark self_definition unavailable", exc_info=True)


def hydrate_felt_state_ctx(ctx: dict, *, lanes: tuple[str, ...] | None = None) -> None:
    """Public entrypoint. Fail-open: never raises. `lanes` limits the pull to
    those ctx_keys (see `SubstrateFeltStateReader.hydrate`)."""
    if not isinstance(ctx, dict):
        return
    try:
        reader = _get_reader()
    except RuntimeError as exc:
        logger.warning("hydrate_felt_state_ctx unavailable: %s", exc)
        _mark_hydrate_unavailable(ctx, lanes=lanes, exc=exc, reason="no_dsn")
        return
    except Exception as exc:
        logger.warning("hydrate_felt_state_ctx failed", exc_info=True)
        _mark_hydrate_unavailable(ctx, lanes=lanes, exc=exc, reason="error")
        return
    try:
        reader.hydrate(ctx, lanes=lanes)
    except Exception as exc:
        logger.warning("hydrate_felt_state_ctx failed", exc_info=True)
        _mark_hydrate_unavailable(ctx, lanes=lanes, exc=exc, reason="error")
        return


def substrate_felt_state_database_url() -> str:
    """Public URL resolver for Hub association and other felt-state readers."""
    return _database_url()


def substrate_felt_state_max_age_sec() -> int:
    """Public max-age gate (seconds) for projection freshness checks."""
    return _max_age_sec()


def reset_reader_for_tests() -> None:
    global _READER
    _READER = None
