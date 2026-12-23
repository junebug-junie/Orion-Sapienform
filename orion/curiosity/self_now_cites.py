"""Structured cite verification for the ``self.now`` ("Who am I now?") sitting.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 3 (rev 2–5).

Rules enforced here:
  * A counted cite has the form ``kind:id`` split on the first colon (ids may contain colons).
    Only the nine fixed kinds in ``COUNTED_CITE_KINDS`` count. Any other entry in ``evidence`` is
    free text: it stays in the list and does not count.
  * Every counted cite is looked up in Postgres. A cite whose row does not exist — or whose
    ``self_concept_history`` row is not a lived answer (``self:lived:*``), or whose ungranted
    ``orion_day_correction`` id was not shown to this sitting — is removed from the list and logged.
  * UUID columns are validated in Python before querying Postgres so a malformed id is treated as
    missing (dropped and logged), never as a SQL cast error.
  * A lookup failure (DB exception) is NOT a missing record. Each failing lookup is retried; if it
    still fails, ``CiteCheckResult.check_failed`` is True so Hub keeps the draft marked
    "could not be checked", never "no_evidence".
  * A ``moved`` version needs at least one counted cite that opens AND qualifies as independent
    (``CiteCheckResult.has_independent_cite``). Per spec part 3 and issue #5528, the rule is
    **"a record, not prose"** (not "never made by Orion"): either Juniper's words/corrections
    (``episode_memory`` with voice ``juniper_said`` / ``worked_out_together``,
    ``episode_memory_event`` with actor ``juniper``, ``chat_juniper``, ``orion_day_correction``
    recorded in a chat, not one Orion recorded alone) or
    a structured record of a deed, choice, or stored person fact (``grammar_acts``,
    ``personality_choice``, ``person_fact``) counts — even when Orion was the actor or extractor —
    whereas Orion's own free-form prose and self-descriptions (``chat_orion``,
    ``self_concept_history``, or Orion-voiced ``episode_memory``) cannot carry a ``moved`` version
    alone. Plain caveat: this stops pure prose-citing-prose loops, not every self-referential loop
    (for instance ``worked_out_together``, Orion-extracted ``person_fact`` rows, Orion's own deeds
    in ``grammar_acts`` / choices in ``personality_choice``, or Orion's side of an
    ``orion_day_correction``).
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Collection, Mapping, Optional, Sequence

from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE

logger = logging.getLogger("orion.curiosity.self_now_cites")

Fetch = Callable[..., Awaitable[Sequence[Mapping[str, Any]]]]

COUNTED_CITE_KINDS: frozenset[str] = frozenset({
    "episode_memory",
    "episode_memory_event",
    "person_fact",
    "grammar_acts",
    "chat_juniper",
    "chat_orion",
    "self_concept_history",
    "personality_choice",
    "orion_day_correction",
})

_EPISODE_INDEPENDENT_VOICES: frozenset[str] = frozenset({"juniper_said", "worked_out_together"})
_LIVED_CONCEPT_PREFIX = "self:lived:"

# Single-row lookup queries per kind. All bind $1 as the parsed id.
EPISODE_MEMORY_CITE_SQL = "SELECT voice FROM episode_memory WHERE memory_id = $1::uuid LIMIT 1"
EPISODE_MEMORY_EVENT_CITE_SQL = "SELECT actor FROM episode_memory_event WHERE event_id = $1::uuid LIMIT 1"
PERSON_FACT_CITE_SQL = "SELECT 1 AS ok FROM person_fact WHERE fact_id = $1 LIMIT 1"
GRAMMAR_ACTS_CITE_SQL = "SELECT 1 AS ok FROM grammar_acts WHERE act_id = $1 LIMIT 1"
CHAT_JUNIPER_CITE_SQL = (
    f"SELECT 1 AS ok FROM chat_history_log WHERE id = $1 AND ({JUNIPER_TURN_PREDICATE}) LIMIT 1"
)
CHAT_ORION_CITE_SQL = (
    "SELECT 1 AS ok FROM chat_history_log "
    "WHERE id = $1 AND NULLIF(btrim(response), '') IS NOT NULL LIMIT 1"
)
SELF_CONCEPT_HISTORY_CITE_SQL = "SELECT concept_id FROM self_concept_history WHERE entry_id = $1 LIMIT 1"
PERSONALITY_CHOICE_CITE_SQL = "SELECT 1 AS ok FROM personality_choice WHERE choice_id = $1 LIMIT 1"
ORION_DAY_CORRECTION_CITE_SQL = (
    "SELECT chat_correlation_id IS NOT NULL AS in_chat FROM orion_day_correction "
    "WHERE correction_id = $1::uuid LIMIT 1"
)

# Checks whether orion_readonly can directly SELECT orion_scope.orion_day_correction.
# Until that grant is applied live, an orion_day_correction cite only counts when this sitting
# was shown that correction_id in its material (spec part 3, rev 3).
# CASE (not AND) because PostgreSQL does not guarantee left-to-right short-circuit for AND, and
# has_table_privilege raises UndefinedTable when the relation does not exist yet.
DAY_CORRECTION_GRANTED_SQL = (
    "SELECT CASE WHEN to_regclass('orion_scope.orion_day_correction') IS NOT NULL "
    "THEN has_table_privilege('orion_readonly', 'orion_scope.orion_day_correction', 'SELECT') "
    "ELSE false END AS readable"
)


def parse_cite(raw: str) -> Optional[tuple[str, str]]:
    """Split a counted cite into ``(kind, ref_id)`` on the first colon, or ``None`` for free text."""
    text = str(raw or "").strip()
    if ":" not in text:
        return None
    kind, ref_id = text.split(":", 1)
    kind = kind.strip()
    if kind not in COUNTED_CITE_KINDS:
        return None
    return kind, ref_id.strip()


def _is_uuid(value: str) -> bool:
    if not value:
        return False
    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _norm_uuid(value: str) -> str:
    text = str(value or "").strip()
    try:
        return str(uuid.UUID(text))
    except (ValueError, AttributeError, TypeError):
        return text


@dataclass(frozen=True)
class CiteCheckResult:
    #: Evidence list after removing counted cites that did not open (free text preserved).
    kept_evidence: tuple[str, ...] = ()
    #: Counted cites that opened (own words or independent).
    opened_cites: tuple[str, ...] = ()
    #: Counted cites that opened AND qualify as independent records (Juniper's words/corrections or
    #: a structured act/choice/person-fact record, not Orion's prose; can carry a ``moved`` version).
    independent_cites: tuple[str, ...] = ()
    #: ``(cite, reason)`` for every counted cite removed because it did not open or was disallowed.
    dropped_cites: tuple[tuple[str, str], ...] = ()
    #: ``(cite, error)`` for any lookup that failed even after retry.
    failed_lookups: tuple[tuple[str, str], ...] = ()

    @property
    def check_failed(self) -> bool:
        return bool(self.failed_lookups)

    @property
    def has_independent_cite(self) -> bool:
        return bool(self.independent_cites)


async def _fetch_with_retry(
    fetch: Fetch,
    sql: str,
    *args: Any,
    max_attempts: int = 2,
    retry_delay_sec: float = 0.25,
) -> Sequence[Mapping[str, Any]]:
    last_exc: Optional[Exception] = None
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            return await fetch(sql, *args)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < attempts and retry_delay_sec > 0:
                await asyncio.sleep(retry_delay_sec)
    assert last_exc is not None
    raise last_exc


async def verify_self_now_cites(
    evidence: Sequence[str],
    fetch: Fetch,
    *,
    shown_day_correction_ids: Collection[str] = (),
    day_correction_granted: Optional[bool] = None,
    max_attempts: int = 2,
    retry_delay_sec: float = 0.25,
    run_id: str = "",
) -> CiteCheckResult:
    """Verify every counted cite in ``evidence`` against Postgres.

    Returns a ``CiteCheckResult``. Never raises on DB errors: transient errors are retried once and
    still-failing lookups populate ``failed_lookups`` (``check_failed = True``).
    """
    kept: list[str] = []
    opened: list[str] = []
    independent: list[str] = []
    dropped: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []

    shown_dc = {_norm_uuid(x) for x in (shown_day_correction_ids or ()) if str(x or "").strip()}
    dc_granted_cache: Optional[bool] = day_correction_granted

    async def _is_day_correction_granted() -> bool:
        nonlocal dc_granted_cache
        if dc_granted_cache is not None:
            return dc_granted_cache
        rows = await _fetch_with_retry(
            fetch, DAY_CORRECTION_GRANTED_SQL,
            max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
        )
        dc_granted_cache = bool(rows and rows[0].get("readable"))
        return dc_granted_cache

    def _drop(cite: str, reason: str) -> None:
        dropped.append((cite, reason))
        logger.info("self_now_cite_dropped run=%s cite=%r reason=%s", run_id, cite, reason)

    for raw in evidence:
        item = str(raw or "").strip()
        if not item:
            continue
        parsed = parse_cite(item)
        if parsed is None:
            # Free text stays in the list, non-counted.
            kept.append(item)
            continue

        kind, ref_id = parsed
        if not ref_id:
            _drop(item, "empty_id")
            continue

        # Validate UUID columns before hitting Postgres so malformed ids never become DB errors.
        if kind in ("episode_memory", "episode_memory_event", "orion_day_correction") and not _is_uuid(ref_id):
            _drop(item, "invalid_uuid")
            continue

        try:
            if kind == "episode_memory":
                rows = await _fetch_with_retry(
                    fetch, EPISODE_MEMORY_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                # Counts when Juniper spoke or co-authored the memory (worked_out_together may still
                # carry Orion's words; rule is "a record, not prose", issue #5528).
                is_ind = str(rows[0].get("voice") or "") in _EPISODE_INDEPENDENT_VOICES

            elif kind == "episode_memory_event":
                rows = await _fetch_with_retry(
                    fetch, EPISODE_MEMORY_EVENT_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                is_ind = str(rows[0].get("actor") or "") == "juniper"

            elif kind == "person_fact":
                rows = await _fetch_with_retry(
                    fetch, PERSON_FACT_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                # Stored person-fact record (rule is "a record, not prose", issue #5528: counts even
                # though Orion extracts person_fact rows; does not block every self-referential loop).
                is_ind = True

            elif kind == "grammar_acts":
                rows = await _fetch_with_retry(
                    fetch, GRAMMAR_ACTS_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                # Structured deed/act record (rule is "a record, not prose", issue #5528: Orion's own
                # recorded act is evidence of how Orion showed up, not free-form self-description).
                is_ind = True

            elif kind == "chat_juniper":
                rows = await _fetch_with_retry(
                    fetch, CHAT_JUNIPER_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                is_ind = True

            elif kind == "chat_orion":
                rows = await _fetch_with_retry(
                    fetch, CHAT_ORION_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                is_ind = False

            elif kind == "self_concept_history":
                rows = await _fetch_with_retry(
                    fetch, SELF_CONCEPT_HISTORY_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                concept_id = str(rows[0].get("concept_id") or "")
                if not concept_id.startswith(_LIVED_CONCEPT_PREFIX):
                    _drop(item, f"non_lived_concept:{concept_id or 'empty'}")
                    continue
                is_ind = False

            elif kind == "personality_choice":
                rows = await _fetch_with_retry(
                    fetch, PERSONALITY_CHOICE_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                # Structured choice record (rule is "a record, not prose", issue #5528: Orion's own
                # choice record is evidence of how Orion showed up, not free-form prose).
                is_ind = True

            elif kind == "orion_day_correction":
                granted = await _is_day_correction_granted()
                if not granted and _norm_uuid(ref_id) not in shown_dc:
                    _drop(item, "not_shown_in_sitting")
                    continue
                rows = await _fetch_with_retry(
                    fetch, ORION_DAY_CORRECTION_CITE_SQL, ref_id,
                    max_attempts=max_attempts, retry_delay_sec=retry_delay_sec,
                )
                if not rows:
                    _drop(item, "not_found")
                    continue
                # Stored correction record (rule is "a record, not prose", issue #5528: counts even
                # when Orion helped phrase the correction text). One Orion recorded alone has only
                # Orion's word behind it, so it opens but cannot carry a ``moved`` version.
                is_ind = bool(rows[0].get("in_chat"))

            else:  # pragma: no cover -- unreachable given COUNTED_CITE_KINDS
                _drop(item, "unknown_kind")
                continue

        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            failed.append((item, err))
            logger.warning("self_now_cite_check_failed run=%s cite=%r err=%s", run_id, item, err)
            continue

        kept.append(item)
        opened.append(item)
        if is_ind:
            independent.append(item)

    return CiteCheckResult(
        kept_evidence=tuple(kept),
        opened_cites=tuple(opened),
        independent_cites=tuple(independent),
        dropped_cites=tuple(dropped),
        failed_lookups=tuple(failed),
    )
