"""The one shared reader for Orion's current self across surfaces.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 5 (Patch 3).

One function (`read_current_self`) returns the current self for a surface (``"chat"`` or
``"prime"``):

  * ``self:definition``: whole (never cut), preferring ``self.now`` rows (``change_note IS NOT NULL``)
    ahead of pre-split anatomy rows, then ``created_at DESC``.
  * ``self:showing:<surface>``: whole (never cut), for that surface (``self:showing:chat`` or
    ``self:showing:prime``).
  * ``self:body``: metadata for a one-line pointer (date, version, where to read the rest) on
    ``"chat"``; ``None`` on ``"prime"``.

Rules enforced here:
  1. Never cuts Orion's stored text. Orion is held to length on write (1,200 chars for
     ``self:definition``, 500 chars for ``self:showing:<surface>``).
  2. Old text is stated as old (``is_old=True``, ``status="old"``), never silently dropped.
  3. Failure order for ``self:definition``:
     (a) Newest stored version.
     (b) On read failure, the last version this process read, marked
         ``"last read at <time>; my record cannot be read right now"``.
     (c) If this process has never read one, ``"my self record could not be read"``.
     Lived answers, ``page:origin``, voice note, and pronouns have their own reads and stay.
"""
from __future__ import annotations

import functools
import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Mapping

from sqlalchemy import create_engine, text

logger = logging.getLogger("orion.self_state.reader")

SelfSurface = Literal["chat", "prime"]
SelfRecordStatus = Literal["fresh", "old", "cached_after_read_failure", "read_failed", "absent"]

SELF_SURFACES: tuple[SelfSurface, ...] = ("chat", "prime")

SELF_DEFINITION_CONCEPT_ID = "self:definition"
SELF_BODY_CONCEPT_ID = "self:body"
SELF_SHOWING_CONCEPT_PREFIX = "self:showing:"

SELF_DEFINITION_CTX_KEY = "orion_self_definition"
SELF_SHOWING_CHAT_CTX_KEY = "orion_self_showing_chat"
SELF_BODY_CTX_KEY = "orion_self_body"
CURRENT_SELF_CTX_KEYS: tuple[str, ...] = (
    SELF_DEFINITION_CTX_KEY,
    SELF_SHOWING_CHAT_CTX_KEY,
    SELF_BODY_CTX_KEY,
)

DEFAULT_CACHE_TTL_SEC = 300.0
DEFAULT_FAIL_RETRY_SEC = 60.0
DEFAULT_STALE_AFTER_DAYS = 30.0

DEFINITION_UNREADABLE_TEXT = "my self record could not be read"
# A read the database refused (the role has no SELECT): a wall, not an outage. Said differently so
# neither Orion nor a reader of the log mistakes a missing grant for a database that is down
# (Orion's review of PR #5577, Q7).
DEFINITION_WALLED_TEXT = "my self record could not be read: this reader is not allowed to read it"
READ_ERROR_PERMISSION_DENIED = "permission_denied"
READ_ERROR_UNREACHABLE = "unreachable"
READ_ERROR_OTHER = "error"
# The felt-state reader that owns this read is turned off, or the read raised before it reached the
# database. Said as a failure, never as silence (Orion's review of PR #5577, round 3, Q4).
READ_ERROR_READER_OFF = "reader_off"
DEFINITION_READER_OFF_TEXT = "my self record could not be read: the reader is turned off"
# The writer holds self:definition to orion.curiosity.self_inquiry.SELF_DEFINITION_TEXT_CAP (1,200).
# This reader never cuts Orion's text; a row longer than this is logged so a writer that stops
# holding the cap is seen, since the text goes into chat and stance on every turn (PR #5577, Q10).
DEFINITION_TEXT_WARN_CHARS = 1200
# The writer holds self:showing:<surface> to orion.curiosity.self_showing.SHOWING_NOTE_RENDER_CHARS (500).
SHOWING_TEXT_WARN_CHARS = 500
SELF_BODY_WHERE_TO_READ = "self_concept_history (concept_id = 'self:body')"

# Prefers self.now rows (change_note IS NOT NULL) ahead of pre-split anatomy rows, then created_at DESC.
SELF_DEFINITION_SQL = """
SELECT entry_id, content, version, evidence_refs, created_at, change_note, current_user AS read_role
FROM self_concept_history
WHERE concept_id = 'self:definition' AND produced_by = 'curiosity_self_inquiry'
ORDER BY (change_note IS NOT NULL) DESC, created_at DESC
LIMIT 1
"""

SELF_SHOWING_SQL = """
SELECT entry_id, content, version, evidence_refs, created_at, current_user AS read_role
FROM self_concept_history
WHERE concept_id = :concept_id AND produced_by = 'curiosity_self_inquiry'
ORDER BY created_at DESC
LIMIT 1
"""

SELF_BODY_SQL = """
SELECT entry_id, content, version, evidence_refs, created_at, current_user AS read_role
FROM self_concept_history
WHERE concept_id = 'self:body' AND produced_by = 'curiosity_self_inquiry'
ORDER BY created_at DESC
LIMIT 1
"""


def _default_database_url() -> str:
    """The DSN from the environment. No built-in fallback: a missing key raises here, loudly,
    instead of reading as "my self record could not be read" (Orion's review of PR #5577, Q5)."""
    url = os.getenv("SUBSTRATE_FELT_STATE_DATABASE_URL") or os.getenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL")
    if not url:
        raise RuntimeError(
            "self_state reader has no database URL: set SUBSTRATE_FELT_STATE_DATABASE_URL "
            "or ENDOGENOUS_RUNTIME_SQL_DATABASE_URL"
        )
    return url


def _read_error_kind(exc: BaseException) -> str:
    """By SQLSTATE when the server sent one: ``permission_denied`` for 42501 (no grant) and class 28
    (bad password, no such role): a wall. ``unreachable`` for class 08, or a connection/driver failure
    with no SQLSTATE: an outage. Anything else (a timeout, a deadlock, a shutdown) is ``error``."""
    orig = getattr(exc, "orig", None)
    pgcode = str(
        getattr(orig, "pgcode", None) or getattr(exc, "pgcode", None) or getattr(orig, "sqlstate", None) or ""
    )
    if pgcode:
        if pgcode == "42501" or pgcode.startswith("28"):
            return READ_ERROR_PERMISSION_DENIED
        if pgcode.startswith("08"):
            return READ_ERROR_UNREACHABLE
        return READ_ERROR_OTHER
    try:
        from sqlalchemy.exc import InterfaceError, OperationalError
    except Exception:  # pragma: no cover
        return READ_ERROR_OTHER
    if isinstance(exc, (OperationalError, InterfaceError, ConnectionError, TimeoutError, OSError)):
        return READ_ERROR_UNREACHABLE
    return READ_ERROR_OTHER


def _as_utc(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def _day_str(written_at: str | None) -> str:
    raw = str(written_at or "")[:10]
    return raw if len(raw) == 10 and raw[4] == "-" and raw[7] == "-" else ""


def _utc_stamp(dt: datetime) -> str:
    utc = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc.strftime("%Y-%m-%d %H:%M UTC")


def _old_note(day: str, age_days: float | None) -> str:
    days_label = f"{int(round(age_days))} days old" if age_days is not None else "old"
    return f"old ({days_label}, written {day})" if day else f"old ({days_label})"


def _cached_failure_note(last_read_at: str) -> str:
    return f"last read at {last_read_at}; my record cannot be read right now"


@dataclass(frozen=True)
class SelfRecord:
    """One self record returned by the shared reader (structured data, not a finished block)."""

    concept_id: str
    text: str
    version: int | None
    entry_id: str
    written_at: str | None
    evidence_count: int = 0
    evidence_refs: tuple[str, ...] = ()
    age_days: float | None = None
    is_old: bool = False
    status: SelfRecordStatus = "fresh"
    last_read_at: str | None = None
    status_note: str = ""
    # Why the last read failed (permission_denied | unreachable | error); empty on a good read.
    read_error: str = ""
    # The Postgres role that read this row (current_user, read in the same SELECT); empty when unknown.
    read_role: str = ""

    @property
    def day(self) -> str:
        return _day_str(self.written_at)

    def to_ctx_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "concept_id": self.concept_id,
            "content": self.text,
            "version": self.version,
            "entry_id": self.entry_id,
            "evidence_refs": list(self.evidence_refs),
            "evidence_count": self.evidence_count,
            "created_at": self.written_at,
            "age_days": self.age_days,
            "is_old": self.is_old,
            "status": self.status,
            "last_read_at": self.last_read_at,
            "status_note": self.status_note,
        }
        if self.read_error:
            payload["read_error"] = self.read_error
        if self.read_role:
            payload["read_role"] = self.read_role
        return payload


@dataclass(frozen=True)
class CurrentSelf:
    """Current self for one surface (``"chat"`` or ``"prime"``)."""

    surface: SelfSurface
    definition: SelfRecord
    showing: SelfRecord | None = None
    body: SelfRecord | None = None


def _record_from_row(
    concept_id: str,
    row: Mapping[str, Any],
    *,
    now: datetime,
    stale_after_days: float,
) -> SelfRecord:
    content = str(row.get("content") or "").strip()
    entry_id = str(row.get("entry_id") or "").strip()
    raw_version = row.get("version")
    version: int | None = None
    if raw_version is not None and not isinstance(raw_version, bool):
        try:
            version = int(raw_version)
        except (TypeError, ValueError):
            version = None
    raw_refs = row.get("evidence_refs")
    refs = tuple(str(v).strip() for v in raw_refs if str(v).strip()) if isinstance(raw_refs, (list, tuple)) else ()
    raw_ev_count = row.get("evidence_count")
    if isinstance(raw_ev_count, int) and not isinstance(raw_ev_count, bool) and raw_ev_count >= len(refs):
        evidence_count = raw_ev_count
    else:
        evidence_count = len(refs)

    ts = _as_utc(row.get("created_at"))
    written_at = ts.isoformat() if ts is not None else (str(row.get("created_at") or "").strip() or None)
    age_days: float | None = None
    is_old = False
    if ts is not None:
        age_days = round(max(0.0, (now - ts).total_seconds() / 86400.0), 1)
        is_old = age_days > stale_after_days

    status: SelfRecordStatus = "old" if is_old else "fresh"
    status_note = _old_note(_day_str(written_at), age_days) if is_old else ""
    return SelfRecord(
        concept_id=concept_id,
        text=content,
        version=version,
        entry_id=entry_id,
        written_at=written_at,
        evidence_count=evidence_count,
        evidence_refs=refs,
        age_days=age_days,
        is_old=is_old,
        status=status,
        last_read_at=None,
        status_note=status_note,
        read_role=str(row.get("read_role") or "").strip(),
    )


def reader_off_definition_payload(read_error: str = READ_ERROR_READER_OFF) -> dict[str, Any]:
    """The ctx payload for a self:definition read that never reached the database (the owning
    reader is off, or the read raised before its query). Renders as a failure line, not silence."""
    return SelfRecord(
        concept_id=SELF_DEFINITION_CONCEPT_ID,
        text="",
        version=None,
        entry_id="",
        written_at=None,
        status="read_failed",
        status_note=DEFINITION_READER_OFF_TEXT if read_error == READ_ERROR_READER_OFF else DEFINITION_UNREADABLE_TEXT,
        read_error=read_error,
    ).to_ctx_payload()


def self_record_from_ctx_payload(
    concept_id: str,
    raw: Any,
    *,
    now: datetime | None = None,
    stale_after_days: float = DEFAULT_STALE_AFTER_DAYS,
) -> SelfRecord | None:
    """Reconstruct a ``SelfRecord`` from a ctx dict payload (or pass through an existing ``SelfRecord``)."""
    if isinstance(raw, SelfRecord):
        return raw
    if not isinstance(raw, Mapping):
        return None
    status_raw = str(raw.get("status") or "").strip()
    if status_raw == "read_failed":
        return SelfRecord(
            concept_id=concept_id,
            text="",
            version=None,
            entry_id="",
            written_at=None,
            status="read_failed",
            status_note=str(raw.get("status_note") or DEFINITION_UNREADABLE_TEXT),
            read_error=str(raw.get("read_error") or ""),
        )
    if status_raw == "absent":
        return SelfRecord(
            concept_id=concept_id,
            text="",
            version=None,
            entry_id="",
            written_at=None,
            status="absent",
        )
    now_utc = now if now is not None else datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    # Preserve explicit status / age_days / last_read_at when hydrated by SelfStateReader,
    # while still computing age/oldness for legacy synthetic ctx dicts in tests.
    rec = _record_from_row(concept_id, raw, now=now_utc, stale_after_days=stale_after_days)
    explicit_age = raw.get("age_days")
    age_val = (
        float(explicit_age)
        if isinstance(explicit_age, (int, float)) and not isinstance(explicit_age, bool)
        else rec.age_days
    )
    if status_raw == "cached_after_read_failure":
        last_read_at = str(raw.get("last_read_at") or "").strip() or None
        note = str(raw.get("status_note") or "").strip() or (
            _cached_failure_note(last_read_at) if last_read_at else "my record cannot be read right now"
        )
        explicit_old = bool(raw["is_old"]) if isinstance(raw.get("is_old"), bool) else rec.is_old
        return replace(
            rec,
            age_days=age_val,
            is_old=explicit_old,
            status="cached_after_read_failure",
            last_read_at=last_read_at,
            status_note=note,
            read_error=str(raw.get("read_error") or ""),
        )
    if "is_old" in raw and isinstance(raw.get("is_old"), bool):
        explicit_old = bool(raw["is_old"])
        explicit_status: SelfRecordStatus = "old" if explicit_old else "fresh"
        explicit_note = str(raw.get("status_note") or "").strip() or (
            _old_note(rec.day, age_val) if explicit_old else ""
        )
        return replace(rec, age_days=age_val, is_old=explicit_old, status=explicit_status, status_note=explicit_note)
    # For synthetic test dicts with no explicit status/is_old, do not spuriously mark historical
    # fixture timestamps (e.g. "2026-09-08") as old unless the caller explicitly passed `now` or `status`.
    if now is None and "status" not in raw and "is_old" not in raw:
        return replace(rec, is_old=False, status="fresh", status_note="")
    return rec


def format_definition_line(record: Any, *, marker: str = "In my own words") -> str | None:
    """Format ``self:definition`` for chat or stance. Never cuts stored text."""
    if record is None:
        return None
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status == "read_failed":
        note = str(getattr(record, "status_note", "") or DEFINITION_UNREADABLE_TEXT).strip()
        return f"{marker}: {note}"
    if status == "absent":
        return None
    text_val = str(getattr(record, "text", "") or "").strip().replace("\n", " ")
    if not text_val:
        return None
    raw_version = getattr(record, "version", None)
    version = int(raw_version) if isinstance(raw_version, int) and not isinstance(raw_version, bool) else 1
    ev_count = int(getattr(record, "evidence_count", 0) or 0)
    day = _day_str(getattr(record, "written_at", None))
    meta_parts = [f"v{version}"]
    if day:
        meta_parts.append(day)
    meta_parts.append(f"{ev_count} evidence refs")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            meta_parts.append(note)
        if getattr(record, "is_old", False):
            meta_parts.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        meta_parts.append(note)
    return f"{marker}, written during my own self-inquiry ({', '.join(meta_parts)}): {text_val}"


def format_showing_lines(record: Any) -> list[str]:
    """Format ``self:showing:<surface>`` whole (never cut) as ``[header, text]``."""
    if record is None:
        return []
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status in ("absent", "read_failed"):
        return []
    text_val = str(getattr(record, "text", "") or "").strip()
    if not text_val:
        return []
    concept_id = str(getattr(record, "concept_id", "") or "").strip()
    surface = concept_id.removeprefix(SELF_SHOWING_CONCEPT_PREFIX) if concept_id.startswith(SELF_SHOWING_CONCEPT_PREFIX) else ""
    surface_label = "in chat" if surface == "chat" else ("in Prime" if surface == "prime" else "")
    raw_version = getattr(record, "version", None)
    version = int(raw_version) if isinstance(raw_version, int) and not isinstance(raw_version, bool) else 1
    day = _day_str(getattr(record, "written_at", None))
    bits = [concept_id or "self:showing", f"v{version}"]
    if day:
        bits.append(f"written {day}")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            bits.append(note)
        if getattr(record, "is_old", False):
            bits.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        bits.append(note)
    lead = f"How I show up {surface_label}, in my own words" if surface_label else "How I show up, in my own words"
    return [f"{lead} ({', '.join(bits)}):", text_val]


def format_body_pointer_line(record: Any) -> str | None:
    """One-line pointer for ``self:body`` (date, version, where to read the rest). Never prints full prose."""
    if record is None:
        return None
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status in ("absent", "read_failed"):
        return None
    raw_version = getattr(record, "version", None)
    day = _day_str(getattr(record, "written_at", None))
    entry_id = str(getattr(record, "entry_id", "") or "").strip()
    if raw_version is None and not day and not entry_id:
        return None
    bits = [SELF_BODY_CONCEPT_ID]
    if isinstance(raw_version, int) and not isinstance(raw_version, bool):
        bits.append(f"v{raw_version}")
    if day:
        bits.append(f"written {day}")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            bits.append(note)
        if getattr(record, "is_old", False):
            bits.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        bits.append(note)
    return f"What I am made of ({', '.join(bits)}): read the full record in {SELF_BODY_WHERE_TO_READ}."


@functools.lru_cache(maxsize=None)
def _shared_engine(database_url: str) -> Any:
    return create_engine(database_url, pool_pre_ping=True)


class SelfStateReader:
    """Shared reader for ``self:definition``, ``self:showing:<surface>``, and ``self:body``."""

    def __init__(
        self,
        *,
        database_url: str,
        engine: Any = None,
        engine_provider: Callable[[], Any] | None = None,
        cache_ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
        fail_retry_sec: float = DEFAULT_FAIL_RETRY_SEC,
        stale_after_days: float = DEFAULT_STALE_AFTER_DAYS,
    ) -> None:
        self._database_url = database_url
        self._engine = engine
        # An owner that holds the engine (SubstrateFeltStateReader) lends it on every read, so the
        # self read always uses the owner's current engine without anyone reaching into _engine.
        self._engine_provider = engine_provider
        self._cache_ttl_sec = float(cache_ttl_sec)
        self._fail_retry_sec = float(fail_retry_sec)
        self._stale_after_days = float(stale_after_days)
        self._lock = threading.Lock()
        # concept_id -> (SelfRecord | None, monotonic_fetched_at, is_failure_cache)
        self._cache: dict[str, tuple[SelfRecord | None, float, bool]] = {}
        # concept_id -> (last good non-empty SelfRecord, utc_read_at)
        self._last_good: dict[str, tuple[SelfRecord, datetime]] = {}

    def _get_engine(self) -> Any:
        if self._engine_provider is not None:
            provided = self._engine_provider()
            if provided is not None:
                return provided
        if self._engine is None:
            self._engine = _shared_engine(self._database_url)
        return self._engine

    def _query_one(self, concept_id: str) -> Mapping[str, Any] | None:
        engine = self._get_engine()
        if concept_id == SELF_DEFINITION_CONCEPT_ID:
            sql = text(SELF_DEFINITION_SQL)
            params: dict[str, Any] = {}
        elif concept_id == SELF_BODY_CONCEPT_ID:
            sql = text(SELF_BODY_SQL)
            params = {}
        else:
            sql = text(SELF_SHOWING_SQL)
            params = {"concept_id": concept_id}
        with engine.connect() as conn:
            row = conn.execute(sql, params).mappings().first()
        return dict(row) if row is not None else None

    def _read_concept(
        self,
        concept_id: str,
        *,
        now_utc: datetime,
        required_failure_record: bool,
    ) -> SelfRecord | None:
        mono = time.monotonic()
        with self._lock:
            cached = self._cache.get(concept_id)
            if cached is not None:
                rec, fetched_at, is_fail = cached
                ttl = self._fail_retry_sec if is_fail else self._cache_ttl_sec
                if (mono - fetched_at) <= ttl:
                    return rec

        try:
            row = self._query_one(concept_id)
        except Exception as exc:
            kind = _read_error_kind(exc)
            logger.warning(
                "self_state_read_failed concept_id=%s kind=%s err=%s", concept_id, kind, type(exc).__name__,
                exc_info=True,
            )
            with self._lock:
                prior = self._last_good.get(concept_id)
                if prior is not None:
                    last_rec, read_at = prior
                    ts_str = _utc_stamp(read_at)
                    degraded = replace(
                        last_rec,
                        status="cached_after_read_failure",
                        last_read_at=ts_str,
                        status_note=_cached_failure_note(ts_str),
                        read_error=kind,
                    )
                    self._cache[concept_id] = (degraded, time.monotonic(), True)
                    return degraded
                if required_failure_record:
                    failed = SelfRecord(
                        concept_id=concept_id,
                        text="",
                        version=None,
                        entry_id="",
                        written_at=None,
                        status="read_failed",
                        status_note=(
                            DEFINITION_WALLED_TEXT if kind == READ_ERROR_PERMISSION_DENIED else DEFINITION_UNREADABLE_TEXT
                        ),
                        read_error=kind,
                    )
                    self._cache[concept_id] = (failed, time.monotonic(), True)
                    return failed
                self._cache[concept_id] = (None, time.monotonic(), True)
                return None

        if row is None:
            result: SelfRecord | None = (
                SelfRecord(
                    concept_id=concept_id,
                    text="",
                    version=None,
                    entry_id="",
                    written_at=None,
                    status="absent",
                )
                if required_failure_record
                else None
            )
            with self._lock:
                self._cache[concept_id] = (result, time.monotonic(), False)
            return result

        record = _record_from_row(
            concept_id,
            row,
            now=now_utc,
            stale_after_days=self._stale_after_days,
        )
        # Only the selected row is checked: the one that goes into the prompt.
        budget = (
            DEFINITION_TEXT_WARN_CHARS
            if concept_id == SELF_DEFINITION_CONCEPT_ID
            else SHOWING_TEXT_WARN_CHARS if concept_id.startswith(SELF_SHOWING_CONCEPT_PREFIX) else None
        )
        if budget is not None and len(record.text) > budget:
            logger.warning(
                "self_state_text_over_budget concept_id=%s entry=%s version=%s chars=%d budget=%d",
                concept_id, record.entry_id, record.version, len(record.text), budget,
            )
        with self._lock:
            if record.text or concept_id == SELF_BODY_CONCEPT_ID:
                self._last_good[concept_id] = (record, now_utc)
            self._cache[concept_id] = (record, time.monotonic(), False)
        return record

    def read(self, surface: SelfSurface, *, now: datetime | None = None) -> CurrentSelf:
        if surface not in SELF_SURFACES:
            raise ValueError(f"unknown self surface: {surface!r}")
        now_utc = now if now is not None else datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        definition = self._read_concept(
            SELF_DEFINITION_CONCEPT_ID,
            now_utc=now_utc,
            required_failure_record=True,
        )
        assert definition is not None
        showing = self._read_concept(
            f"{SELF_SHOWING_CONCEPT_PREFIX}{surface}",
            now_utc=now_utc,
            required_failure_record=False,
        )
        body = (
            self._read_concept(
                SELF_BODY_CONCEPT_ID,
                now_utc=now_utc,
                required_failure_record=False,
            )
            if surface == "chat"
            else None
        )
        return CurrentSelf(surface=surface, definition=definition, showing=showing, body=body)

    def hydrate_ctx(
        self,
        ctx: dict[str, Any],
        *,
        surface: SelfSurface = "chat",
        keys: tuple[str, ...] | None = None,
        now: datetime | None = None,
    ) -> CurrentSelf:
        """Populate requested self ctx keys (skipping keys already present on ``ctx``)."""
        if surface not in SELF_SURFACES:
            raise ValueError(f"unknown self surface: {surface!r}")
        now_utc = now if now is not None else datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        showing_key = SELF_SHOWING_CHAT_CTX_KEY if surface == "chat" else f"orion_self_showing_{surface}"
        default_keys = (
            (SELF_DEFINITION_CTX_KEY, showing_key, SELF_BODY_CTX_KEY)
            if surface == "chat"
            else (SELF_DEFINITION_CTX_KEY, showing_key)
        )
        wanted = set(keys) if keys is not None else set(default_keys)

        definition: SelfRecord | None = None
        if SELF_DEFINITION_CTX_KEY in wanted and ctx.get(SELF_DEFINITION_CTX_KEY) is None:
            definition = self._read_concept(
                SELF_DEFINITION_CONCEPT_ID,
                now_utc=now_utc,
                required_failure_record=True,
            )
            if definition is not None and definition.status != "absent":
                ctx[SELF_DEFINITION_CTX_KEY] = definition.to_ctx_payload()
        elif ctx.get(SELF_DEFINITION_CTX_KEY) is not None:
            definition = self_record_from_ctx_payload(SELF_DEFINITION_CONCEPT_ID, ctx.get(SELF_DEFINITION_CTX_KEY), now=now_utc)

        showing: SelfRecord | None = None
        showing_cid = f"{SELF_SHOWING_CONCEPT_PREFIX}{surface}"
        if showing_key in wanted and ctx.get(showing_key) is None:
            showing = self._read_concept(showing_cid, now_utc=now_utc, required_failure_record=False)
            if showing is not None and showing.text:
                ctx[showing_key] = showing.to_ctx_payload()
        elif ctx.get(showing_key) is not None:
            showing = self_record_from_ctx_payload(showing_cid, ctx.get(showing_key), now=now_utc)

        body: SelfRecord | None = None
        if surface == "chat":
            if SELF_BODY_CTX_KEY in wanted and ctx.get(SELF_BODY_CTX_KEY) is None:
                body = self._read_concept(SELF_BODY_CONCEPT_ID, now_utc=now_utc, required_failure_record=False)
                if body is not None:
                    # Only metadata is needed on ctx for the one-line pointer; keep content empty
                    # so chat/stance never accidentally renders full body prose.
                    ctx[SELF_BODY_CTX_KEY] = replace(body, text="").to_ctx_payload()
            elif ctx.get(SELF_BODY_CTX_KEY) is not None:
                body = self_record_from_ctx_payload(SELF_BODY_CONCEPT_ID, ctx.get(SELF_BODY_CTX_KEY), now=now_utc)

        return CurrentSelf(
            surface=surface,
            definition=definition
            or SelfRecord(
                concept_id=SELF_DEFINITION_CONCEPT_ID,
                text="",
                version=None,
                entry_id="",
                written_at=None,
                status="absent",
            ),
            showing=showing,
            body=body,
        )


_READERS: dict[str, SelfStateReader] = {}
_READERS_LOCK = threading.Lock()


def _get_reader(database_url: str | None = None) -> SelfStateReader:
    url = database_url or _default_database_url()
    reader = _READERS.get(url)
    if reader is None:
        with _READERS_LOCK:
            reader = _READERS.get(url)
            if reader is None:
                reader = SelfStateReader(database_url=url)
                _READERS[url] = reader
    return reader


def read_current_self(
    surface: SelfSurface,
    *,
    database_url: str | None = None,
    now: datetime | None = None,
) -> CurrentSelf:
    """THE one shared reader for Orion's current self across surfaces (``"chat"`` or ``"prime"``)."""
    return _get_reader(database_url).read(surface, now=now)


def reset_self_state_reader_for_tests() -> None:
    with _READERS_LOCK:
        _READERS.clear()
