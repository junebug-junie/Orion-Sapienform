"""The `orion_voice_note` felt-state lane (voice mirror): a fresh note renders; a note older than
30 days, or no note at all, renders nothing, and the turn can tell which (spec rev 5)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.personality.voice_mirror import VOICE_NOTE_CTX_KEY, VOICE_NOTE_STALE_CTX_KEY, voice_note_status
from orion.substrate.felt_state_reader import _LANES, SubstrateFeltStateReader
from orion.substrate.tests.test_felt_state_core_page_lane import _Engine

PAYLOAD = {"concept_id": "self:lived:lived.voice", "content": "Plain and warm.", "version": 4,
           "evidence_refs": ["voice_readout:r1"], "created_at": "2026-12-08T10:00:00+00:00"}


def _reader(row) -> SubstrateFeltStateReader:
    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=120)
    reader._enabled = True
    reader._engine = _Engine(row)
    return reader


def test_lane_reads_only_self_inquiry_voice_rows_for_30_days() -> None:
    lane = next(l for l in _LANES if l.ctx_key == VOICE_NOTE_CTX_KEY)
    assert lane.where_sql == "concept_id = 'self:lived:lived.voice' AND produced_by = 'curiosity_self_inquiry'"
    assert lane.max_age_sec == 30 * 86400 and lane.cache_ttl_sec == 300
    assert lane.stale_ctx_key == VOICE_NOTE_STALE_CTX_KEY


def test_fresh_note_is_hydrated() -> None:
    reader = _reader({"payload": PAYLOAD, "ts": datetime.now(timezone.utc) - timedelta(days=5)})
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(VOICE_NOTE_CTX_KEY,))
    assert ctx[VOICE_NOTE_CTX_KEY] == PAYLOAD and VOICE_NOTE_STALE_CTX_KEY not in ctx
    assert voice_note_status(ctx, enabled=True) == "v4"


def test_31_day_old_note_is_dropped_and_marked_stale_even_from_cache() -> None:
    reader = _reader({"payload": PAYLOAD, "ts": datetime.now(timezone.utc) - timedelta(days=31)})
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(VOICE_NOTE_CTX_KEY,))
    assert VOICE_NOTE_CTX_KEY not in ctx
    assert 30.9 <= ctx[VOICE_NOTE_STALE_CTX_KEY]["age_days"] <= 31.1
    assert voice_note_status(ctx, enabled=True).startswith("stale:31")
    again: dict = {}
    reader.hydrate(again, lanes=(VOICE_NOTE_CTX_KEY,))  # remembered miss: no new query
    assert len(reader._engine.queries) == 1
    assert VOICE_NOTE_CTX_KEY not in again and VOICE_NOTE_STALE_CTX_KEY in again


def test_no_row_is_absent_not_stale() -> None:
    reader = _reader(None)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(VOICE_NOTE_CTX_KEY,))
    assert VOICE_NOTE_CTX_KEY not in ctx and VOICE_NOTE_STALE_CTX_KEY not in ctx
    assert voice_note_status(ctx, enabled=True) == "absent"
    assert voice_note_status({VOICE_NOTE_CTX_KEY: PAYLOAD}, enabled=False) == "off"


def test_other_lanes_never_get_a_stale_marker() -> None:
    assert [l.ctx_key for l in _LANES if l.stale_ctx_key] == [VOICE_NOTE_CTX_KEY]


def test_a_failed_read_after_a_stale_note_stays_stale_not_absent() -> None:
    """Review of Patch 3, S3: "could not read" must never show as "no note"."""
    import time

    reader = _reader({"payload": PAYLOAD, "ts": datetime.now(timezone.utc) - timedelta(days=31)})
    reader.hydrate({}, lanes=(VOICE_NOTE_CTX_KEY,))

    class _Down:
        def connect(self):
            raise OSError("db down")

    reader._engine = _Down()
    reader._cache.clear()  # the TTL lapsed
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(VOICE_NOTE_CTX_KEY,))
    assert voice_note_status(ctx, enabled=True).startswith("stale:31")
    later: dict = {}
    reader.hydrate(later, lanes=(VOICE_NOTE_CTX_KEY,))  # the remembered miss, inside the TTL
    assert voice_note_status(later, enabled=True).startswith("stale:31")
    assert time.monotonic() > 0


def test_a_fresh_row_after_a_stale_one_clears_the_marker() -> None:
    reader = _reader({"payload": PAYLOAD, "ts": datetime.now(timezone.utc) - timedelta(days=31)})
    reader.hydrate({}, lanes=(VOICE_NOTE_CTX_KEY,))
    reader._engine = _Engine({"payload": {**PAYLOAD, "version": 5}, "ts": datetime.now(timezone.utc)})
    reader._cache.clear()
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(VOICE_NOTE_CTX_KEY,))
    assert voice_note_status(ctx, enabled=True) == "v5" and VOICE_NOTE_STALE_CTX_KEY not in ctx
