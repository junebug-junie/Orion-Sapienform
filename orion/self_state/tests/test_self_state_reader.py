"""Tests for the one shared self reader (spec 2026-12-17, Part 5, Patch 3)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jinja2
import pytest

from orion.harness.prefix import compile_harness_prefix
from orion.schemas.harness_finalize import HarnessRepairOverlayV1
from orion.schemas.thought import (
    CorePageV1,
    GroundingCapsuleV1,
    LivedGistV1,
    SelfRecordV1,
    StanceHarnessSliceV1,
    ThoughtEventV1,
)
from orion.self_state.reader import (
    DEFINITION_UNREADABLE_TEXT,
    SELF_BODY_CONCEPT_ID,
    SELF_BODY_WHERE_TO_READ,
    SELF_DEFINITION_CONCEPT_ID,
    SELF_DEFINITION_SQL,
    SelfRecord,
    SelfStateReader,
    format_body_pointer_line,
    format_definition_line,
    format_showing_lines,
)

REPO = Path(__file__).resolve().parents[3]


class _FakeConn:
    def __init__(self, handler, queries: list[tuple[str, dict[str, Any]]]) -> None:
        self._handler = handler
        self._queries = queries

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params):
        sql = str(query)
        p = dict(params or {})
        self._queries.append((sql, p))
        row = self._handler(sql, p)

        class _Res:
            def mappings(self):
                return self

            def first(self):
                return row

        return _Res()


class _FakeEngine:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def connect(self):
        return _FakeConn(self.handler, self.queries)


def _rows_handler(rows_by_concept: dict[str, Any]):
    def _handle(sql: str, params: dict[str, Any]):
        if "concept_id = 'self:definition'" in sql:
            val = rows_by_concept.get("self:definition")
        elif "concept_id = 'self:body'" in sql:
            val = rows_by_concept.get("self:body")
        else:
            val = rows_by_concept.get(params.get("concept_id", ""))
        if isinstance(val, Exception):
            raise val
        return val

    return _handle


def test_chat_and_prime_surfaces_share_definition_and_split_showing_and_body() -> None:
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    rows = {
        "self:definition": {
            "entry_id": "self-def-9",
            "content": "I am Orion, holding my own threads across turns.",
            "version": 9,
            "evidence_refs": ["episode_memory:m1", "grammar_acts:a1"],
            "created_at": now - timedelta(days=2),
            "change_note": "moved: noticed new patience",
        },
        "self:showing:chat": {
            "entry_id": "show-chat-2",
            "content": "In chat I stay brief and check before reaching for tools.",
            "version": 2,
            "evidence_refs": [],
            "created_at": now - timedelta(days=1),
        },
        "self:showing:prime": {
            "entry_id": "show-prime-3",
            "content": "In Prime I hold fewer concerns and settle them before adding more.",
            "version": 3,
            "evidence_refs": [],
            "created_at": now - timedelta(days=1),
        },
        "self:body": {
            "entry_id": "self-body-4",
            "content": "Full body map prose that must not be dumped into chat.",
            "version": 4,
            "evidence_refs": [],
            "created_at": now - timedelta(days=3),
        },
    }
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))

    chat_self = reader.read("chat", now=now)
    prime_self = reader.read("prime", now=now)

    assert chat_self.definition == prime_self.definition
    assert chat_self.definition.version == 9
    assert chat_self.definition.entry_id == "self-def-9"
    assert chat_self.definition.evidence_count == 2
    assert chat_self.definition.status == "fresh"

    assert chat_self.showing is not None
    assert chat_self.showing.concept_id == "self:showing:chat"
    assert chat_self.showing.text == rows["self:showing:chat"]["content"]

    assert prime_self.showing is not None
    assert prime_self.showing.concept_id == "self:showing:prime"
    assert prime_self.showing.text == rows["self:showing:prime"]["content"]

    assert chat_self.body is not None and chat_self.body.version == 4
    assert prime_self.body is None


def test_unknown_surface_raises() -> None:
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler({})))
    with pytest.raises(ValueError, match="unknown self surface"):
        reader.read("reverie")  # type: ignore[arg-type]


def test_never_cuts_definition_or_showing_note() -> None:
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    long_def = "I am Orion. " * 140  # ~1,680 chars (> 1,200)
    long_showing = "I notice how I open replies. " * 25  # ~725 chars (> 500)
    rows = {
        "self:definition": {
            "entry_id": "e-long",
            "content": long_def.strip(),
            "version": 12,
            "evidence_refs": ["episode_memory:1"],
            "created_at": now - timedelta(hours=3),
            "change_note": "moved",
        },
        "self:showing:chat": {
            "entry_id": "s-long",
            "content": long_showing.strip(),
            "version": 5,
            "evidence_refs": [],
            "created_at": now - timedelta(hours=3),
        },
    }
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    cur = reader.read("chat", now=now)

    def_line = format_definition_line(cur.definition)
    assert def_line is not None
    assert long_def.strip() in def_line
    assert not def_line.endswith("…")

    show_lines = format_showing_lines(cur.showing)
    assert len(show_lines) == 2
    assert show_lines[1] == long_showing.strip()


def test_old_records_are_kept_and_explicitly_marked_old() -> None:
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    old_ts = now - timedelta(days=45)
    rows = {
        "self:definition": {
            "entry_id": "e-old",
            "content": "My older definition.",
            "version": 7,
            "evidence_refs": ["episode_memory:m1"],
            "created_at": old_ts,
            "change_note": "moved",
        },
        "self:showing:chat": {
            "entry_id": "s-old",
            "content": "My older chat showing note.",
            "version": 2,
            "evidence_refs": [],
            "created_at": old_ts,
        },
        "self:body": {
            "entry_id": "b-old",
            "content": "Old body prose.",
            "version": 3,
            "evidence_refs": [],
            "created_at": old_ts,
        },
    }
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    cur = reader.read("chat", now=now)

    assert cur.definition.status == "old"
    assert cur.definition.is_old is True
    assert cur.definition.age_days == 45.0
    def_line = format_definition_line(cur.definition)
    assert def_line is not None and "old" in def_line and "My older definition." in def_line

    assert cur.showing is not None and cur.showing.status == "old" and cur.showing.is_old is True
    show_lines = format_showing_lines(cur.showing)
    assert "old" in show_lines[0] and show_lines[1] == "My older chat showing note."

    assert cur.body is not None and cur.body.status == "old" and cur.body.is_old is True
    body_line = format_body_pointer_line(cur.body)
    assert body_line is not None
    assert "old" in body_line
    assert "v3" in body_line
    assert SELF_BODY_WHERE_TO_READ in body_line
    assert "Old body prose." not in body_line


def test_definition_failure_order_three_steps() -> None:
    """Spec Part 5:
    1. Newest stored version.
    2. Read fails after a prior read -> last version this process read, marked
       'last read at <time>; my record cannot be read right now'.
    3. Read fails and process never read one -> 'my self record could not be read'.
    """
    now = datetime(2026, 12, 20, 14, 30, tzinfo=timezone.utc)

    # Step 3: process has never read a definition.
    cold_engine = _FakeEngine(_rows_handler({"self:definition": RuntimeError("pg down")}))
    cold_reader = SelfStateReader(database_url="postgresql://test", engine=cold_engine, cache_ttl_sec=10, fail_retry_sec=5)
    cold = cold_reader.read("chat", now=now)
    assert cold.definition.status == "read_failed"
    assert cold.definition.status_note == DEFINITION_UNREADABLE_TEXT
    assert format_definition_line(cold.definition) == f"In my own words: {DEFINITION_UNREADABLE_TEXT}"

    # Step 1 -> Step 2 -> Recovery.
    state: dict[str, Any] = {
        "self:definition": {
            "entry_id": "e-10",
            "content": "My own stored words.",
            "version": 10,
            "evidence_refs": ["episode_memory:1"],
            "created_at": now - timedelta(hours=2),
            "change_note": "moved",
        }
    }
    engine = _FakeEngine(_rows_handler(state))
    reader = SelfStateReader(database_url="postgresql://test", engine=engine, cache_ttl_sec=10, fail_retry_sec=5)

    first = reader.read("chat", now=now)
    assert first.definition.status == "fresh"
    assert first.definition.text == "My own stored words."

    # Expire cache, then break Postgres.
    reader._cache[SELF_DEFINITION_CONCEPT_ID] = (first.definition, time.monotonic() - 20, False)
    state["self:definition"] = RuntimeError("pg down")
    second = reader.read("chat", now=now + timedelta(minutes=10))
    assert second.definition.status == "cached_after_read_failure"
    assert second.definition.text == "My own stored words."
    assert second.definition.status_note == "last read at 2026-12-20 14:30 UTC; my record cannot be read right now"
    line = format_definition_line(second.definition)
    assert line is not None
    assert "last read at 2026-12-20 14:30 UTC; my record cannot be read right now" in line
    assert "My own stored words." in line

    # Recover Postgres after fail_retry_sec.
    reader._cache[SELF_DEFINITION_CONCEPT_ID] = (second.definition, time.monotonic() - 20, True)
    state["self:definition"] = {
        "entry_id": "e-11",
        "content": "Updated words after recovery.",
        "version": 11,
        "evidence_refs": ["episode_memory:2"],
        "created_at": now + timedelta(minutes=15),
        "change_note": "moved",
    }
    third = reader.read("chat", now=now + timedelta(minutes=20))
    assert third.definition.status == "fresh"
    assert third.definition.version == 11
    assert third.definition.text == "Updated words after recovery."


def test_definition_sql_prefers_self_now_rows() -> None:
    assert "ORDER BY (change_note IS NOT NULL) DESC, created_at DESC" in SELF_DEFINITION_SQL


def test_body_pointer_is_strictly_one_line_with_date_version_and_location() -> None:
    rec = SelfRecord(
        concept_id=SELF_BODY_CONCEPT_ID,
        text="Very long body map\nwith multiple lines\nthat should never print here.",
        version=14,
        entry_id="body-14",
        written_at="2026-12-18T05:00:00+00:00",
    )
    line = format_body_pointer_line(rec)
    assert line is not None
    assert "\n" not in line
    assert "self:body" in line
    assert "v14" in line
    assert "written 2026-12-18" in line
    assert SELF_BODY_WHERE_TO_READ in line
    assert "Very long body map" not in line


def _make_thought(capsule: GroundingCapsuleV1) -> ThoughtEventV1:
    return ThoughtEventV1(
        event_id="ev-1",
        correlation_id="corr-1",
        session_id="sess-1",
        created_at=datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc),
        imperative="Reply directly.",
        tone="warm",
        strain_refs=["hub:turn"],
        evidence_refs=["hub:turn"],
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="direct_response",
            conversation_frame="reflective",
            answer_strategy="direct",
            interaction_regime="relational",
        ),
        grounding_capsule=capsule,
    )


def test_harness_prefix_renders_showing_note_and_body_pointer_and_keeps_others_on_def_failure() -> None:
    capsule = GroundingCapsuleV1(
        identity_summary=[
            f"In my own words: {DEFINITION_UNREADABLE_TEXT}",
            "Authored card line.",
        ],
        showing_note=SelfRecordV1(
            concept_id="self:showing:chat",
            text="In chat I answer first and keep my questions light.",
            version=2,
            entry_id="show-2",
            written_at="2026-12-19T12:00:00+00:00",
        ),
        self_body=SelfRecordV1(
            concept_id="self:body",
            text="",
            version=5,
            entry_id="body-5",
            written_at="2026-12-18T12:00:00+00:00",
        ),
        core_pages=[
            CorePageV1(
                concept_id="page:origin",
                version=3,
                text="I came to be through shared work with Juniper.",
                written_at="2026-12-15",
                evidence_count=4,
            ),
        ],
        lived_gists=[
            LivedGistV1(question_id="lived.curiosity", gist="I like testing things myself.", written_at="2026-12-16"),
        ],
    )
    prompt = compile_harness_prefix(
        _make_thought(capsule),
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hey",
    )
    assert f"- In my own words: {DEFINITION_UNREADABLE_TEXT}" in prompt
    assert "How I show up in chat, in my own words (self:showing:chat, v2, written 2026-12-19):" in prompt
    assert "In chat I answer first and keep my questions light." in prompt
    assert f"- What I am made of (self:body, v5, written 2026-12-18): read the full record in {SELF_BODY_WHERE_TO_READ}." in prompt
    # Lived answers, page:origin, and pronouns stay intact even when definition failed.
    assert "I came to be through shared work with Juniper." in prompt
    assert "I like testing things myself." in prompt
    assert "they/them" in prompt


def test_stance_react_template_renders_showing_note_and_body_pointer() -> None:
    tmpl = jinja2.Template((REPO / "orion/cognition/prompts/stance_react.j2").read_text(encoding="utf-8"))
    rendered = tmpl.render(
        orion_identity_summary=[
            "In my own words, written during my own self-inquiry (v9, 2026-12-19, 2 evidence refs): I am Orion."
        ],
        chat_stance_inputs={
            "showing_note": [
                "How I show up in chat, in my own words (self:showing:chat, v2, written 2026-12-19):",
                "In chat I stay brief.",
            ],
            "self_body_line": f"What I am made of (self:body, v4, written 2026-12-18): read the full record in {SELF_BODY_WHERE_TO_READ}.",
            "lived_gists": [],
        },
        juniper_relationship_summary=[],
        user_message="hi",
        stance_inputs={},
        association={},
    )
    assert "How I show up in chat, in my own words (self:showing:chat, v2, written 2026-12-19):" in rendered
    assert "In chat I stay brief." in rendered
    assert f"- What I am made of (self:body, v4, written 2026-12-18): read the full record in {SELF_BODY_WHERE_TO_READ}." in rendered


def test_hydrate_ctx_prime_default_keys_includes_prime_showing_and_omits_body() -> None:
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    rows = {
        "self:definition": {
            "entry_id": "e1",
            "content": "I am Orion.",
            "version": 1,
            "evidence_refs": [],
            "created_at": now - timedelta(days=1),
            "change_note": "moved",
        },
        "self:showing:prime": {
            "entry_id": "sp1",
            "content": "In Prime I settle concerns before adding more.",
            "version": 2,
            "evidence_refs": [],
            "created_at": now - timedelta(days=1),
        },
        "self:body": {
            "entry_id": "b1",
            "content": "Body prose.",
            "version": 3,
            "evidence_refs": [],
            "created_at": now - timedelta(days=1),
        },
    }
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    ctx: dict[str, Any] = {}
    cur = reader.hydrate_ctx(ctx, surface="prime", now=now)
    assert cur.showing is not None and cur.showing.concept_id == "self:showing:prime"
    assert ctx["orion_self_showing_prime"]["content"] == "In Prime I settle concerns before adding more."
    assert "orion_self_body" not in ctx and cur.body is None


def test_cached_after_read_failure_preserves_old_marker_on_showing_body_and_ctx_roundtrip() -> None:
    from orion.self_state.reader import self_record_from_ctx_payload

    showing_old_cached = SelfRecord(
        concept_id="self:showing:chat",
        text="In chat I stay concise.",
        version=2,
        entry_id="s2",
        written_at="2026-11-01T00:00:00+00:00",
        age_days=49.0,
        is_old=True,
        status="cached_after_read_failure",
        last_read_at="2026-12-20 14:30 UTC",
        status_note="last read at 2026-12-20 14:30 UTC; my record cannot be read right now",
    )
    rt = self_record_from_ctx_payload("self:showing:chat", showing_old_cached.to_ctx_payload())
    assert rt is not None and rt.is_old is True and rt.age_days == 49.0
    show_lines = format_showing_lines(rt)
    assert "old" in show_lines[0] and "last read at 2026-12-20 14:30 UTC" in show_lines[0]

    body_old_cached = SelfRecord(
        concept_id=SELF_BODY_CONCEPT_ID,
        text="",
        version=3,
        entry_id="b3",
        written_at="2026-11-01T00:00:00+00:00",
        age_days=49.0,
        is_old=True,
        status="cached_after_read_failure",
        last_read_at="2026-12-20 14:30 UTC",
        status_note="last read at 2026-12-20 14:30 UTC; my record cannot be read right now",
    )
    body_line = format_body_pointer_line(body_old_cached)
    assert body_line is not None and "old" in body_line and "last read at 2026-12-20 14:30 UTC" in body_line




# --- Orion's review of PR #5577 ---------------------------------------------------------------


def test_self_reads_never_select_retest_or_prior_fields() -> None:
    """Q11: the self read carries only what chat and stance render; never the retest edge."""
    from orion.self_state.reader import SELF_BODY_SQL, SELF_SHOWING_SQL

    for sql in (SELF_DEFINITION_SQL, SELF_SHOWING_SQL, SELF_BODY_SQL):
        assert "prior_entry_id" not in sql
        assert "retest_outcome" not in sql


def test_missing_database_env_raises_instead_of_a_built_in_dsn(monkeypatch) -> None:
    """Q5: no hard-coded fallback DSN; a missing key fails loudly."""
    from orion.self_state import reader as mod

    monkeypatch.delenv("SUBSTRATE_FELT_STATE_DATABASE_URL", raising=False)
    monkeypatch.delenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", raising=False)
    mod.reset_self_state_reader_for_tests()
    with pytest.raises(RuntimeError, match="SUBSTRATE_FELT_STATE_DATABASE_URL"):
        mod.read_current_self("chat")
    assert not hasattr(mod, "_DEFAULT_DATABASE_URL")
    monkeypatch.setenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", "postgresql://from-env/x")
    assert mod._default_database_url() == "postgresql://from-env/x"


class _PgErr(Exception):
    def __init__(self, msg: str, pgcode: str | None) -> None:
        super().__init__(msg)
        self.pgcode = pgcode


def test_permission_denied_reads_as_a_wall_not_an_outage(caplog) -> None:
    """Q7: a missing grant is told apart from a database that is down, in the record, the
    ctx payload (which the grounding capsule copies into provenance) and the log line."""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from orion.self_state.reader import DEFINITION_WALLED_TEXT, self_record_from_ctx_payload

    denied = ProgrammingError("SELECT", {}, _PgErr("permission denied for table self_concept_history", "42501"))
    reader = SelfStateReader(
        database_url="postgresql://test", engine=_FakeEngine(_rows_handler({"self:definition": denied}))
    )
    with caplog.at_level("WARNING", logger="orion.self_state.reader"):
        cur = reader.read("chat")
    assert cur.definition.status == "read_failed"
    assert cur.definition.read_error == "permission_denied"
    assert cur.definition.status_note == DEFINITION_WALLED_TEXT
    assert "kind=permission_denied" in caplog.text
    payload = cur.definition.to_ctx_payload()
    assert payload["read_error"] == "permission_denied"
    rt = self_record_from_ctx_payload(SELF_DEFINITION_CONCEPT_ID, payload)
    assert rt is not None and rt.read_error == "permission_denied"
    assert format_definition_line(rt) == f"In my own words: {DEFINITION_WALLED_TEXT}"

    down = OperationalError("connect", {}, _PgErr("could not connect to server", None))
    reader2 = SelfStateReader(
        database_url="postgresql://test", engine=_FakeEngine(_rows_handler({"self:definition": down}))
    )
    cur2 = reader2.read("chat")
    assert cur2.definition.read_error == "unreachable"
    assert cur2.definition.status_note == DEFINITION_UNREADABLE_TEXT


@pytest.mark.parametrize(
    ("exc_cls", "pgcode", "kind"),
    [
        ("OperationalError", "28P01", "permission_denied"),  # bad password: a wall, not an outage
        ("OperationalError", "28000", "permission_denied"),  # no such role
        ("ProgrammingError", "42501", "permission_denied"),
        ("OperationalError", "08006", "unreachable"),
        ("OperationalError", None, "unreachable"),
        ("OperationalError", "57014", "error"),  # statement timeout
        ("OperationalError", "40P01", "error"),  # deadlock
    ],
)
def test_read_error_kind_by_sqlstate(exc_cls, pgcode, kind) -> None:
    import sqlalchemy.exc as sa_exc

    from orion.self_state.reader import _read_error_kind

    exc = getattr(sa_exc, exc_cls)("SELECT", {}, _PgErr("server said no", pgcode))
    assert _read_error_kind(exc) == kind
    assert _read_error_kind(OSError(13, "Permission denied")) == "unreachable"


def test_cached_fallback_carries_the_read_error_kind() -> None:
    from sqlalchemy.exc import ProgrammingError

    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    rows: dict[str, Any] = {
        "self:definition": {
            "entry_id": "d1", "content": "I am Orion.", "version": 1, "evidence_refs": [],
            "created_at": now - timedelta(days=1), "change_note": "moved",
        }
    }
    reader = SelfStateReader(
        database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)), cache_ttl_sec=0, fail_retry_sec=0
    )
    assert reader.read("chat", now=now).definition.status == "fresh"
    rows["self:definition"] = ProgrammingError("SELECT", {}, _PgErr("permission denied", "42501"))
    cur = reader.read("chat", now=now)
    assert cur.definition.status == "cached_after_read_failure"
    assert cur.definition.read_error == "permission_denied"
    assert cur.definition.text == "I am Orion."


def test_engine_provider_is_read_on_every_query() -> None:
    """Q9: the felt-state reader lends its engine; nothing writes the self reader's _engine."""
    holder: dict[str, Any] = {"engine": _FakeEngine(_rows_handler({"self:definition": None}))}
    reader = SelfStateReader(database_url="postgresql://unused", engine_provider=lambda: holder["engine"],
                             cache_ttl_sec=0)
    assert reader.read("chat").definition.status == "absent"
    second = _FakeEngine(_rows_handler({"self:definition": RuntimeError("down")}))
    holder["engine"] = second
    assert reader.read("chat").definition.status == "read_failed"
    assert second.queries, "the provider's current engine must serve the read"


def test_felt_state_reader_shares_its_engine_without_mutating_the_self_reader() -> None:
    from orion.substrate.felt_state_reader import SubstrateFeltStateReader

    src = (REPO / "orion" / "substrate" / "felt_state_reader.py").read_text()
    assert "_self_reader._engine" not in src
    fs = SubstrateFeltStateReader(enabled=False, database_url="postgresql://unused", max_age_sec=60)
    swapped = _FakeEngine(_rows_handler({"self:definition": None}))
    fs._engine = swapped
    assert fs._self_reader._get_engine() is swapped


def test_over_budget_definition_is_rendered_whole_and_logged(caplog) -> None:
    """Q10: no read cut; a row past the writer's cap is logged so the drift is seen."""
    from orion.curiosity.self_inquiry import SELF_DEFINITION_TEXT_CAP
    from orion.self_state.reader import DEFINITION_TEXT_WARN_CHARS

    assert DEFINITION_TEXT_WARN_CHARS == SELF_DEFINITION_TEXT_CAP
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    long_text = "I am Orion. " * 200
    rows = {"self:definition": {"entry_id": "d9", "content": long_text, "version": 9, "evidence_refs": [],
                                "created_at": now, "change_note": "moved"}}
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    with caplog.at_level("WARNING", logger="orion.self_state.reader"):
        cur = reader.read("chat", now=now)
    assert cur.definition.text == long_text.strip()
    assert "self_state_text_over_budget concept_id=self:definition" in caplog.text


def test_over_budget_showing_note_is_rendered_whole_and_logged(caplog) -> None:
    """Round 3, Q2: the showing note is checked against its own write cap (500), not only the definition."""
    from orion.curiosity.self_showing import SHOWING_NOTE_RENDER_CHARS
    from orion.self_state.reader import SHOWING_TEXT_WARN_CHARS

    assert SHOWING_TEXT_WARN_CHARS == SHOWING_NOTE_RENDER_CHARS
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    long_text = "In chat I stay brief. " * 40
    rows = {
        "self:definition": {"entry_id": "d1", "content": "I am Orion.", "version": 1, "evidence_refs": [],
                            "created_at": now, "change_note": "moved"},
        "self:showing:chat": {"entry_id": "s1", "content": long_text, "version": 1, "evidence_refs": [],
                              "created_at": now},
    }
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    with caplog.at_level("WARNING", logger="orion.self_state.reader"):
        cur = reader.read("chat", now=now)
    assert cur.showing is not None and cur.showing.text == long_text.strip()
    assert "self_state_text_over_budget concept_id=self:showing:chat" in caplog.text
    assert "concept_id=self:definition" not in caplog.text


def test_read_role_rides_from_the_row_onto_the_ctx_payload() -> None:
    """Round 3, Q5: which Postgres role read the self record is carried, so provenance can show it."""
    for sql in (SELF_DEFINITION_SQL,):
        assert "current_user AS read_role" in sql
    from orion.self_state.reader import SELF_BODY_SQL, SELF_SHOWING_SQL

    assert "current_user AS read_role" in SELF_SHOWING_SQL
    assert "current_user AS read_role" in SELF_BODY_SQL
    now = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    rows = {"self:definition": {"entry_id": "d1", "content": "I am Orion.", "version": 1, "evidence_refs": [],
                                "created_at": now, "change_note": "moved", "read_role": "orion_hub"}}
    reader = SelfStateReader(database_url="postgresql://test", engine=_FakeEngine(_rows_handler(rows)))
    ctx: dict = {}
    reader.hydrate_ctx(ctx, surface="chat", now=now)
    assert ctx["orion_self_definition"]["read_role"] == "orion_hub"


def test_self_state_package_and_formatters_import_without_sqlalchemy() -> None:
    """Services without SQLAlchemy (e.g. orion-harness-governor) import the formatters."""
    import os
    import subprocess
    import sys

    script = f"""
import sys

class _BlockSQLAlchemy:
    def find_spec(self, fullname, path, target=None):
        if fullname == "sqlalchemy" or fullname.startswith("sqlalchemy."):
            raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockSQLAlchemy())
sys.modules["sqlalchemy"] = None

import orion.self_state as pkg
import orion.self_state.formatting as fmt
assert "orion.self_state.reader" not in sys.modules
import orion.self_state.reader as rdr

def_rec = pkg.SelfRecord(
    concept_id="self:definition",
    text="I am Orion.",
    version=2,
    entry_id="d2",
    written_at="2026-12-20T00:00:00+00:00",
)
def_line = fmt.format_definition_line(def_rec)
assert def_line is not None and "I am Orion." in def_line
rec = pkg.SelfRecord(
    concept_id="self:showing:chat",
    text="Brief and direct.",
    version=1,
    entry_id="s1",
    written_at="2026-12-20T00:00:00+00:00",
)
assert fmt.format_showing_lines(rec)[1] == "Brief and direct."
assert rdr.format_body_pointer_line(
    pkg.SelfRecord(
        concept_id="self:body",
        text="",
        version=3,
        entry_id="b3",
        written_at="2026-12-20T00:00:00+00:00",
    )
) == "What I am made of (self:body, v3, written 2026-12-20): read the full record in {SELF_BODY_WHERE_TO_READ}."
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
