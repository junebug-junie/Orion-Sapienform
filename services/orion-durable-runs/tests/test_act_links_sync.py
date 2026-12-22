"""Unit tests for Layer A4 periodic act_links writer, 90-day pruner, and blind-gate drop counts (issue #5567)."""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.act_links_sync import ActLinksSyncLoop, run_act_links_sync_once  # noqa: E402
from orion.grammar.act_links import ACT_LINKS_RETENTION_DAYS, compute_blind_gate_drop_counts  # noqa: E402


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 0) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeTx:
    async def __aenter__(self) -> "_FakeTx":
        return self

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _FakeConn:
    def __init__(self, db: "_FakeActLinksDB") -> None:
        self._db = db

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    async def execute(self, sql: str, params: dict[str, Any] | None = None) -> _FakeCursor:
        return self._db.execute(sql, params or {})


class _FakeConnCM:
    def __init__(self, db: "_FakeActLinksDB") -> None:
        self._db = db

    async def __aenter__(self) -> _FakeConn:
        return _FakeConn(self._db)

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _FakeActLinksDB:
    """In-memory async Postgres pool stand-in matching act_links_sync SQL contracts."""

    def __init__(
        self,
        *,
        grammar_acts: list[dict[str, Any]] | None = None,
        experience_use: list[dict[str, Any]] | None = None,
        temporal_self_events: list[dict[str, Any]] | None = None,
        initial_act_links: list[dict[str, Any]] | None = None,
        raise_on_execute: Exception | None = None,
    ) -> None:
        self.grammar_acts = list(grammar_acts or [])
        self.experience_use = list(experience_use or [])
        self.temporal_self_events = list(temporal_self_events or [])
        self.act_links: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for row in initial_act_links or []:
            key = (row["from_act_id"], row["to_act_id"], row["kind"], row["evidence_ref"])
            self.act_links[key] = dict(row)
        self.raise_on_execute = raise_on_execute
        self.delete_calls = 0
        self.statements: list[str] = []

    def connection(self) -> _FakeConnCM:
        return _FakeConnCM(self)

    def execute(self, sql: str, params: dict[str, Any]) -> _FakeCursor:
        self.statements.append(sql.strip())
        if self.raise_on_execute is not None and "SET LOCAL" not in sql:
            raise self.raise_on_execute
        s = sql.strip()
        if s.startswith("SET LOCAL"):
            return _FakeCursor()
        if "SELECT EXISTS (SELECT 1 FROM public.act_links" in s:
            return _FakeCursor([{"has_rows": bool(self.act_links)}])
        if "WHERE act_id = ANY(" in s:
            wanted = set(params["act_ids"])
            return _FakeCursor([r for r in self.grammar_acts if r["act_id"] in wanted])
        if "FROM public.grammar_acts" in s and "LEFT JOIN" not in s:
            lo = params["lo"]
            ref_lo = params["ref_lo"]
            hi = params["hi"]
            out = []
            for r in self.grammar_acts:
                closed = r.get("closed_at")
                opened = r.get("opened_at")
                if (closed is not None and lo < closed <= hi) or (opened is not None and ref_lo < opened <= hi):
                    out.append(r)
            return _FakeCursor(out)
        if "FROM public.experience_use" in s:
            lo = params["lo"]
            hi = params["hi"]
            return _FakeCursor([r for r in self.experience_use if lo < r["cited_at"] <= hi])
        if "FROM public.temporal_self_event" in s:
            return _FakeCursor([r for r in self.temporal_self_events if r.get("source_table") == "grammar_acts"])
        if s.startswith("INSERT INTO public.act_links"):
            key = (
                params["from_act_id"],
                params["to_act_id"],
                params["kind"],
                params["evidence_ref"],
            )
            if key in self.act_links:
                return _FakeCursor(rowcount=0)
            self.act_links[key] = dict(params)
            return _FakeCursor(rowcount=1)
        if s.startswith("DELETE FROM public.act_links"):
            self.delete_calls += 1
            cutoff = params["cutoff"]
            doomed = [k for k, v in self.act_links.items() if v["observed_at"] < cutoff]
            for k in doomed:
                del self.act_links[k]
            return _FakeCursor(rowcount=len(doomed))
        if "FROM public.act_links l" in s:
            counts = compute_blind_gate_drop_counts(self.act_links.values(), self.grammar_acts)
            return _FakeCursor(
                [
                    {
                        "public_count": counts.public_count,
                        "view_visible_count": counts.view_visible_count,
                        "from_hidden_in_grammar_acts": counts.from_hidden_in_grammar_acts,
                        "to_hidden_in_grammar_acts": counts.to_hidden_in_grammar_acts,
                        "evidence_ref_arm_word": counts.evidence_ref_arm_word,
                        "missing_endpoint_in_grammar_acts": counts.missing_endpoint_in_grammar_acts,
                    }
                ]
            )
        raise AssertionError(f"unexpected SQL in test double: {s[:120]}")


def test_act_links_sync_inserts_resolves_cites_prunes_and_logs_blind_gate_counts(caplog):
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    # Valid visible acts
    act_parent_old = "act_000000000000000000000001"  # outside window, fetched by parent_act_id lookup
    act_child = "act_000000000000000000000002"       # curiosity.replica.answer -> caused from prime
    act_prime = "act_000000000000000000000003"       # prime thought resolved via temporal_self_event related_refs
    act_reading = "act_000000000000000000000004"     # reading_turn resolved via act_id prefix
    act_direct = "act_000000000000000000000005"      # direct act:<id> citing_ref
    act_objref = "act_000000000000000000000006"      # resolved via unique grammar_acts.object_ref
    # Hidden replica-plan acts (MUST NEVER appear in logs!)
    hidden_from = "act_deadbeef0000000000000011"
    hidden_to = "act_deadbeef0000000000000022"
    missing_act = "act_missing0000000000000033"

    grammar_acts = [
        {
            "act_id": act_parent_old,
            "parent_act_id": None,
            "actor": "prime",
            "object_ref": "curiosity_focus:f1",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(days=120),
            "closed_at": now - timedelta(days=120),
            "outcome_source": "producer",
        },
        {
            "act_id": act_child,
            "parent_act_id": act_parent_old,
            "actor": "curiosity.replica.answer",
            "object_ref": "curiosity_focus:f1",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=2),
            "closed_at": now - timedelta(hours=1),
            "outcome_source": "producer",
        },
        {
            "act_id": act_prime,
            "parent_act_id": None,
            "actor": "prime",
            "object_ref": "prime_thought:aaaa1111bbbb2222",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=3),
            "closed_at": now - timedelta(hours=2),
            "outcome_source": "producer",
        },
        {
            "act_id": act_reading,
            "parent_act_id": None,
            "actor": "hub.world_pulse_read",
            "object_ref": "https://example.org/r",
            "correlation_id": "corr-reading-1",
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=4),
            "closed_at": now - timedelta(hours=3),
            "outcome_source": "producer",
        },
        {
            "act_id": act_direct,
            "parent_act_id": None,
            "actor": "durable.curiosity_investigate",
            "object_ref": "durable_run:run-direct",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=2),
            "closed_at": now - timedelta(hours=1),
            "outcome_source": "producer",
        },
        {
            "act_id": act_objref,
            "parent_act_id": None,
            "actor": "thought.painting",
            "object_ref": "visual_run:vr-999",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=2),
            "closed_at": now - timedelta(hours=1),
            "outcome_source": "producer",
        },
        {
            "act_id": hidden_from,
            "parent_act_id": None,
            "actor": "curiosity.replica",
            "object_ref": "curiosity_replica_plan:secret-plan-from",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=5),
            "closed_at": now - timedelta(hours=4),
            "outcome_source": "producer",
        },
        {
            "act_id": hidden_to,
            "parent_act_id": act_prime,
            "actor": "curiosity.replica",
            "object_ref": "curiosity_replica_plan:secret-plan-to",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=2),
            "closed_at": now - timedelta(hours=1),
            "outcome_source": "producer",
        },
    ]

    experience_use = [
        # 1. Resolved via temporal_self_event related_refs (prime_thought:<short>) -> reading_turn:<act_id>
        {
            "use_id": "u-tse",
            "event_id": f"reading_turn:{act_reading}",
            "citing_organ": "prime",
            "citing_ref": "prime_thought:short_ref_from_tse",
            "shown_id": "s1",
            "cited_at": now - timedelta(minutes=30),
        },
        # 2. Direct act:<act_id> citing_ref -> reading_turn:<act_id>
        {
            "use_id": "u-direct",
            "event_id": f"reading_turn:{act_reading}",
            "citing_organ": "curiosity",
            "citing_ref": f"act:{act_direct}",
            "shown_id": "s2",
            "cited_at": now - timedelta(minutes=25),
        },
        # 3. Resolved via unique grammar_acts.object_ref (visual_run:vr-999)
        {
            "use_id": "u-objref",
            "event_id": f"reading_turn:{act_reading}",
            "citing_organ": "painting",
            "citing_ref": "visual_run:vr-999",
            "shown_id": "s3",
            "cited_at": now - timedelta(minutes=20),
        },
    ]

    tse_rows = [
        {
            "event_id": f"prime_thought:{act_prime}",
            "source_table": "grammar_acts",
            "source_ref": act_prime,
            "related_refs": [f"act:{act_prime}", "prime_thought:short_ref_from_tse"],
        }
    ]

    # Seed existing rows to exercise pruning (>90 days old) and all 4 blind-gate drop reasons:
    initial_act_links = [
        # Old row (>90 days) -> should be pruned
        {
            "from_act_id": act_parent_old,
            "to_act_id": act_reading,
            "kind": "cites",
            "evidence_ref": "experience_use:old-91d",
            "written_by": "test",
            "observed_at": now - timedelta(days=91),
        },
        # Reason 1: from_hidden_in_grammar_acts
        {
            "from_act_id": hidden_from,
            "to_act_id": act_reading,
            "kind": "caused",
            "evidence_ref": "grammar_acts:visible-ref-1",
            "written_by": "test",
            "observed_at": now - timedelta(days=1),
        },
        # Reason 3: evidence_ref_arm_word (treated arm word in evidence_ref)
        {
            "from_act_id": act_prime,
            "to_act_id": act_reading,
            "kind": "cites",
            "evidence_ref": "replica:treated:ev-9",
            "written_by": "test",
            "observed_at": now - timedelta(days=1),
        },
        # Reason 4: missing_endpoint_in_grammar_acts
        {
            "from_act_id": missing_act,
            "to_act_id": act_reading,
            "kind": "cites",
            "evidence_ref": "experience_use:missing-ep",
            "written_by": "test",
            "observed_at": now - timedelta(days=1),
        },
    ]

    db = _FakeActLinksDB(
        grammar_acts=grammar_acts,
        experience_use=experience_use,
        temporal_self_events=tse_rows,
        initial_act_links=initial_act_links,
    )

    caplog.set_level(logging.INFO, logger="orion-durable-runs.act_links_sync")
    result = asyncio.run(
        run_act_links_sync_once(
            db,
            now=now,
            retention_days=ACT_LINKS_RETENTION_DAYS,
            run_prune=True,
        )
    )

    # Derived:
    #   caused: (act_parent_old -> act_child), (act_prime -> hidden_to)  [2 rows]
    #   cites:  (act_prime -> act_reading), (act_direct -> act_reading), (act_objref -> act_reading) [3 rows]
    assert result.caused_derived == 2
    assert result.cites_derived == 3
    assert result.inserted == 5
    assert result.pruned == 1

    # Verify exact blind-gate counts across all 4 reasons:
    # Remaining rows after prune = 3 seeded + 5 inserted = 8 public rows:
    #   visible (4): (act_parent_old->act_child), (act_prime->act_reading),
    #                (act_direct->act_reading), (act_objref->act_reading)
    #   hidden (4):
    #     1 from_hidden_in_grammar_acts: (hidden_from -> act_reading)
    #     1 to_hidden_in_grammar_acts:   (act_prime -> hidden_to)
    #     1 evidence_ref_arm_word:       (act_prime -> act_reading, evidence_ref="replica:treated:ev-9")
    #     1 missing_endpoint_in_grammar_acts: (missing_act -> act_reading)
    hg = result.hidden_by_blind_gate
    assert hg.public_count == 8
    assert hg.view_visible_count == 4
    assert hg.total == 4
    assert hg.from_hidden_in_grammar_acts == 1
    assert hg.to_hidden_in_grammar_acts == 1
    assert hg.evidence_ref_arm_word == 1
    assert hg.missing_endpoint_in_grammar_acts == 1

    # Structured log verification: has required fields AND leaks ZERO hidden act IDs or arm words!
    sync_logs = [rec.getMessage() for rec in caplog.records if "act_links_sync_pass" in rec.getMessage()]
    assert len(sync_logs) == 1
    msg = sync_logs[0]
    assert "inserted=5" in msg
    assert "pruned=1" in msg
    assert "hidden_by_blind_gate=" in msg
    assert f"run_at={now.isoformat()}" in msg
    for forbidden in (hidden_from, hidden_to, missing_act, "treated", "control", "holdback", "curiosity_replica_plan"):
        assert forbidden not in msg
    log_dict = result.as_log_dict()
    assert all(isinstance(v, int) for v in log_dict["hidden_by_blind_gate"].values())
    # Every table-touching SQL statement must be schema-qualified with public. (search_path safety)
    for stmt in db.statements:
        if not stmt.startswith("SET LOCAL"):
            assert "public." in stmt, f"unqualified SQL statement: {stmt}"


def test_a_citing_act_links_only_when_the_ledger_holds_it_even_outside_the_window():
    """Issue #5591: the caller computes citing_act_id. The sync looks up one it did not read, and drops one nobody opened."""
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    old_run, cited, never_opened = ("act_0000000000000000000000a1", "act_0000000000000000000000a2",
                                    "act_0000000000000000000000a3")

    def act(act_id, opened):
        return {"act_id": act_id, "parent_act_id": None, "actor": "durable.curiosity_investigate", "object_ref": None,
                "correlation_id": None, "open_event_id": None, "close_event_id": None, "opened_at": opened,
                "closed_at": None, "outcome_source": None}

    def use(use_id, citing_act_id):
        return {"use_id": use_id, "event_id": f"reading_turn:{cited}", "citing_organ": "curiosity",
                "citing_ref": f"curiosity_run:{use_id}", "citing_act_id": citing_act_id, "shown_id": "s",
                "cited_at": now - timedelta(minutes=5)}

    db = _FakeActLinksDB(
        grammar_acts=[act(old_run, now - timedelta(days=30)), act(cited, now - timedelta(hours=3))],
        experience_use=[use("u-old", old_run), use("u-none", never_opened)],
        # One kept row, so the pass uses the 4 day window and not the first-pass backfill.
        initial_act_links=[{"from_act_id": cited, "to_act_id": old_run, "kind": "cites", "evidence_ref": "kept",
                            "written_by": "test", "observed_at": now - timedelta(days=1)}])
    result = asyncio.run(run_act_links_sync_once(db, now=now))
    assert result.cites_derived == 1
    assert (old_run, cited, "cites", "experience_use:u-old") in db.act_links
    assert not any(never_opened in key for key in db.act_links)
    # The missing one is counted, so a broken sender does not look like a quiet week.
    assert (result.cites_with_act, result.cites_act_not_in_ledger) == (2, 1)
    assert result.as_log_dict()["cites_act_not_in_ledger"] == 1


def test_act_links_sync_loop_prunes_once_per_day_and_handles_missing_grant():
    clock = [datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)]
    db = _FakeActLinksDB()
    loop = ActLinksSyncLoop(db, retention_days=90, now=lambda: clock[0])
    assert loop.health()["status"] == "starting"

    # Pass 1: prunes
    r1 = asyncio.run(loop.tick())
    assert r1 is not None
    assert db.delete_calls == 1
    assert loop.passes == 1
    assert loop.health()["status"] == "ok"
    assert loop.health()["consecutive_failures"] == 0

    # Pass 2 (15 min later): skips prune
    clock[0] = clock[0] + timedelta(minutes=15)
    r2 = asyncio.run(loop.tick())
    assert r2 is not None
    assert db.delete_calls == 1
    assert loop.passes == 2

    # Pass 3 (24 h after pass 1): prunes again
    clock[0] = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    r3 = asyncio.run(loop.tick())
    assert r3 is not None
    assert db.delete_calls == 2
    assert loop.passes == 3
    assert loop.health()["last_error"] is None

    # Retention floor (< 90 days) refused immediately
    with pytest.raises(ValueError, match=">= 90"):
        ActLinksSyncLoop(db, retention_days=30)

    # Missing table/privilege handled cleanly without raising, clearly surfaced as degraded
    class InsufficientPrivilege(Exception):
        sqlstate = "42501"

    denied_db = _FakeActLinksDB(raise_on_execute=InsufficientPrivilege("permission denied for table act_links"))
    denied_loop = ActLinksSyncLoop(denied_db, retention_days=90, now=lambda: clock[0])
    assert asyncio.run(denied_loop.tick()) is None
    assert denied_loop.health()["status"] == "degraded"
    assert denied_loop.health()["passes"] == 0
    assert denied_loop.health()["consecutive_failures"] == 1
    assert "InsufficientPrivilege" in (denied_loop.health()["last_error"] or "")


def test_drop_count_read_failure_does_not_roll_back_committed_act_links_writes():
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    parent = "act_000000000000000000000010"
    child = "act_000000000000000000000011"
    grammar_acts = [
        {
            "act_id": parent,
            "parent_act_id": None,
            "actor": "prime",
            "object_ref": "curiosity_focus:f1",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=3),
            "closed_at": now - timedelta(hours=2),
            "outcome_source": "producer",
        },
        {
            "act_id": child,
            "parent_act_id": parent,
            "actor": "curiosity.replica.answer",
            "object_ref": "curiosity_focus:f1",
            "correlation_id": None,
            "open_event_id": None,
            "close_event_id": None,
            "opened_at": now - timedelta(hours=2),
            "closed_at": now - timedelta(hours=1),
            "outcome_source": "producer",
        },
    ]

    class _FailDropCountDB(_FakeActLinksDB):
        def execute(self, sql: str, params: dict[str, Any]) -> _FakeCursor:
            if "FROM public.act_links l" in sql:
                raise RuntimeError("transient read error on drop counts")
            return super().execute(sql, params)

    db = _FailDropCountDB(grammar_acts=grammar_acts)
    res = asyncio.run(run_act_links_sync_once(db, now=now, run_prune=False))
    assert res.inserted == 1
    assert len(db.act_links) == 1
    # A failed count read is unknown, never a false zero (Orion review round 2, question 6).
    assert res.hidden_by_blind_gate is None
    assert res.skipped_reason == "drop_count_read_failed"
    assert res.as_log_dict()["hidden_by_blind_gate"] is None
    assert res.as_log_dict()["skipped_reason"] == "drop_count_read_failed"
    # /health must not read "ok" when the count read failed.
    loop = ActLinksSyncLoop(_FailDropCountDB(grammar_acts=grammar_acts), retention_days=90, now=lambda: now)
    assert asyncio.run(loop.tick()) is not None
    assert loop.health()["status"] == "partial"
    assert loop.health()["last"]["skipped_reason"] == "drop_count_read_failed"


def test_first_pass_on_empty_table_backfills_the_configured_retention_window():
    # A raised ACT_LINKS_RETENTION_DAYS must widen the first backfill too, not stop at the 90-day floor.
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    for retention_days in (90, 180):
        db = _FakeActLinksDB()
        seen: list[datetime] = []
        real_execute = db.execute

        def spy(sql: str, params: dict[str, Any], _real=real_execute, _seen=seen) -> Any:
            if "FROM public.grammar_acts" in sql and "LEFT JOIN" not in sql and "ANY(" not in sql:
                _seen.append(params["lo"])
            return _real(sql, params)

        db.execute = spy  # type: ignore[method-assign]
        asyncio.run(run_act_links_sync_once(db, now=now, retention_days=retention_days))
        assert seen == [now - timedelta(days=retention_days)]
