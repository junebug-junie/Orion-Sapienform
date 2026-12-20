"""Unit tests for Layer A4 act_links contract, R13 derivation, SQL helpers, and migration/grant shape."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orion.grammar.act_links import (
    ACT_LINKS_RETENTION_DAYS,
    ActLinkV1,
    derive_caused_links,
    derive_cites_links,
    find_taken_up_act_ids,
    prune_act_links,
    query_act_links,
    retention_cutoff,
    upsert_act_links,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATION_PATH = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_act_links_v1.sql"
GRANT_PATH = REPO_ROOT / "scripts" / "sql" / "2026-12-20_grant_orion_readonly_act_links.sql"


class _FakeMappings:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def all(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeResult:
    def __init__(self, *, rowcount: int = 1, rows: list[dict[str, Any]] | None = None) -> None:
        self.rowcount = rowcount
        self._rows = rows or []

    def mappings(self) -> _FakeMappings:
        return _FakeMappings(self._rows)


class _FakeConn:
    def __init__(self, results: list[_FakeResult] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._results = list(results or [])

    def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        self.calls.append((str(stmt), dict(params or {})))
        if self._results:
            return self._results.pop(0)
        return _FakeResult(rowcount=1)


def test_act_link_v1_validation_and_utc_normalization():
    naive = datetime(2026, 12, 20, 6, 0, 0)
    link = ActLinkV1(
        from_act_id=" act_a ",
        to_act_id=" act_b ",
        kind="caused",
        evidence_ref="grammar_acts:act_b",
        written_by="act_links.parent_act",
        observed_at=naive,
    )
    assert link.from_act_id == "act_a"
    assert link.to_act_id == "act_b"
    assert link.observed_at.tzinfo == timezone.utc

    # Self-loop rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_a",
            to_act_id="act_a",
            kind="caused",
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
        )

    # Unknown kind rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_a",
            to_act_id="act_b",
            kind="unknown_kind",  # type: ignore[arg-type]
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
        )

    # Extra field rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_a",
            to_act_id="act_b",
            kind="cites",
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
            extra_field="nope",  # type: ignore[call-arg]
        )


def test_r13_derive_caused_links_requires_closed_non_expired_act_and_supports_taken_up_gate():
    t0 = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=5)
    t2 = t0 + timedelta(minutes=10)
    rows = [
        # Root act (no parent)
        {"act_id": "act_root", "parent_act_id": None, "actor": "prime", "closed_at": t0, "outcome_source": "producer"},
        # Closed child by curiosity -> emits caused edge; later cited by reading -> taken up!
        {"act_id": "act_child_taken", "parent_act_id": "act_root", "actor": "curiosity", "closed_at": t1, "outcome_source": "producer"},
        # Closed child by curiosity with NO cross-organ uptake -> emits caused edge for size, NOT depth
        {"act_id": "act_child_unpicked", "parent_act_id": "act_root", "actor": "curiosity", "closed_at": t1, "outcome_source": "producer"},
        # Funded / opened child that NEVER closed -> writes NO edge (R13)
        {"act_id": "act_funded_open", "parent_act_id": "act_root", "actor": "curiosity", "closed_at": None, "outcome_source": None},
        # Expired child (clock closed because producer never finished) -> writes NO edge
        {"act_id": "act_expired", "parent_act_id": "act_root", "actor": "curiosity", "closed_at": t1, "outcome_source": "expired"},
        # Same-organ child of act_child_unpicked -> does NOT count as cross-organ uptake
        {"act_id": "act_same_organ", "parent_act_id": "act_child_unpicked", "actor": "curiosity", "closed_at": t2, "outcome_source": "producer"},
        # Self-parented malformed row -> skipped
        {"act_id": "act_self", "parent_act_id": "act_self", "actor": "prime", "closed_at": t1, "outcome_source": "producer"},
    ]

    # All emitted caused links (episode size): excludes open, expired, and self-loop
    emitted = derive_caused_links(rows)
    assert [(l.from_act_id, l.to_act_id, l.kind) for l in emitted] == [
        ("act_root", "act_child_taken", "caused"),
        ("act_root", "act_child_unpicked", "caused"),
        ("act_child_unpicked", "act_same_organ", "caused"),
    ]
    assert all(l.evidence_ref == f"grammar_acts:{l.to_act_id}" for l in emitted)

    # Reading organ cites act_child_taken -> taken up by another organ (R13)
    cites = [
        ActLinkV1(
            from_act_id="act_reading",
            to_act_id="act_child_taken",
            kind="cites",
            evidence_ref="experience_use:u-1",
            written_by="act_links.experience_use",
            observed_at=t2,
        )
    ]
    taken = find_taken_up_act_ids(rows, cites, act_actors={"act_reading": "hub.world_pulse_read"})
    # act_root was taken up by curiosity's closed child; act_child_taken was taken up by reading's cite;
    # act_child_unpicked was only followed by curiosity itself (same organ) -> NOT taken up.
    assert "act_root" in taken
    assert "act_child_taken" in taken
    assert "act_child_unpicked" not in taken

    depth_links = derive_caused_links(rows, taken_up_only=True, taken_up_act_ids=taken)
    assert [(l.from_act_id, l.to_act_id) for l in depth_links] == [("act_root", "act_child_taken")]

    # Review fix: ISO string timestamps and child closing while parent is still open
    t_open = t0
    t_child_close = t0 + timedelta(minutes=2)
    t_parent_close = t0 + timedelta(minutes=8)
    iso_rows = [
        {"act_id": "p_iso", "parent_act_id": None, "actor": "prime", "opened_at": t_open.isoformat(), "closed_at": t_parent_close.isoformat(), "outcome_source": "producer"},
        {"act_id": "c_iso", "parent_act_id": "p_iso", "actor": "curiosity", "opened_at": t_open.isoformat(), "closed_at": t_child_close.isoformat(), "outcome_source": "producer"},
    ]
    assert len(derive_caused_links(iso_rows)) == 1
    assert "p_iso" in find_taken_up_act_ids(iso_rows)


def test_derive_cites_links_from_experience_use_and_filters_code_cites():
    ts = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    use_rows = [
        # Direct act-prefixed refs
        {
            "use_id": "u1",
            "citing_organ": "prime",
            "citing_ref": "prime_thought:act_p1",
            "event_id": "reading_turn:act_r1",
            "cited_at": ts,
        },
        # Mapped non-act experience ref -> act_id via event_to_act_id
        {
            "use_id": "u2",
            "citing_organ": "curiosity",
            "citing_ref": "curiosity_run:run-7",
            "event_id": "experience:act:act_r1",
            "cited_at": ts,
        },
        # Code-cited organ (field_goals) -> excluded by default
        {
            "use_id": "u3",
            "citing_organ": "field_goals",
            "citing_ref": "act:act_fg1",
            "event_id": "act:act_r1",
            "cited_at": ts,
        },
        # Pipe-marked code cite -> excluded
        {
            "use_id": "u4",
            "citing_organ": "prime",
            "citing_ref": "prime_thought:act_p1|seed:x",
            "event_id": "act:act_r1",
            "cited_at": ts,
        },
        # Self-cite -> skipped
        {
            "use_id": "u5",
            "citing_organ": "prime",
            "citing_ref": "act:act_p1",
            "event_id": "act:act_p1",
            "cited_at": ts,
        },
        # Non-act experience with no mapping -> skipped
        {
            "use_id": "u6",
            "citing_organ": "prime",
            "citing_ref": "act:act_p1",
            "event_id": "memory_episode:m-9",
            "cited_at": ts,
        },
    ]

    links = derive_cites_links(use_rows, event_to_act_id={"curiosity_run:run-7": "act_c7"})
    assert [(l.from_act_id, l.to_act_id, l.kind, l.evidence_ref) for l in links] == [
        ("act_p1", "act_r1", "cites", "experience_use:u1"),
        ("act_c7", "act_r1", "cites", "experience_use:u2"),
    ]


def test_sql_upsert_query_and_90_day_retention_helpers():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)
    link = ActLinkV1(
        from_act_id="act_1",
        to_act_id="act_2",
        kind="caused_candidate",
        evidence_ref="candidate:ev-1",
        written_by="test",
        observed_at=now,
    )

    conn = _FakeConn(
        results=[
            _FakeResult(rowcount=1),
            _FakeResult(rowcount=0),  # duplicate ON CONFLICT DO NOTHING
            _FakeResult(
                rows=[
                    {
                        "from_act_id": "act_1",
                        "to_act_id": "act_2",
                        "kind": "caused_candidate",
                        "evidence_ref": "candidate:ev-1",
                        "written_by": "test",
                        "observed_at": now,
                    }
                ]
            ),
            _FakeResult(rowcount=4),
        ]
    )

    assert upsert_act_links(conn, [link, link]) == 1
    assert "ON CONFLICT (from_act_id, to_act_id, kind, evidence_ref) DO NOTHING" in conn.calls[0][0]

    got = query_act_links(conn, from_act_id="act_1", kind="caused_candidate", limit=50)
    assert got == [link]
    assert conn.calls[2][1]["from_act_id"] == "act_1"
    assert conn.calls[2][1]["kind"] == "caused_candidate"

    deleted = prune_act_links(conn, now=now, retention_days=ACT_LINKS_RETENTION_DAYS)
    assert deleted == 4
    assert conn.calls[3][1]["cutoff"] == now - timedelta(days=90)

    # Enforces >= 90 day retention floor
    assert retention_cutoff(now, retention_days=120) == now - timedelta(days=120)
    with pytest.raises(ValueError, match=">= 90"):
        retention_cutoff(now, retention_days=30)
    with pytest.raises(ValueError, match=">= 90"):
        prune_act_links(conn, now=now, retention_days=89)


def test_migration_and_readonly_grant_sql_contract_shape():
    mig = MIGRATION_PATH.read_text(encoding="utf-8")
    assert "-- ORION-MIGRATION-REQUIRED-BY: none " in mig
    assert "CREATE TABLE IF NOT EXISTS act_links" in mig
    assert "CHECK (kind IN ('caused', 'cites', 'caused_candidate'))" in mig
    assert "PRIMARY KEY (from_act_id, to_act_id, kind, evidence_ref)" in mig
    assert "idx_act_links_observed" in mig
    # R29: no GRANT / CREATE VIEW inside a migration file
    assert "GRANT " not in mig
    assert "CREATE OR REPLACE VIEW" not in mig

    grant = GRANT_PATH.read_text(encoding="utf-8")
    assert "CREATE OR REPLACE VIEW orion_scope.act_links" in grant
    assert "security_barrier = true" in grant
    assert "REVOKE ALL ON public.act_links FROM orion_readonly;" in grant
    assert "GRANT SELECT ON orion_scope.act_links TO orion_readonly;" in grant
    assert "curiosity_replica_plan:%" in grant
