"""Unit tests for Layer A4 act_links contract, R13 derivation, SQL helpers, and migration/grant shape."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import re

import pytest
from pydantic import ValidationError

from orion.grammar.act_links import (
    ACT_LINKS_RETENTION_DAYS,
    PRUNE_ACT_LINKS_PG_SQL,
    UPSERT_ACT_LINK_PG_SQL,
    ActLinkV1,
    actor_to_organ,
    build_ref_to_act_id_map,
    compute_blind_gate_drop_counts,
    derive_caused_links,
    derive_cites_links,
    find_taken_up_act_ids,
    is_valid_act_id,
    retention_cutoff,
)
from orion.integration.organs import load_organs

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATION_PATH = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_act_links_v1.sql"
GRANT_PATH = REPO_ROOT / "scripts" / "sql" / "2026-12-20_grant_orion_readonly_act_links.sql"


def test_actor_to_organ_maps_every_live_actor_against_organs_yaml():
    valid_organs = set((load_organs().raw or {}).keys())
    live_actors = {
        "hub.world_pulse_read": "reading",
        "actions.journal": "memory",
        "prime": "prime",
        "durable.session_roundup": "chat",
        "durable.pr_field_note": "memory",
        "hub.retro_watch": "play",
        "vision.ask": "camera",
        "thought.painting": "painting",
        "hub.outreach": "chat",
        "hub.chat_reply": "chat",
        "durable.curiosity_investigate": "curiosity",
        "durable.self_sense_eval": "metacognition",
        "durable.self_inquiry": "curiosity",
        "thought.dream_hop": "painting",
        "aitown.session": "play",
        "hub.retro_commentary": "play",
        "topic_foundry.run": "memory",
        "dream.cycle": "dream",
        "curiosity.replica": "curiosity",
        "durable.consult_orion_turn": "chat",
        "durable.journal_compose": "memory",
        "hub.retro_leisure": "play",
        "durable.reminiscence": "memory",
        "hub.promise": "chat",
        "hub.retro_coplay": "play",
        "durable.intention": "intention",
        "curiosity.replica.answer": "curiosity",
        "orion.look": "camera",
        "orion-body-runtime": "physical_body",
        "orion.look_check": "camera",
        "durable.letter_chore": "chores",
        "vision.room_arrival": "camera",  # no organ owned it before the acts list
    }
    for actor, expected_organ in live_actors.items():
        got = actor_to_organ(actor)
        assert got == expected_organ, f"{actor} -> {got!r}, expected {expected_organ!r}"
        assert got in valid_organs

    # Unknown actors fail closed (return None)
    assert actor_to_organ("mystery.actor") is None
    assert actor_to_organ("") is None
    # A family that files no act of its own is not an actor.
    assert actor_to_organ("thought.reverie") is None


def test_a_retired_actor_keeps_its_organ(monkeypatch):
    from types import SimpleNamespace

    from orion.grammar import act_links

    raw = {"camera": {"acts": ["vision.ask"], "retired_acts": {"vision.old": {"last": "x", "why": "renamed"}}}}
    monkeypatch.setattr(act_links, "load_organs", lambda: SimpleNamespace(raw=raw))
    act_links.default_actor_organ_map.cache_clear()
    try:
        assert dict(act_links.default_actor_organ_map()) == {"vision.ask": "camera", "vision.old": "camera"}
    finally:
        act_links.default_actor_organ_map.cache_clear()


def test_act_link_v1_validation_and_utc_normalization():
    naive = datetime(2026, 12, 20, 6, 0, 0)
    link = ActLinkV1(
        from_act_id=" act_0000000000000001 ",
        to_act_id=" act_0000000000000002 ",
        kind="caused",
        evidence_ref="grammar_acts:act_0000000000000002",
        written_by="act_links.parent_act",
        observed_at=naive,
    )
    assert link.from_act_id == "act_0000000000000001"
    assert link.to_act_id == "act_0000000000000002"
    assert link.observed_at.tzinfo == timezone.utc

    # Self-loop rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_0000000000000001",
            to_act_id="act_0000000000000001",
            kind="caused",
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
        )

    # Unknown kind rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_0000000000000001",
            to_act_id="act_0000000000000002",
            kind="unknown_kind",  # type: ignore[arg-type]
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
        )

    # Extra field rejected
    with pytest.raises(ValidationError):
        ActLinkV1(
            from_act_id="act_0000000000000001",
            to_act_id="act_0000000000000002",
            kind="cites",
            evidence_ref="ev",
            written_by="w",
            observed_at=naive,
            extra_field="nope",  # type: ignore[call-arg]
        )


def test_r13_derive_caused_links_distinguishes_caused_vs_caused_candidate_by_organ():
    t0 = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=5)
    t2 = t0 + timedelta(minutes=10)
    rows = [
        # Root Prime act on a curiosity_focus work item
        {
            "act_id": "act_0000000000000001",
            "parent_act_id": None,
            "actor": "prime",
            "object_ref": "curiosity_focus:f1",
            "opened_at": t0,
            "closed_at": t0,
            "outcome_source": "producer",
        },
        # Cross-organ child (prime -> curiosity.replica.answer) with DISTINCT object_ref -> caused
        {
            "act_id": "act_0000000000000002",
            "parent_act_id": "act_0000000000000001",
            "actor": "curiosity.replica.answer",
            "object_ref": "replica_answer:a1",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
        # Cross-organ handoff (prime -> curiosity.replica.answer) sharing curiosity_focus object_ref -> caused
        # (matches the 24 real live prime -> curiosity.replica.answer pairs in grammar_acts)
        {
            "act_id": "act_0000000000000003",
            "parent_act_id": "act_0000000000000001",
            "actor": "curiosity.replica.answer",
            "object_ref": "curiosity_focus:f1",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
        # Same-organ child (hub.chat_reply -> hub.promise, both organ="chat") -> caused_candidate
        {
            "act_id": "act_0000000000000004",
            "parent_act_id": None,
            "actor": "hub.chat_reply",
            "object_ref": "juniper",
            "opened_at": t0,
            "closed_at": t0,
            "outcome_source": "producer",
        },
        {
            "act_id": "act_0000000000000005",
            "parent_act_id": "act_0000000000000004",
            "actor": "hub.promise",
            "object_ref": "juniper",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
        # Same-organ child (prime -> prime, even with distinct object_ref) -> caused_candidate
        {
            "act_id": "act_0000000000000006",
            "parent_act_id": "act_0000000000000001",
            "actor": "prime",
            "object_ref": "curiosity_focus:f9",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
        # Unknown-organ child -> caused_candidate (fail closed)
        {
            "act_id": "act_0000000000000010",
            "parent_act_id": "act_0000000000000001",
            "actor": "mystery.actor",
            "object_ref": "other:x",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
        # Funded / opened child that NEVER closed -> writes NO edge (R13)
        {
            "act_id": "act_0000000000000007",
            "parent_act_id": "act_0000000000000001",
            "actor": "curiosity.replica.answer",
            "object_ref": "replica_answer:open",
            "opened_at": t0,
            "closed_at": None,
            "outcome_source": None,
        },
        # Expired child -> writes NO edge
        {
            "act_id": "act_0000000000000008",
            "parent_act_id": "act_0000000000000001",
            "actor": "curiosity.replica.answer",
            "object_ref": "replica_answer:exp",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "expired",
        },
        # Self-parented malformed row -> skipped
        {
            "act_id": "act_0000000000000009",
            "parent_act_id": "act_0000000000000009",
            "actor": "prime",
            "object_ref": "prime_thought:self",
            "opened_at": t0,
            "closed_at": t1,
            "outcome_source": "producer",
        },
    ]

    emitted = derive_caused_links(rows)
    assert [(l.from_act_id, l.to_act_id, l.kind) for l in emitted] == [
        ("act_0000000000000001", "act_0000000000000002", "caused"),
        ("act_0000000000000001", "act_0000000000000003", "caused"),
        ("act_0000000000000004", "act_0000000000000005", "caused_candidate"),
        ("act_0000000000000001", "act_0000000000000006", "caused_candidate"),
        ("act_0000000000000001", "act_0000000000000010", "caused_candidate"),
    ]
    assert all(l.evidence_ref == f"grammar_acts:{l.to_act_id}" for l in emitted)

    # Reading organ cites act_0000000000000002 -> taken up by another organ (reading != curiosity)
    cites = [
        ActLinkV1(
            from_act_id="act_0000000000000099",
            to_act_id="act_0000000000000002",
            kind="cites",
            evidence_ref="experience_use:u-1",
            written_by="act_links.experience_use",
            observed_at=t2,
        )
    ]
    taken = find_taken_up_act_ids(rows, cites, act_actors={"act_0000000000000099": "hub.world_pulse_read"})
    # act_...0001 (prime) was taken up by curiosity's closed child;
    # act_...0002 (curiosity) was taken up by reading's cite;
    # act_...0004 (hub.chat_reply) was ONLY followed by hub.promise (same organ "chat") -> NOT taken up!
    assert "act_0000000000000001" in taken
    assert "act_0000000000000002" in taken
    assert "act_0000000000000004" not in taken

    depth_links = derive_caused_links(rows, taken_up_only=True, taken_up_act_ids=taken)
    assert [(l.from_act_id, l.to_act_id, l.kind) for l in depth_links] == [
        ("act_0000000000000001", "act_0000000000000002", "caused")
    ]

    # ISO string timestamps and child closing while parent is still open
    t_open = t0
    t_child_close = t0 + timedelta(minutes=2)
    t_parent_close = t0 + timedelta(minutes=8)
    iso_rows = [
        {
            "act_id": "act_aaaa000000000001",
            "parent_act_id": None,
            "actor": "prime",
            "object_ref": "prime_thought:p",
            "opened_at": t_open.isoformat(),
            "closed_at": t_parent_close.isoformat(),
            "outcome_source": "producer",
        },
        {
            "act_id": "act_bbbb000000000002",
            "parent_act_id": "act_aaaa000000000001",
            "actor": "curiosity.replica.answer",
            "object_ref": "replica_answer:c",
            "opened_at": t_open.isoformat(),
            "closed_at": t_child_close.isoformat(),
            "outcome_source": "producer",
        },
    ]
    iso_links = derive_caused_links(iso_rows)
    assert len(iso_links) == 1 and iso_links[0].kind == "caused"
    assert "act_aaaa000000000001" in find_taken_up_act_ids(iso_rows)


def test_derive_cites_links_validates_real_act_id_shape_and_filters_code_cites():
    ts = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    p1 = "act_0123456789abcdef01234567"
    r1 = "act_fedcba9876543210fedcba98"
    c7 = "act_aabbccddeeff001122334455"
    fg1 = "act_111122223333444455556666"

    assert is_valid_act_id(p1) is True
    assert is_valid_act_id("act_short") is False
    assert is_valid_act_id("seed-12345678") is False

    use_rows = [
        # Valid act-prefixed refs with real act_<hex> ids
        {
            "use_id": "u1",
            "citing_organ": "prime",
            "citing_ref": f"prime_thought:{p1}",
            "event_id": f"reading_turn:{r1}",
            "cited_at": ts,
        },
        # Mapped non-act experience ref -> valid act_id via event_to_act_id
        {
            "use_id": "u2",
            "citing_organ": "curiosity",
            "citing_ref": "curiosity_run:run-7",
            "event_id": f"experience:act:{r1}",
            "cited_at": ts,
        },
        # Code-cited organ (field_goals) -> excluded by default
        {
            "use_id": "u3",
            "citing_organ": "field_goals",
            "citing_ref": f"act:{fg1}",
            "event_id": f"act:{r1}",
            "cited_at": ts,
        },
        # Pipe-marked code cite -> excluded
        {
            "use_id": "u4",
            "citing_organ": "prime",
            "citing_ref": f"prime_thought:{p1}|seed:x",
            "event_id": f"act:{r1}",
            "cited_at": ts,
        },
        # Self-cite -> skipped
        {
            "use_id": "u5",
            "citing_organ": "prime",
            "citing_ref": f"act:{p1}",
            "event_id": f"act:{p1}",
            "cited_at": ts,
        },
        # Q9 regression: non-act ids under reading_turn:/replica_thought:/act: MUST be rejected
        {
            "use_id": "u6",
            "citing_organ": "prime",
            "citing_ref": f"prime_thought:{p1}",
            "event_id": "replica_thought:non_act_event_id",
            "cited_at": ts,
        },
        {
            "use_id": "u7",
            "citing_organ": "prime",
            "citing_ref": "reading_turn:seed-12345",
            "event_id": f"act:{r1}",
            "cited_at": ts,
        },
        # Q9 regression: event_to_act_id returning a non-act id MUST also be rejected
        {
            "use_id": "u8",
            "citing_organ": "curiosity",
            "citing_ref": "curiosity_run:bad-map",
            "event_id": f"act:{r1}",
            "cited_at": ts,
        },
    ]

    links = derive_cites_links(
        use_rows,
        event_to_act_id={
            "curiosity_run:run-7": c7,
            "curiosity_run:bad-map": "not_an_act_id",
        },
    )
    assert [(l.from_act_id, l.to_act_id, l.kind, l.evidence_ref) for l in links] == [
        (p1, r1, "cites", "experience_use:u1"),
        (c7, r1, "cites", "experience_use:u2"),
    ]


def test_write_sql_is_public_qualified_and_90_day_retention_floor():
    # The only act_links writer SQL is the psycopg pair, aimed at public.act_links by name, so a
    # search_path of orion_scope, public can never redirect a write onto the blind-gated view.
    for stmt in (UPSERT_ACT_LINK_PG_SQL, PRUNE_ACT_LINKS_PG_SQL):
        assert re.search(r"\b(INTO|FROM)\s+public\.act_links\b", stmt), stmt
        assert not re.search(r"\b(INTO|FROM)\s+act_links\b", stmt), stmt
    assert "ON CONFLICT (from_act_id, to_act_id, kind, evidence_ref) DO NOTHING" in UPSERT_ACT_LINK_PG_SQL

    now = datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)
    assert retention_cutoff(now, retention_days=ACT_LINKS_RETENTION_DAYS) == now - timedelta(days=90)
    assert retention_cutoff(now, retention_days=120) == now - timedelta(days=120)
    with pytest.raises(ValueError, match=">= 90"):
        retention_cutoff(now, retention_days=30)


def test_library_has_no_unqualified_act_links_sql():
    src = (REPO_ROOT / "orion" / "grammar" / "act_links.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(INSERT INTO|DELETE FROM|UPDATE)\s+act_links\b", src)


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
    # Q9 blind-gate tightening: BOTH endpoints must resolve to visible rows in orion_scope.grammar_acts
    assert "FROM orion_scope.grammar_acts g_from" in grant
    assert "g_from.act_id = l.from_act_id" in grant
    assert "FROM orion_scope.grammar_acts g_to" in grant
    assert "g_to.act_id = l.to_act_id" in grant


def test_build_ref_to_act_id_map_and_citing_act_id_resolution():
    ts = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    a1 = "act_111111111111111111111111"
    a2 = "act_222222222222222222222222"
    a3 = "act_333333333333333333333333"
    a4 = "act_444444444444444444444444"

    act_rows = [
        {
            "act_id": a1,
            "object_ref": "visual_run:unique-v1",
            "correlation_id": "corr-unique-1",
            "open_event_id": "open-ev-1",
            "close_event_id": "close-ev-1",
        },
        {
            "act_id": a2,
            "object_ref": "juniper",  # shared/ambiguous -> must fail closed!
            "correlation_id": "corr-shared",
            "open_event_id": "open-ev-2",
            "close_event_id": None,
        },
        {
            "act_id": a3,
            "object_ref": "juniper",  # collides with a2
            "correlation_id": "corr-shared",
            "open_event_id": "open-ev-3",
            "close_event_id": None,
        },
    ]
    tse_rows = [
        {
            "event_id": f"prime_thought:{a4}",
            "source_table": "grammar_acts",
            "source_ref": a4,
            "related_refs": [f"act:{a4}", "prime_thought:short16hex000001"],
        },
        # Non-grammar_acts source_table must be ignored
        {
            "event_id": "chat_turn:c-1",
            "source_table": "chat_history_log",
            "source_ref": "c-1",
            "related_refs": [f"act:{a1}"],
        },
    ]

    ref_map = build_ref_to_act_id_map(act_rows, tse_rows)
    assert ref_map["visual_run:unique-v1"] == a1
    assert ref_map["corr-unique-1"] == a1
    assert ref_map["correlation:corr-unique-1"] == a1
    assert ref_map["open-ev-1"] == a1
    assert ref_map["close-ev-1"] == a1
    assert ref_map[f"prime_thought:{a4}"] == a4
    assert ref_map["prime_thought:short16hex000001"] == a4
    # Ambiguous shared refs fail closed
    assert "juniper" not in ref_map
    assert "corr-shared" not in ref_map
    assert "correlation:corr-shared" not in ref_map

    use_rows = [
        # Resolved via object_ref -> temporal_self_event
        {
            "use_id": "u-obj",
            "citing_organ": "painting",
            "citing_ref": "visual_run:unique-v1",
            "event_id": "prime_thought:short16hex000001",
            "cited_at": ts,
        },
        # Explicit citing_act_id wins over non-act citing_ref
        {
            "use_id": "u-explicit",
            "citing_organ": "curiosity",
            "citing_ref": "curiosity_run:unmapped",
            "citing_act_id": a2,
            "event_id": f"intention_close:{a4}",
            "cited_at": ts,
        },
        # Pipe-marked code cite MUST remain excluded even if citing_act_id is set
        {
            "use_id": "u-pipe",
            "citing_organ": "prime",
            "citing_ref": "prime_thought:x|seed:s1",
            "citing_act_id": a2,
            "event_id": f"act:{a4}",
            "cited_at": ts,
        },
    ]
    links = derive_cites_links(use_rows, event_to_act_id=ref_map)
    assert [(l.from_act_id, l.to_act_id, l.evidence_ref) for l in links] == [
        (a1, a4, "experience_use:u-obj"),
        (a2, a4, "experience_use:u-explicit"),
    ]


def test_compute_blind_gate_drop_counts_splits_all_four_reasons_without_leaking_ids():
    vis_a = "act_000000000000000000000001"
    vis_b = "act_000000000000000000000002"
    hid_a = "act_deadbeef0000000000000001"
    hid_b = "act_deadbeef0000000000000002"
    miss = "act_ffffffffffffffffffffffff"

    grammar_acts = [
        {"act_id": vis_a, "object_ref": "prime_thought:1"},
        {"act_id": vis_b, "object_ref": "curiosity_focus:2"},
        {"act_id": hid_a, "object_ref": "curiosity_replica_plan:p1"},
        {"act_id": hid_b, "object_ref": "curiosity_replica_plan:p2"},
    ]
    links = [
        # Visible
        {"from_act_id": vis_a, "to_act_id": vis_b, "evidence_ref": "grammar_acts:ok"},
        # 1. from_hidden_in_grammar_acts
        {"from_act_id": hid_a, "to_act_id": vis_b, "evidence_ref": "grammar_acts:1"},
        # 2. to_hidden_in_grammar_acts
        {"from_act_id": vis_a, "to_act_id": hid_b, "evidence_ref": "grammar_acts:2"},
        # 3. evidence_ref_arm_word (arm= or holdback or control or treated)
        {"from_act_id": vis_a, "to_act_id": vis_b, "evidence_ref": "note:arm=control"},
        # 4. missing_endpoint_in_grammar_acts
        {"from_act_id": vis_a, "to_act_id": miss, "evidence_ref": "grammar_acts:4"},
    ]
    counts = compute_blind_gate_drop_counts(links, grammar_acts)
    assert counts.public_count == 5
    assert counts.view_visible_count == 1
    assert counts.total == 4
    assert counts.from_hidden_in_grammar_acts == 1
    assert counts.to_hidden_in_grammar_acts == 1
    assert counts.evidence_ref_arm_word == 1
    assert counts.missing_endpoint_in_grammar_acts == 1
    log_dict = counts.as_log_dict()
    assert set(log_dict) == {
        "total",
        "public_count",
        "view_visible_count",
        "from_hidden_in_grammar_acts",
        "to_hidden_in_grammar_acts",
        "evidence_ref_arm_word",
        "missing_endpoint_in_grammar_acts",
    }
    serialized = str(log_dict)
    for secret in (hid_a, hid_b, miss, "control", "curiosity_replica_plan"):
        assert secret not in serialized


def test_experience_cites_v1_and_record_use_support_optional_citing_act_id():
    from orion.schemas.temporal_self import ExperienceCitesV1
    from orion.temporal_self.now import record_use

    aid = "act_0123456789abcdef01234567"
    ts = datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)

    # Backward compatible when omitted
    plain = ExperienceCitesV1(shown_id="s1", citing_ref="curiosity_run:r1", cites=["reading_turn:e1"])
    assert plain.citing_act_id is None

    # Accepts bare act_<hex> or act:act_<hex>
    with_act = ExperienceCitesV1(
        shown_id="s1",
        citing_ref="curiosity_run:r1",
        citing_act_id=f"act:{aid}",
        cites=["reading_turn:e1"],
    )
    assert with_act.citing_act_id == aid

    res = record_use(
        shown_id="s1",
        reader_organ="curiosity",
        shown_event_ids=["reading_turn:e1"],
        cites=["reading_turn:e1"],
        citing_ref="curiosity_run:r1",
        citing_act_id=with_act.citing_act_id,
        cited_at=ts,
    )
    assert len(res.uses) == 1
    # The run's ref survives beside the act (#5591): the field goal verdict and the experience graph match on it.
    assert res.uses[0].citing_ref == "curiosity_run:r1"
    assert res.uses[0].citing_act_id == aid

    # Code-marked cites (|) preserve their mark even if citing_act_id is passed
    code_res = record_use(
        shown_id="s1",
        reader_organ="reverie",
        shown_event_ids=["reading_turn:e1"],
        cites=["reading_turn:e1"],
        citing_ref="reverie_question:q1|seed:s1",
        citing_act_id=aid,
        cited_at=ts,
    )
    assert code_res.uses[0].citing_ref == "reverie_question:q1|seed:s1"
    assert code_res.uses[0].citing_act_id is None

    # Rejects invalid citing_act_id
    with pytest.raises(ValidationError):
        ExperienceCitesV1(shown_id="s1", citing_ref="r1", citing_act_id="not_an_act", cites=[])


def test_a_citing_act_the_ledger_does_not_hold_writes_no_link():
    """An urgent curiosity run opens no act, but its caller still computes an id (#5591)."""
    citing, cited = "act_0123456789abcdef01234567", "act_89abcdef0123456789abcdef"
    row = {"use_id": "u1", "event_id": f"reading_turn:{cited}", "citing_organ": "curiosity",
           "citing_ref": "curiosity_run:r1", "citing_act_id": citing,
           "cited_at": datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)}
    assert derive_cites_links([row], known_act_ids={cited}) == []
    links = derive_cites_links([row], known_act_ids={cited, citing})
    assert [(l.from_act_id, l.to_act_id, l.kind) for l in links] == [(citing, cited, "cites")]


def test_blind_gate_drop_counts_differential_against_orion_scope_view_predicates():
    """Differential parity check between BLIND_GATE_DROP_COUNTS_SQL / compute_blind_gate_drop_counts
    and the exact WHERE predicates in orion_scope.act_links + orion_scope.grammar_acts."""
    import re
    from pathlib import Path
    from orion.grammar.act_links import BLIND_GATE_DROP_COUNTS_SQL

    repo_root = Path(__file__).resolve().parents[3]
    view_sql = (repo_root / "scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql").read_text()
    grammar_view_sql = (
        repo_root / "scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql"
    ).read_text()

    # Extract exact regex pattern from the live view SQL and verify BLIND_GATE_DROP_COUNTS_SQL mirrors it.
    m = re.search(r"!~\*\s*'([^']+)'", view_sql)
    assert m is not None
    pg_regex = m.group(1)
    assert pg_regex in BLIND_GATE_DROP_COUNTS_SQL
    assert "curiosity_replica_plan:" in grammar_view_sql
    assert "curiosity_replica_plan:" in BLIND_GATE_DROP_COUNTS_SQL

    # Translate Postgres \y / [[:space:]] to Python regex for direct differential evaluation
    py_view_re = re.compile(
        pg_regex.replace(r"\y", r"\b").replace("[[:space:]]", r"\s"),
        re.IGNORECASE,
    )

    vis1 = "act_aaaa00000000000000000001"
    vis2 = "act_aaaa00000000000000000002"
    hid1 = "act_bbbb00000000000000000001"
    hid2 = "act_bbbb00000000000000000002"
    miss = "act_cccc00000000000000000001"
    grammar_rows = [
        {"act_id": vis1, "object_ref": "prime_thought:1"},
        {"act_id": vis2, "object_ref": None},
        {"act_id": hid1, "object_ref": "curiosity_replica_plan:p1"},
        {"act_id": hid2, "object_ref": "curiosity_replica_plan:p2"},
    ]
    visible_grammar_ids = {
        r["act_id"] for r in grammar_rows if not str(r["object_ref"] or "").startswith("curiosity_replica_plan:")
    }
    scratch_links = [
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "experience_use:clean-1"},
        {"from_act_id": vis2, "to_act_id": vis1, "evidence_ref": "grammar_acts:clean-2"},
        {"from_act_id": hid1, "to_act_id": vis1, "evidence_ref": "grammar_acts:ok"},
        {"from_act_id": vis1, "to_act_id": hid2, "evidence_ref": "grammar_acts:ok"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "curiosity_replica_plan:ev"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "x treated y"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "x CONTROL y"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "holdback:1"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "replica_order:2"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "arm=a"},
        {"from_act_id": vis1, "to_act_id": vis2, "evidence_ref": "arm: b"},
        {"from_act_id": miss, "to_act_id": vis1, "evidence_ref": "experience_use:m1"},
        {"from_act_id": vis1, "to_act_id": miss, "evidence_ref": "experience_use:m2"},
        # Multi-reason overlap (from_hidden + to_hidden + evidence_ref_arm_word)
        {"from_act_id": hid1, "to_act_id": hid2, "evidence_ref": "arm=treated"},
    ]

    # Exact orion_scope.act_links visibility predicate
    view_visible = [
        row
        for row in scratch_links
        if not row["evidence_ref"].startswith("curiosity_replica_plan:")
        and not py_view_re.search(row["evidence_ref"])
        and row["from_act_id"] in visible_grammar_ids
        and row["to_act_id"] in visible_grammar_ids
    ]
    counts = compute_blind_gate_drop_counts(scratch_links, grammar_rows)
    assert counts.public_count == len(scratch_links)
    assert counts.view_visible_count == len(view_visible) == 2
    assert counts.total == len(scratch_links) - len(view_visible) == 12
    assert counts.from_hidden_in_grammar_acts == 2
    assert counts.to_hidden_in_grammar_acts == 2
    assert counts.evidence_ref_arm_word == 8
    assert counts.missing_endpoint_in_grammar_acts == 2
