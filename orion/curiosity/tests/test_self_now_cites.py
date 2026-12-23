"""Unit tests for structured cite verification in ``orion/curiosity/self_now_cites.py``."""
from __future__ import annotations

import asyncio

from orion.curiosity.self_now_cites import (
    CHAT_JUNIPER_CITE_SQL,
    CHAT_ORION_CITE_SQL,
    DAY_CORRECTION_GRANTED_SQL,
    EPISODE_MEMORY_CITE_SQL,
    EPISODE_MEMORY_EVENT_CITE_SQL,
    GRAMMAR_ACTS_CITE_SQL,
    ORION_DAY_CORRECTION_CITE_SQL,
    PERSON_FACT_CITE_SQL,
    PERSONALITY_CHOICE_CITE_SQL,
    SELF_CONCEPT_HISTORY_CITE_SQL,
    parse_cite,
    verify_self_now_cites,
)

UUID_A = "11111111-1111-1111-1111-111111111111"
UUID_B = "22222222-2222-2222-2222-222222222222"
UUID_C = "33333333-3333-3333-3333-333333333333"
UUID_D = "44444444-4444-4444-4444-444444444444"


def test_parse_cite_splits_on_first_colon_and_keeps_free_text_none() -> None:
    assert parse_cite("self_concept_history:lived:abc:1") == ("self_concept_history", "lived:abc:1")
    assert parse_cite("  grammar_acts:act-1  ") == ("grammar_acts", "act-1")
    assert parse_cite("README.md#Overview") is None
    assert parse_cite("unknown_kind:123") is None
    assert parse_cite("just a note without colon") is None


def test_all_nine_cite_kinds_and_independence_classification() -> None:
    async def fetch(sql: str, *args):
        if sql == EPISODE_MEMORY_CITE_SQL:
            if args[0] == UUID_A:
                return [{"voice": "juniper_said"}]
            if args[0] == UUID_B:
                return [{"voice": "orion_view"}]
            return []
        if sql == EPISODE_MEMORY_EVENT_CITE_SQL:
            if args[0] == UUID_C:
                return [{"actor": "juniper"}]
            return [{"actor": "orion"}]
        if sql == PERSON_FACT_CITE_SQL:
            return [{"ok": 1}] if args[0] == "pf-1" else []
        if sql == GRAMMAR_ACTS_CITE_SQL:
            return [{"ok": 1}] if args[0] == "act-1" else []
        if sql == CHAT_JUNIPER_CITE_SQL:
            return [{"ok": 1}] if args[0] == "chat-j" else []
        if sql == CHAT_ORION_CITE_SQL:
            return [{"ok": 1}] if args[0] == "chat-o" else []
        if sql == SELF_CONCEPT_HISTORY_CITE_SQL:
            if args[0] == "lived-ok":
                return [{"concept_id": "self:lived:lived.care"}]
            if args[0] == "def-bad":
                return [{"concept_id": "self:definition"}]
            return []
        if sql == PERSONALITY_CHOICE_CITE_SQL:
            return [{"ok": 1}] if args[0] == "ch-1" else []
        if sql == DAY_CORRECTION_GRANTED_SQL:
            return [{"readable": True}]
        if sql == ORION_DAY_CORRECTION_CITE_SQL:
            return [{"in_chat": True}] if args[0] == UUID_D else []
        raise AssertionError(f"unexpected sql: {sql}")

    evidence = [
        f"episode_memory:{UUID_A}",            # independent (juniper_said)
        f"episode_memory:{UUID_B}",            # own words (orion_view)
        f"episode_memory_event:{UUID_C}",      # independent (actor=juniper)
        "person_fact:pf-1",                    # independent
        "grammar_acts:act-1",                  # independent
        "chat_juniper:chat-j",                 # independent
        "chat_orion:chat-o",                   # own words
        "self_concept_history:lived-ok",       # own words (self:lived:*)
        "self_concept_history:def-bad",        # DROPPED (not self:lived:*)
        "personality_choice:ch-1",             # independent
        f"orion_day_correction:{UUID_D}",      # independent
        "A free-text observation I noticed.",  # preserved free text
    ]
    res = asyncio.run(verify_self_now_cites(evidence, fetch, retry_delay_sec=0.0))
    assert not res.check_failed
    assert res.has_independent_cite
    assert set(res.independent_cites) == {
        f"episode_memory:{UUID_A}",
        f"episode_memory_event:{UUID_C}",
        "person_fact:pf-1",
        "grammar_acts:act-1",
        "chat_juniper:chat-j",
        "personality_choice:ch-1",
        f"orion_day_correction:{UUID_D}",
    }
    assert f"episode_memory:{UUID_B}" in res.opened_cites
    assert f"episode_memory:{UUID_B}" not in res.independent_cites
    assert "chat_orion:chat-o" in res.opened_cites
    assert "self_concept_history:lived-ok" in res.opened_cites
    assert ("self_concept_history:def-bad", "non_lived_concept:self:definition") in res.dropped_cites
    assert "self_concept_history:def-bad" not in res.kept_evidence
    assert "A free-text observation I noticed." in res.kept_evidence


def test_own_words_only_is_not_independent() -> None:
    async def fetch(sql: str, *args):
        if sql == CHAT_ORION_CITE_SQL:
            return [{"ok": 1}]
        if sql == SELF_CONCEPT_HISTORY_CITE_SQL:
            return [{"concept_id": "self:lived:lived.voice"}]
        return []

    res = asyncio.run(
        verify_self_now_cites(
            ["chat_orion:c1", "self_concept_history:l1", "free text"],
            fetch,
            retry_delay_sec=0.0,
        )
    )
    assert not res.check_failed
    assert res.opened_cites == ("chat_orion:c1", "self_concept_history:l1")
    assert res.has_independent_cite is False
    assert "free text" in res.kept_evidence


def test_malformed_uuid_is_dropped_without_hitting_postgres() -> None:
    called = []

    async def fetch(sql: str, *args):
        called.append((sql, args))
        return []

    res = asyncio.run(
        verify_self_now_cites(
            ["episode_memory:not-a-uuid", "episode_memory_event:bad", "orion_day_correction:nope"],
            fetch,
            retry_delay_sec=0.0,
        )
    )
    assert called == []
    assert not res.check_failed
    assert len(res.dropped_cites) == 3
    assert all(reason == "invalid_uuid" for _, reason in res.dropped_cites)


def test_a_correction_orion_recorded_alone_opens_but_cannot_carry_a_move() -> None:
    async def fetch(sql: str, *args):
        if sql == DAY_CORRECTION_GRANTED_SQL:
            return [{"readable": True}]
        return [{"in_chat": False}] if sql == ORION_DAY_CORRECTION_CITE_SQL else []

    res = asyncio.run(verify_self_now_cites([f"orion_day_correction:{UUID_A}"], fetch, retry_delay_sec=0.0))
    assert res.opened_cites == (f"orion_day_correction:{UUID_A}",)
    assert res.independent_cites == () and not res.has_independent_cite


def test_ungranted_orion_day_correction_requires_shown_id() -> None:
    async def fetch(sql: str, *args):
        if sql == DAY_CORRECTION_GRANTED_SQL:
            return [{"readable": False}]
        if sql == ORION_DAY_CORRECTION_CITE_SQL:
            return [{"in_chat": True}]
        return []

    res = asyncio.run(
        verify_self_now_cites(
            [f"orion_day_correction:{UUID_A}", f"orion_day_correction:{UUID_B}"],
            fetch,
            shown_day_correction_ids=(UUID_A,),
            retry_delay_sec=0.0,
        )
    )
    assert res.independent_cites == (f"orion_day_correction:{UUID_A}",)
    assert (f"orion_day_correction:{UUID_B}", "not_shown_in_sitting") in res.dropped_cites

    # Uppercase / hyphen-less UUID normalization matches shown_day_correction_ids.
    res_norm = asyncio.run(
        verify_self_now_cites(
            [f"orion_day_correction:{UUID_A.upper()}"],
            fetch,
            shown_day_correction_ids=(UUID_A.replace("-", ""),),
            retry_delay_sec=0.0,
        )
    )
    assert res_norm.independent_cites == (f"orion_day_correction:{UUID_A.upper()}",)


def test_day_correction_granted_sql_uses_case_not_and() -> None:
    assert "CASE WHEN to_regclass('orion_scope.orion_day_correction') IS NOT NULL" in DAY_CORRECTION_GRANTED_SQL
    assert " AND has_table_privilege" not in DAY_CORRECTION_GRANTED_SQL


def test_transient_db_error_retries_and_persistent_error_sets_check_failed() -> None:
    attempts = {"act-ok": 0, "act-fail": 0}

    async def fetch(sql: str, *args):
        key = args[0]
        attempts[key] += 1
        if key == "act-ok" and attempts[key] == 1:
            raise ConnectionError("transient blip")
        if key == "act-fail":
            raise ConnectionError("db down")
        return [{"ok": 1}]

    res_retry = asyncio.run(
        verify_self_now_cites(["grammar_acts:act-ok"], fetch, max_attempts=2, retry_delay_sec=0.0)
    )
    assert not res_retry.check_failed
    assert res_retry.has_independent_cite
    assert attempts["act-ok"] == 2

    res_fail = asyncio.run(
        verify_self_now_cites(["grammar_acts:act-fail"], fetch, max_attempts=2, retry_delay_sec=0.0)
    )
    assert res_fail.check_failed is True
    assert res_fail.dropped_cites == ()
    assert len(res_fail.failed_lookups) == 1
    assert attempts["act-fail"] == 2
