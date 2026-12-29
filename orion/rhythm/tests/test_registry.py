"""Loader tests for the Layer A1 clock registry."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from orion.rhythm.registry import load_clock_registry

# Census loops the design names, one clock id each. Band is the registry value (R23).
CENSUS_IDS = {
    0: {
        "orion-heartbeat.organ_emission",
        "orion-field-digester.receipt_poll",
        "orion-attention-runtime.attention_frames",
        "orion-vision-window.scene_inventory",
        "orion-heartbeat.tick",
        "orion-equilibrium-service.metacog_tick",
        "orion-hub.outreach_decision",
        "orion-mind.prime_tick",
        "orion-mind.curiosity_replica_tick",
        "orion-substrate-runtime.substrate_dynamics",
    },
    1: {
        "orion-sql-writer.action_outcome",
        "orion-substrate-runtime.attention_self_model",
        "orion-substrate-runtime.attention_broadcast",
        "orion-equilibrium-service.metacog_observation",
        "orion-prediction.prediction_tick",
        "orion-durable-runs.physiology",
        "orion-vision-window.vision_percept",
        "orion-thought.reverie",
        "orion-substrate-runtime.endogenous_curiosity",
    },
    2: {
        "orion-hub.chat_turn",
        "orion-hub.world_pulse_read",
        "orion-mind.prime_thought",
        "orion-durable-runs.arousal",
        "orion-hub.curiosity_investigation",
    },
    3: {
        "orion-thought.reverie_question",
        "orion-thought.visual_chain",
        "orion-memory-consolidation.window_close",
        "orion-memory-crystallizer.crystallize",
        "orion-dream.cycle",
    },
    4: {
        "orion-actions.daily_pulse",
        "orion-durable-runs.day_close",
        "orion-durable-runs.day_letter",
        "orion-durable-runs.dream_day",
        "orion-durable-runs.core_page_fold",
        "orion-durable-runs.reminiscence",
    },
    5: {
        "orion-field-digester.plasticity_half_life",
        "orion-durable-runs.personality_half_life",
        "orion-thought.thread_lapse",
        "orion-substrate-runtime.concept_activation_half_life",
        "orion-mind.appetite_window",
    },
}

# The six loops the design says run slower than configured.
SLOW_NOTES = {
    "orion-substrate-runtime.attention_broadcast": ("30", "199"),
    "orion-substrate-runtime.endogenous_curiosity": ("60", "206"),
    "orion-thought.reverie": ("60", "256"),
    "orion-prediction.prediction_tick": ("30", "255"),
    "orion-substrate-runtime.substrate_dynamics": ("30", "11"),
    "orion-field-digester.receipt_poll": ("2", "biometrics"),
}


def test_load_ships_prime_and_six_bands(repo_root: Path):
    reg = load_clock_registry(repo_root)
    assert "orion-mind.prime_tick" in reg.clocks
    bands = {c.band for c in reg.clocks.values()}
    assert bands == {0, 1, 2, 3, 4, 5}
    prime = reg.clocks["orion-mind.prime_tick"]
    assert prime.organ == "prime"
    assert prime.configured_from


def test_census_clocks_cover_every_band(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for band, ids in CENSUS_IDS.items():
        missing = ids - set(reg.clocks)
        assert not missing, f"band {band} missing {sorted(missing)}"
        for clock_id in ids:
            assert reg.clocks[clock_id].band == band
            assert reg.clocks[clock_id].id == clock_id


def test_clock_ids_are_service_dot_loop(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for clock_id, clock in reg.clocks.items():
        service, loop = clock_id.split(".")
        assert service and loop
        assert "." not in loop
        assert clock.configured_from
        assert clock.source.table
        assert clock.source.time_column


def test_organs_exist_in_organs_yaml(repo_root: Path):
    reg = load_clock_registry(repo_root)
    organs = yaml.safe_load((repo_root / "config/integration/organs.yaml").read_text())
    known = set(organs["organs"])
    for clock in reg.clocks.values():
        assert clock.organ in known


def test_temporal_kind_used_when_named(repo_root: Path):
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    known = set(get_args(TemporalSourceKind))
    reg = load_clock_registry(repo_root)
    for clock in reg.clocks.values():
        kind = clock.source.temporal_source_kind
        if kind is None:
            continue
        assert kind in known
        assert clock.source.table == "temporal_self_event"
        assert clock.source.time_column == "occurred_at"


def test_six_slow_loops_name_configured_and_live(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for clock_id, needles in SLOW_NOTES.items():
        notes = reg.clocks[clock_id].notes.lower()
        for needle in needles:
            assert needle in notes, f"{clock_id} notes missing {needle!r}"
        assert "configured" in notes
        assert "live" in notes


def test_duration_clocks_keep_bands_and_skip_false_measures(repo_root: Path):
    reg = load_clock_registry(repo_root)
    expected = {
        "orion-durable-runs.personality_half_life": 1209600.0,
        "orion-thought.thread_lapse": 1209600.0,
        "orion-mind.appetite_window": 2592000.0,
    }
    for clock_id, configured in expected.items():
        clock = reg.clocks[clock_id]
        assert clock.band == 5
        assert clock.configured_sec == configured
        assert clock.source.table == "UNVERIFIED"
        assert clock.source.time_column == "UNVERIFIED"
        assert "UNVERIFIED" in clock.notes


# Census medians sit in the percept band. The 30 s figure is the scheduler target.
CENSUS_BAND_CLOCKS = {
    "orion-substrate-runtime.attention_self_model",
    "orion-substrate-runtime.attention_broadcast",
    "orion-equilibrium-service.metacog_observation",
    "orion-prediction.prediction_tick",
}


def test_thirty_second_clocks_are_band_zero_unless_the_census_band(repo_root: Path):
    reg = load_clock_registry(repo_root)
    hole = 0
    census = 0
    for clock in reg.clocks.values():
        if clock.configured_sec is None or not (15 < clock.configured_sec <= 30):
            continue
        notes = clock.notes.lower()
        if clock.id in CENSUS_BAND_CLOCKS:
            assert clock.band == 1, clock.id
            assert clock.configured_sec == 30
            assert "census band" in notes
            assert "scheduler" in notes
            assert "configured" in notes
            assert "live" in notes
            census += 1
            continue
        assert clock.band == 0, clock.id
        assert "hole" in notes
        hole += 1
    assert census == 4
    assert hole >= 3


def test_goal_verdict_stays_band_one_and_names_the_hole(repo_root: Path):
    clock = load_clock_registry(repo_root).clocks["orion-sql-writer.field_goal_verdict"]
    assert clock.band == 1
    assert clock.configured_sec == 60
    assert "hole" in clock.notes.lower()


def test_core_page_fold_times_on_computed_at(repo_root: Path):
    clock = load_clock_registry(repo_root).clocks["orion-durable-runs.core_page_fold"]
    assert clock.source.table == "memory_page_fold_guard"
    assert clock.source.time_column == "computed_at"
    assert "UNVERIFIED" not in clock.notes


def test_metacog_tick_text_column_is_not_a_measure_source(repo_root: Path):
    clock = load_clock_registry(repo_root).clocks["orion-equilibrium-service.metacog_tick"]
    assert clock.band == 0
    assert clock.configured_sec == 30
    assert clock.source.table == "UNVERIFIED"
    assert clock.source.time_column == "UNVERIFIED"
    assert "text" in clock.notes
    assert "UNVERIFIED" in clock.notes


def test_unverified_sources_say_so(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for clock in reg.clocks.values():
        if clock.source.table == "UNVERIFIED" or clock.source.time_column == "UNVERIFIED":
            assert "UNVERIFIED" in clock.notes


# The 18 clocks issue #4874 found with a vague UNVERIFIED source.
# Six now name a table the loop writes. Twelve stay unmeasured, and the
# note says what was checked.
_WIRED_AFTER_4874 = {
    "orion-field-digester.receipt_poll": ("substrate_field_state", "generated_at"),
    "orion-office-env.publish": ("office_env_sample", "ts"),
    "orion-durable-runs.situation": ("substrate_durable_run_state", "generated_at"),
    "orion-actions.daily_pulse": ("world_pulse_run", "created_at"),
    "orion-durable-runs.day_close": ("temporal_self_day", "closed_at"),
    "orion-durable-runs.reminiscence": ("durable_admission_runs", "created_at"),
}
_STILL_UNMEASURED_AFTER_4874 = {
    "orion-heartbeat.organ_emission",
    "orion-equilibrium-service.publish",
    "orion-heartbeat.tick",
    "orion-equilibrium-service.metacog_tick",
    "orion-mind.prime_tick",
    "orion-thought.reverie",
    "orion-substrate-runtime.substrate_dynamics",
    "orion-field-digester.plasticity_half_life",
    "orion-durable-runs.personality_half_life",
    "orion-thought.thread_lapse",
    "orion-substrate-runtime.concept_activation_half_life",
    "orion-mind.appetite_window",
}


def test_previously_unverified_clocks_name_a_real_source_or_a_checked_skip(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for clock_id, (table, column) in _WIRED_AFTER_4874.items():
        clock = reg.clocks[clock_id]
        assert clock.source.table == table
        assert clock.source.time_column == column
        assert "UNVERIFIED" not in clock.notes
    situation = reg.clocks["orion-durable-runs.situation"]
    assert situation.source.filter_sql == "workflow = 'situation.update'"
    reminiscence = reg.clocks["orion-durable-runs.reminiscence"]
    assert reminiscence.source.filter_sql == "run_id LIKE 'reminiscence-%'"
    daily = reg.clocks["orion-actions.daily_pulse"]
    assert daily.configured_from == "const:ACTIONS_WORLD_PULSE_HOUR_LOCAL"
    assert daily.configured_sec == 86400
    for clock_id in _STILL_UNMEASURED_AFTER_4874:
        clock = reg.clocks[clock_id]
        assert clock.source.table == "UNVERIFIED"
        assert clock.source.time_column == "UNVERIFIED"
        assert "UNVERIFIED" in clock.notes


def test_exemptions_are_reasons_and_not_also_clocks(repo_root: Path):
    reg = load_clock_registry(repo_root)
    assert "ILO_POLL_INTERVAL_SEC" in reg.exemptions
    assert "PDU_POLL_INTERVAL_SEC" in reg.exemptions
    assert "RPC_HEALTH_PUBLISH_INTERVAL_SEC" in reg.exemptions
    configured = {c.configured_from for c in reg.clocks.values()}
    for key, reason in reg.exemptions.items():
        assert key and reason.strip()
        assert key not in configured


def test_unknown_organ_rejected(tmp_path: Path):
    organs = tmp_path / "config" / "integration"
    organs.mkdir(parents=True)
    (organs / "organs.yaml").write_text("organs:\n  prime: {}\n")
    rhythm = tmp_path / "config" / "rhythm"
    rhythm.mkdir(parents=True)
    (rhythm / "clocks.yaml").write_text(
        """
clocks:
  orion-mind.prime_tick:
    organ: not_an_organ
    band: 0
    configured_sec: 15
    configured_from: PRIME_TICK_SEC
    source:
      table: UNVERIFIED
      time_column: UNVERIFIED
    notes: UNVERIFIED
exemptions: {}
"""
    )
    with pytest.raises(ValueError, match="not_an_organ"):
        load_clock_registry(tmp_path)


def test_temporal_self_event_filters_never_read_arm(repo_root: Path):
    """orion_scope is the audit path. The pass still measures public as postgres."""
    reg = load_clock_registry(repo_root)
    tse = [clock for clock in reg.clocks.values() if clock.source.table == "temporal_self_event"]
    assert len(tse) == 20
    for clock in tse:
        sql = clock.source.filter_sql or ""
        assert "arm" not in sql.lower()
        assert "payload_json" not in sql
        assert clock.source.filter_sql
    header = (repo_root / "config/rhythm/clocks.yaml").read_text().split("clocks:", 1)[0]
    assert "orion_scope.temporal_self_event" in header
    assert "public.temporal_self_event" in header
    loop = (
        repo_root / "services/orion-durable-runs/app/rhythm_measure_loop.py"
    ).read_text()
    assert "orion_scope.temporal_self_event" in loop
    assert "public.temporal_self_event" in loop
    imports = [
        line for line in loop.splitlines()
        if line.startswith("import ") or line.startswith("from ")
    ]
    assert all("union_find" not in line for line in imports)


def test_temporal_self_event_clocks_name_a_tick_key(repo_root: Path):
    reg = load_clock_registry(repo_root)
    seen = 0
    for clock in reg.clocks.values():
        if clock.source.table != "temporal_self_event":
            continue
        seen += 1
        assert clock.source.tick_key in {"correlation_id", "source_ref"}
    assert seen > 0
    assert reg.exemptions["temporal_kind:rhythm_measure"]


# Live correlation_id is null on these kinds (Orion r2, 18 of 19). prime_thought
# is the one that collapses. The key stays on the clock. Producers still have
# to stamp it.
_PENDING_TICK_KEY_KINDS = frozenset({
    "attention_row",
    "action_outcome",
    "goal_episode",
    "body_binding",
    "vision_percept",
    "metacog_observation",
    "prediction_surprise",
    "chat_turn",
    "reading_turn",
    "arousal_transition",
    "curiosity_run",
    "personality_choice",
    "reverie_question",
    "visual_run",
    "consolidation_window_close",
    "dream_cycle",
    "day_letter",
    "dream_day",
})


def test_tick_key_is_pending_until_producers_stamp_correlation_id(repo_root: Path):
    reg = load_clock_registry(repo_root)
    pending: set[str] = set()
    stamped: set[str] = set()
    for clock in reg.clocks.values():
        if clock.source.table != "temporal_self_event":
            continue
        kind = clock.source.temporal_source_kind
        assert kind
        if "tick_key_status: pending_producer" in clock.notes:
            pending.add(kind)
        elif "tick_key_status: stamped" in clock.notes:
            stamped.add(kind)
        else:
            raise AssertionError(f"{clock.id} has no tick_key_status note")
    assert pending == _PENDING_TICK_KEY_KINDS
    assert stamped == {"prime_thought", "integration_measure"}


def test_the_weekly_measure_is_quiet_until_two_rows_exist(repo_root: Path):
    """Orion, review 3 of PR #5852: no row is skipped, one row has no gap to judge, two rows a week apart are in the band."""
    from orion.rhythm.bands import band_verdict

    clock = load_clock_registry(repo_root).clocks["orion-durable-runs.integration_measure"]
    assert clock.configured_from == "const:last_window_end" and clock.configured_sec == 7 * 86400
    assert band_verdict(clock.band, clock.configured_sec, None, False) is None
    assert band_verdict(clock.band, clock.configured_sec, 7 * 86400.0, False) is None


def test_readonly_grant_covers_measurable_sources(repo_root: Path):
    reg = load_clock_registry(repo_root)
    grant = (
        repo_root / "scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql"
    ).read_text()
    tables = {c.source.table for c in reg.clocks.values() if c.source.table != "UNVERIFIED"}
    tables.add("gpu_pool_events")
    # public.temporal_self_event stays revoked. Orion audits the arm-free view.
    # grammar_acts is the other shape: this file still has the public GRANT, because
    # re-running it must stay visible, and a later file revokes it
    # (scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql).
    # This test checks the grant text, not the live privilege after that later file.
    tables.discard("temporal_self_event")
    # request holds whole prompts. The column grant is the 2026-12-09 file (issue #4914).
    tables.discard("durable_admission_runs")
    # Column by column, and only after the threads migration, in its own file (conversation threads).
    threads = (repo_root / "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql").read_text()
    assert "ON public.chat_thread_night TO orion_readonly;" in threads
    tables.discard("chat_thread_night")
    for table in sorted(tables):
        assert f"GRANT SELECT ON public.{table} TO orion_readonly;" in grant
    assert "GRANT SELECT ON public.durable_admission_runs TO orion_readonly;" not in grant
    admission = (
        repo_root / "scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql"
    ).read_text()
    assert (
        "GRANT SELECT (run_id, created_at, control, terminal, updated_at) "
        "ON public.durable_admission_runs TO orion_readonly;"
    ) in admission
    assert "GRANT SELECT ON public.temporal_self_event" not in grant
    assert "orion_scope.temporal_self_event" in grant
    migration = (
        repo_root / "services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql"
    ).read_text()
    assert "RHYTHM_MEASURE_RETENTION_DAYS" in migration
    assert "2026-12-06_grant_orion_readonly_rhythm_sources.sql" in migration
