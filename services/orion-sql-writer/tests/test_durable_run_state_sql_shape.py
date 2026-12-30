"""Compile-time shape checks for the substrate_durable_run_state write path
(no Postgres required) -- durable cognition runs, 2026-09-06. Same four
guarantees as test_attention_schema_sql_shape.py: subscribed, routed,
every schema field lands on a column, bounded retention."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlalchemy import inspect

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from orion.schemas.durable_run import DURABLE_RUN_STATE_CHANNEL, DurableRunStateV1  # noqa: E402

from app.grammar_retention_loop import retention_days_for  # noqa: E402
from app.grammar_truth import GRAMMAR_RETENTION_TABLES  # noqa: E402
from app.models.durable_run_state import DurableRunStateSQL  # noqa: E402
from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.worker import MODEL_MAP  # noqa: E402


def test_the_channel_is_actually_subscribed() -> None:
    raw = next(
        line.split("=", 1)[1].strip()
        for line in (SERVICE_ROOT / ".env_example").read_text().splitlines()
        if line.startswith("SQL_WRITER_SUBSCRIBE_CHANNELS=")
    )
    assert DURABLE_RUN_STATE_CHANNEL in json.loads(raw)
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=["orion:biometrics:summary"])
    assert DURABLE_RUN_STATE_CHANNEL in stale.effective_subscribe_channels


def test_route_map_and_model_map_agree() -> None:
    assert DEFAULT_ROUTE_MAP["durable.run.state.v1"] == "DurableRunStateSQL"
    assert MODEL_MAP["DurableRunStateSQL"] == (DurableRunStateSQL, DurableRunStateV1)


def test_every_schema_field_lands_on_a_column() -> None:
    columns = {c.key for c in inspect(DurableRunStateSQL).columns}
    for name in DurableRunStateV1.model_fields:
        if name == "schema_version":
            continue
        assert name in columns, name
    assert DurableRunStateSQL.__tablename__ == "substrate_durable_run_state"


def test_the_table_has_bounded_retention_by_default() -> None:
    assert "substrate_durable_run_state" in dict(GRAMMAR_RETENTION_TABLES)
    assert retention_days_for(Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[]))["substrate_durable_run_state"] == 90


def test_curiosity_compaction_state_is_accepted_by_real_writer_route():
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "curiosity-compaction:weekly:2026-10-05:r0", "workflow": "curiosity.compaction",
        "thread_id": "curiosity-compaction:weekly:2026-10-05:r0", "node": "compact",
        "status": "running", "correlation_id": "trace-compaction",
        "detail": {"compaction_id": "curiosity-compaction:weekly:2026-10-05"},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "curiosity.compaction"


def test_harness_echo_smoke_state_is_accepted_by_real_writer_route():
    # Consumer side of the durable-run -> harness step seam (orion/schemas/harness_step_run.py):
    # sql-writer must accept the new workflow value before durable-runs runs a smoke.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "harness-echo-smoke-20261029T000000Z-abc123", "workflow": "harness.echo_smoke",
        "thread_id": "harness-echo-smoke-20261029T000000Z-abc123", "node": "finish",
        "status": "completed", "correlation_id": "trace-smoke",
        "detail": {"line": "harness_smoke", "turn_correlation_id": "c-1",
                   "steps": {"echo": {"text": "harness echo smoke ok", "turn_correlation_id": "c-1"}}},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "harness.echo_smoke"


def test_pr_field_note_state_is_accepted_by_real_writer_route():
    # Consumer side of PR field notes Patch 2 (orion/schemas/pr_field_note_run.py): sql-writer must accept
    # the new workflow value before orion-durable-runs submits the first pr.field_note run.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "pr-field-note-3105", "workflow": "pr.field_note",
        "thread_id": "pr-field-note-3105", "node": "finish",
        "status": "completed", "correlation_id": "trace-fn",
        "detail": {"line": "pr_field_note", "pr_number": 3105, "outcome": "noted",
                   "note_id": "fn:3105:0123456789", "turn_correlation_id": "c-1"},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "pr.field_note"


def test_reminiscence_state_is_accepted_by_real_writer_route():
    # Consumer side of daily reminiscence Patch 2 (orion/schemas/reminiscence_run.py): sql-writer must accept
    # the new workflow value before orion-durable-runs submits the first reminiscence.episode run.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "reminiscence-2026-11-08", "workflow": "reminiscence.episode",
        "thread_id": "reminiscence-2026-11-08", "node": "finish",
        "status": "completed", "correlation_id": "trace-rm",
        "detail": {"line": "reminiscence", "episode": "2026-11-08", "outcome": "complete",
                   "hop_ids": {"what_it_was": "rm:2026-11-08:what_it_was:0123456789"}, "turns": 6},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "reminiscence.episode"


def test_understanding_state_is_accepted_by_real_writer_route():
    # Consumer side of Understanding Step 1a: sql-writer must accept the new workflow value before orion-durable-runs
    # submits the first mind.understanding run.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "mind-understanding-0123456789abcdef0123", "workflow": "mind.understanding",
        "thread_id": "mind-understanding-0123456789abcdef0123", "node": "finish",
        "status": "completed", "correlation_id": "trace-un",
        "detail": {"line": "understanding", "trigger_kind": "chat_turn", "outcome": "version", "claims": 4},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "mind.understanding"


def test_commission_state_is_accepted_by_real_writer_route():
    # Consumer side of issue #5159, step 7b: sql-writer must accept the new workflow value before orion-durable-runs submits the first
    # exploration.commission run.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "exploration-commission-r1", "workflow": "exploration.commission", "thread_id": "exploration-commission-r1", "node": "finish",
        "status": "completed", "correlation_id": "trace-ec", "detail": {"ask": "investigate", "verdict": "not_connected", "opened": 3},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "exploration.commission"


def test_thread_night_state_is_accepted_by_real_writer_route():
    # Consumer side of the conversation threads' night: sql-writer must accept the new workflow value before orion-durable-runs starts one.
    model, schema = MODEL_MAP["DurableRunStateSQL"]
    event = schema.model_validate({
        "run_id": "thread-night-2026-12-28", "workflow": "memory.thread_night", "thread_id": "thread-night-2026-12-28", "node": "finish",
        "status": "completed", "correlation_id": "trace-tn", "detail": {"told": 2, "waiting": 0},
    })
    values = event.model_dump(exclude={"schema_version"})
    assert model(**values).workflow == "memory.thread_night"
