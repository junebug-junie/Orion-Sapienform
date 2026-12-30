"""autopilot_turn on real Postgres: the real migration, the real query, the real store
(docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md, part 7).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_name_moments_postgres import DSN, REPO_ROOT, in_world  # noqa: E402

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
DDL = (REPO_ROOT / "services/orion-sql-db/manual_migration_chat_autopilot_line_v1.sql").read_text()
T0 = datetime(2027, 2, 20, 18, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)
SECRET = "I will water the plants"


async def _line(w, n, message, *, kind="ack", line=SECRET, why=None, end=None, at=T0, settled=None):
    await w.conn.execute(
        "INSERT INTO chat_autopilot_line (line_id, message_id, session_id, kind, line, miss_reason, said_at, turn_end, ended_at, settled)"
        " VALUES (%s, %s, 's1', %s, %s, %s, %s, %s, %s, %s)",
        (f"l{n}", message, kind, line, why, at, end, at + 5 * MIN if end else None, settled))


async def _rows(w):
    return await (await w.conn.execute(
        "SELECT event_id, label, occurred_at, correlation_id, subject_ref, payload_json AS p, row_to_json(e)::text AS whole"
        " FROM temporal_self_event e WHERE source_kind = 'autopilot_turn' ORDER BY event_id")).fetchall()


def test_a_dead_turn_with_lines_is_on_the_timeline_without_a_word_of_them():
    async def scenario(w):
        await w.conn.execute(DDL, prepare=False)
        await _line(w, 1, "dead", end="stopped")
        await _line(w, 2, "dead", kind="mutter", end="stopped")
        await _line(w, 3, "dead", kind="mutter", end="stopped", at=T0 + MIN)
        await _line(w, 4, "left", end="answered", settled="open")
        await _line(w, 5, "missed", line=None, why="too_slow", end="answered")
        await _line(w, 6, "runs")
        await _line(w, 7, "half", end="stopped")
        await _line(w, 8, "half", kind="mutter")  # one line is not closed yet, so the count is not final
        await w.run(T0 + 60 * MIN)
        dead, left = await _rows(w)
        assert dead["event_id"] == "autopilot_turn:dead" and dead["correlation_id"] == "dead" and dead["subject_ref"] is None
        assert dead["label"] == "on autopilot beside a chat turn: a quick ack and 2 mutters, and Juniper stopped the turn before a reply"
        assert dead["p"]["turn_end"] == "stopped" and (dead["p"]["acks"], dead["p"]["mutters"]) == (1, 2)
        assert dead["occurred_at"] == T0 + 6 * MIN
        assert left["label"].endswith("and the turn answered and left something of the quick ack unsettled")
        assert SECRET not in dead["whole"] + left["whole"]

    in_world(scenario, beliefs=False, turns=False, who=False)


def test_an_end_that_is_corrected_rewrites_the_event_and_never_back():
    async def scenario(w):
        await w.conn.execute(DDL, prepare=False)
        await _line(w, 1, "m1", end="failed")
        await w.run(T0 + 60 * MIN)
        await w.conn.execute("UPDATE chat_autopilot_line SET turn_end = 'answered', settled = 'reply', ended_at = %s", (T0 + 70 * MIN,))
        await w.run(T0 + 120 * MIN)
        (row,) = await _rows(w)
        assert row["p"]["turn_end"] == "answered" and "the turn answered" in row["label"] and len(row["p"]["supersedes"]) == 1

    in_world(scenario, beliefs=False, turns=False, who=False)


def test_without_the_table_the_rest_of_the_window_is_read():
    async def scenario(w):
        await w.run(T0 + 20 * MIN)
        assert await _rows(w) == []

    in_world(scenario, beliefs=False, turns=False, who=False)
