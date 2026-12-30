"""The two "who spoke" migrations: which one the post-pull step may apply, and that they match the code."""

from pathlib import Path
from typing import get_args

import pytest

from orion import sql_migration_drift as drift
from orion.schemas.said import Door, SpeakerBasis

SQL_DB = Path(__file__).resolve().parents[1] / "services" / "orion-sql-db"
SPEAKER = (SQL_DB / "manual_migration_chat_history_speaker_v1.sql").read_text()
SAID_BY = (SQL_DB / "manual_migration_episode_memory_said_by_v1.sql").read_text()


def _columns(text):
    return {e.name for e in drift.parse_migration(text).effects if e.kind == "column"}


def test_the_speaker_columns_are_applied_by_the_pull():
    assert drift.auto_apply_refusals(SPEAKER, {"chat_history_log"}) == []
    assert _columns(SPEAKER) == {"chat_history_log.speaker", "chat_history_log.speaker_basis", "chat_history_log.door"}


def test_the_wider_voice_check_is_left_to_a_person_and_the_deploy_gate_still_sees_it():
    refusals = drift.auto_apply_refusals(SAID_BY, {"episode_memory"})
    assert len(refusals) == 1 and "DROP CONSTRAINT" in refusals[0].upper()
    assert "episode_memory.said_by" in _columns(SAID_BY)


def test_orions_read_login_may_see_the_new_columns():
    """check_orion_readonly_blind_live.py fails on a live column this list does not name."""
    lines = (SQL_DB.parents[1] / "config" / "orion_readonly_open_columns.txt").read_text().splitlines()
    listed = {f"{table}.{c}" for table, _, cols in (line.partition(":") for line in lines) for c in cols.split()}
    assert _columns(SPEAKER) | {"episode_memory.said_by"} <= listed


@pytest.mark.parametrize("value", [*get_args(SpeakerBasis), *get_args(Door)])
def test_the_checks_allow_every_value_the_code_can_write(value):
    assert f"'{value}'" in SPEAKER
