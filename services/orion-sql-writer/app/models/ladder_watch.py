"""Postgres copy of each substrate ladder watch run.

The watch (``scripts/check_substrate_ladder_liveness.py --record``, host cron) publishes one
``LadderWatchRunV1`` per run on ``orion:record:ladder_watch_run``. This writer appends it to
``orion_ladder_watch_run`` (insert-only: a redelivered run is a duplicate key and is skipped).
Table: services/orion-sql-db/manual_migration_orion_ladder_watch_run_v1.sql, then the _v2 file beside it.
"""
from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, Integer, String, Text, text
from sqlalchemy.dialects.postgresql import ARRAY

from app.db import Base

_LISTS = ("red_checks", "problems", "waiting", "first_seen", "owing", "could_not_check")


def _list_column():
    return Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))


class LadderWatchRunSQL(Base):
    __tablename__ = "orion_ladder_watch_run"

    run_id = Column(String, primary_key=True)
    run_seq = Column(Integer, nullable=True)
    run_counter = Column(Text, nullable=True)
    checked_at = Column(DateTime(timezone=True), nullable=False)
    watch_result = Column(String, nullable=False)
    # NULL only on rows stored before the column was written. The writer always sends a list.
    red_checks = Column(ARRAY(Text), nullable=True)
    red_checks_total = Column(Integer, nullable=True)
    organ_acts_verdict = Column(String, nullable=False)
    organ_acts_line = Column(Text, nullable=False)
    live_actors = Column(Integer, nullable=True)
    problems = _list_column()
    waiting = _list_column()
    first_seen = _list_column()
    owing = _list_column()
    could_not_check = _list_column()
    # Set by Postgres at insert, never by the writer.
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))

    __table_args__ = (Index("idx_orion_ladder_watch_run_checked_at", "checked_at"),)


def ladder_watch_run_row(run) -> dict:
    """Column dict for one run, exactly as published."""
    as_json = run.model_dump(mode="json")
    row = dict(
        run_id=run.run_id,
        run_seq=run.run_seq,
        run_counter=run.run_counter,
        red_checks_total=run.red_checks_total,
        checked_at=run.checked_at,
        watch_result=run.watch_result,
        organ_acts_verdict=run.organ_acts_verdict,
        organ_acts_line=run.organ_acts_line,
        live_actors=run.live_actors,
    )
    for name in _LISTS:
        row[name] = list(as_json.get(name) or [])
    return row
