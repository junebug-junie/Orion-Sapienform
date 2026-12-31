"""scripts/retention_report.py: the pass or reopen check for the retention delete."""

from __future__ import annotations

import importlib.util
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "retention_report.py"
_spec = importlib.util.spec_from_file_location("retention_report", _PATH)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

START = datetime(2026, 12, 31, tzinfo=timezone.utc)


def _day(*, failed_every: int = 0, batch_sec: float = 0.4, behind: range = range(0), skip_hour: int | None = None) -> list[str]:
    lines = []
    for n in range(1200):  # one cycle every 72 s: a day
        when = START + timedelta(seconds=72 * n)
        if when.hour == skip_hour:
            continue
        at = when.isoformat()
        for table in report.MAX_FAILED:
            head = f"{at} athena orion-athena-sql-writer[1]: [SQL_WRITER] INFO - sql-writer.grammar_truth - {table}"
            if table == "grammar_events" and failed_every and n % failed_every == 0:
                lines.append(f"{head}_retention_failed cutoff=x rows_pruned=0 batches=0")
                continue
            lines.append(f"{head}_retention_batch batch=1 deleted=9 cutoff=x batch_sec={batch_sec:.2f}")
            lines.append(f"{head}_retention_complete cutoff=x rows_pruned=9 batches=1 elapsed_sec=0.50 remaining_debt={300 if n in behind else 0}")
    return lines


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (_day(), "PASS"),
        (_day(failed_every=6), "REOPEN"),  # 17%, what the old delete did
        (_day(batch_sec=6.0), "REOPEN"),
        (_day(behind=range(100, 107)), "PASS"),  # 7 runs left old rows: 576 s between clear runs
        (_day(behind=range(100, 108)), "REOPEN"),  # 8 runs: 648 s
        (_day(skip_hour=12), "TOO_SHORT"),  # the hour the nightly backup starts
        (_day()[:2000], "TOO_SHORT"),
        ([], "TOO_SHORT"),
    ],
)
def test_verdict(lines, expected) -> None:
    assert report.verdict(report.summarize(lines))[0] == expected


def test_a_line_in_two_files_counts_once() -> None:
    day = _day()
    assert report.summarize(day + day) == report.summarize(day)


def test_it_reads_the_batch_line_the_service_really_writes(caplog) -> None:
    """The report parses log text, so a reworded log line has to fail here."""
    from unittest.mock import MagicMock

    from app import grammar_truth

    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    conn.execute.return_value.rowcount = 7
    reader = engine.connect.return_value.__enter__.return_value
    reader.execute.return_value.scalar_one.return_value = 0
    with caplog.at_level(logging.INFO, logger="sql-writer.grammar_truth"):
        grammar_truth._apply_bounded_table_retention(
            engine=engine, table="grammar_edges", id_column="edge_id", retention_days=3,
            batch_size=1000, max_batches=1, max_elapsed_sec=20,
        )
    lines = [f"2026-12-31T00:00:00+00:00 [SQL_WRITER] {r.levelname} - {r.name} - {r.getMessage()}" for r in caplog.records]
    runs = report.summarize(lines)["runs"]["grammar_edges"]
    assert (runs["failed"], runs["complete"], len(runs["batch_sec"])) == (0, 1, 1)
