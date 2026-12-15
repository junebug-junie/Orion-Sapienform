from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import check_attention_loop_decay_liveness as liveness  # noqa: E402


SUPPLY = {"loops_ever": 453, "loops_traced_7d": 12, "new_loops_7d": 9, "newest_trace_age_hours": 0.1}
EMPTY = {"loops_ever": 0, "loops_traced_7d": 0, "new_loops_7d": 0, "newest_trace_age_hours": None}


class FakeConn:
    def __init__(self, *, trace_rows: list[dict], verdict_rows: list[dict]) -> None:
        self._trace_rows = trace_rows
        self._verdict_rows = verdict_rows
        self.closed = False

    async def fetch(self, sql: str, *args):
        if "attention_salience_trace" in sql:
            return self._trace_rows
        if "attention_loop_outcome" in sql:
            return self._verdict_rows
        raise AssertionError(f"unexpected query: {sql}")

    async def close(self) -> None:
        self.closed = True


def _rows(loop_id: str, times: list[datetime], *, theme_key: str | None = None) -> list[dict]:
    return [
        {"theme_key": theme_key or loop_id, "loop_id": loop_id, "salience": 0.3, "features": {}, "created_at": t}
        for t in times
    ]


@pytest.mark.asyncio
async def test_no_traces_no_backlog():
    conn = FakeConn(trace_rows=[], verdict_rows=[])
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert (backlog, overshoot, worst) == (0, 0.0, None)
    assert supply == EMPTY
    assert conn.closed


@pytest.mark.asyncio
async def test_loop_silent_under_floor_is_not_eligible():
    now = datetime.now(timezone.utc)
    conn = FakeConn(trace_rows=_rows("loop-a", [now - timedelta(hours=2)]), verdict_rows=[])
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert backlog == 0


@pytest.mark.asyncio
async def test_loop_silent_past_floor_reports_overshoot():
    now = datetime.now(timezone.utc)
    silent_since = now - timedelta(hours=30)  # 6h past the 24h floor
    conn = FakeConn(trace_rows=_rows("loop-a", [silent_since]), verdict_rows=[])
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert backlog == 1
    assert overshoot == pytest.approx(6.0, abs=0.1)
    assert worst == "loop-a"


@pytest.mark.asyncio
async def test_worst_theme_key_is_the_row_theme_key_not_the_loop_id():
    # Regression (code review, 2026-08-21): the first version of this gate built
    # LoopObservation(theme_key=loop_id) instead of reading the row's actual
    # theme_key column -- dormant only because every current producer happens to
    # set them equal. Now shares build_observations() with the digest, which
    # gets this right.
    now = datetime.now(timezone.utc)
    silent_since = now - timedelta(hours=30)
    conn = FakeConn(
        trace_rows=_rows("loop-a", [silent_since], theme_key="theme-different-from-loop-id"),
        verdict_rows=[],
    )
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert worst == "theme-different-from-loop-id"


@pytest.mark.asyncio
async def test_loop_with_terminal_verdict_is_excluded():
    now = datetime.now(timezone.utc)
    silent_since = now - timedelta(hours=48)
    conn = FakeConn(
        trace_rows=_rows("loop-a", [silent_since]),
        verdict_rows=[{"loop_id": "loop-a", "verdict": "resolved"}],
    )
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert backlog == 0


@pytest.mark.asyncio
async def test_loop_already_decayed_once_does_not_count_as_ongoing_backlog():
    # Regression: derive_implicit_verdicts() deliberately keeps decayed_unattended
    # OUT of TERMINAL_VERDICTS (a real design choice for the label stream) --
    # confirmed live 2026-08-21, this made the gate report STALE forever, even
    # immediately after a successful digest run, because a loop it had just
    # labelled never stopped being "eligible". For liveness, a loop that already
    # has ANY outcome (including its own prior decayed_unattended) is handled.
    now = datetime.now(timezone.utc)
    silent_since = now - timedelta(hours=48)
    conn = FakeConn(
        trace_rows=_rows("loop-a", [silent_since]),
        verdict_rows=[{"loop_id": "loop-a", "verdict": "decayed_unattended"}],
    )
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        backlog, overshoot, worst, supply = await liveness._query_overshoot(
            "postgresql://fake/db", min_silence=timedelta(hours=24)
        )
    assert backlog == 0


def test_main_exits_zero_when_no_backlog():
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(0, 0.0, None, SUPPLY))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db"]) == 0


def test_main_exits_one_when_overshoot_exceeds_threshold():
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(1, 10.0, "loop-a", SUPPLY))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db", "--max-overshoot-hours", "3"]) == 1


def test_main_exits_zero_when_overshoot_within_threshold():
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(1, 1.0, "loop-a", SUPPLY))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db", "--max-overshoot-hours", "3"]) == 0


def test_main_requires_postgres_uri():
    with patch.dict("os.environ", {}, clear=False):
        import os

        os.environ.pop("POSTGRES_URI", None)
        exit_code = liveness.main([])
    assert exit_code == 2


def test_main_exits_two_on_query_failure():
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(side_effect=RuntimeError("connection refused"))):
        exit_code = liveness.main(["--postgres-uri", "postgresql://fake/db"])
    assert exit_code == 2


def test_supply_counts_new_loops_not_rows():
    # One loop can write almost every trace (5,731 of 5,747 chat traces from 2026-12-01 to
    # 2026-12-15 20:34Z), so a row count would look healthy while almost no new loop arrived.
    now = datetime.now(timezone.utc)
    rows = _rows("old-and-busy", [now - timedelta(days=30)] + [now - timedelta(minutes=m) for m in range(50)])
    rows += _rows("new", [now - timedelta(days=2)])
    rows += _rows("old-and-quiet", [now - timedelta(days=40)])
    assert liveness.trace_supply(rows, now=now) == {
        "loops_ever": 3,
        "loops_traced_7d": 2,
        "new_loops_7d": 1,
        "newest_trace_age_hours": 0.0,
    }


def test_main_prints_supply_next_to_ok(capsys):
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(0, 0.0, None, SUPPLY))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db"]) == 0
    assert "last 7 days: 12 loop(s) traced, 9 of them new (453 ever)" in capsys.readouterr().out


def test_main_fails_when_nothing_was_scanned(capsys):
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(0, 0.0, None, EMPTY))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db"]) == 1
    captured = capsys.readouterr()
    assert "NO SUPPLY" in captured.err and "OK" not in captured.out


def test_main_fails_when_the_trace_writer_stopped(capsys):
    # Every loop is labelled and nothing new arrives: no backlog, but not healthy either.
    now = datetime.now(timezone.utc)
    conn = FakeConn(
        trace_rows=_rows("loop-a", [now - timedelta(days=60)]),
        verdict_rows=[{"loop_id": "loop-a", "verdict": "decayed_unattended"}],
    )
    with patch("asyncpg.connect", new=AsyncMock(return_value=conn)):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db"]) == 1
    captured = capsys.readouterr()
    assert "newest chat trace is 1440.0h old" in captured.err and "OK" not in captured.out


@pytest.mark.parametrize(("supply", "code"), [(EMPTY, 1), (SUPPLY, 0)])
def test_json_reports_no_supply(capsys, supply, code):
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(0, 0.0, None, supply))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db", "--json"]) == code
    payload = json.loads(capsys.readouterr().out)
    assert payload["no_supply"] is bool(code)
    assert payload["loops_traced_7d"] == supply["loops_traced_7d"]


@pytest.mark.parametrize(("new", "warns"), [(5, True), (6, False)])
def test_few_new_loops_warns_but_does_not_fail(capsys, new, warns):
    supply = {**SUPPLY, "new_loops_7d": new}
    with patch.object(liveness, "_query_overshoot", new=AsyncMock(return_value=(0, 0.0, None, supply))):
        assert liveness.main(["--postgres-uri", "postgresql://fake/db"]) == 0
    assert ("WARN: only" in capsys.readouterr().err) is warns
