"""Who uses whose work (epic #5159) on real Postgres: WHO_USES_SQL through the report's own read (read_live).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). The test makes its own schema.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "services/orion-durable-runs/evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
KINDS = {"read": "reading_turn", "run": "curiosity_run", "dream": "dream_cycle", "seen": "vision_percept",
         "came": "presence_transition", "wait": "gpu_wait", "thought": "prime_thought"}


def _report_module():
    spec = importlib.util.spec_from_file_location("report_integration_coverage",
                                                  REPO_ROOT / "scripts/report_integration_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed(conn) -> None:
    for eid, kind in KINDS.items():
        conn.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref) "
                     "VALUES (%s, '2026-11-20', %s, %s, 't', %s)", (eid, T0, kind, eid))
    shown = [
        # (read, reader, run ref, items, minutes after T0)
        ("s1", "prime", "prime_thought:1", ["read", "seen", "dream", "wait"], 1),
        ("s2", "prime_catchup", "prime_thought:2", ["read", "came"], 2),   # "read" offered to Prime a second time
        ("s3", "prime", "thought_decision:c1", ["read", "seen"], 3),       # a stance decision's store, not an offer
        ("s4", "curiosity", None, ["read", "thought", "seen"], 4),         # "read" is inquiry's own work
        ("s5", "play", "p1", ["seen"], 5),                                 # play is in no part
        ("s6", "prime", "prime_thought:3", ["seen"], 60),                  # at the window's end: outside it
        ("s7", "painting", "v1", ["seen"], 6),
    ]
    for sid, reader, ref, ids, minute in shown:
        conn.execute("INSERT INTO experience_shown (shown_id, reader_organ, reader_run_ref, event_ids, since, shown_at, "
                     "advances_cursor) VALUES (%s, %s, %s, %s, %s, %s, false)",
                     (sid, reader, ref, ids, T0, T0 + timedelta(minutes=minute)))
    uses = [("s1", "read", "prime", "prime_thought:1"),
            ("s1", "seen", "prime", "prime_thought:1|arc:a1"),         # code wrote it from an arc
            ("s3", "read", "prime", "thought_decision:c1|arc:a1"),
            ("s4", "thought", "curiosity", "run:1"),
            ("s7", "seen", "painting", "reverie:1|seed:x")]            # code wrote it from a seed
    for n, (sid, eid, organ, ref) in enumerate(uses):
        conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at) "
                     "VALUES (%s, %s, %s, %s, %s, %s)", (f"u{n}", eid, organ, ref, sid, T0 + timedelta(minutes=10)))


def test_offers_and_named_uses_per_part_on_postgres():
    import psycopg
    import temporal_self_fixture_db as fdb
    from psycopg.conninfo import make_conninfo

    schema = "who_uses_test_" + uuid4().hex[:10]
    dsn = make_conninfo(DSN, options=f"-c search_path={schema}")
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            import asyncio

            async def create() -> None:
                async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
                    await fdb.create_schema(conn)
            asyncio.run(create())
            with psycopg.connect(dsn, autocommit=True) as conn:
                _seed(conn)
            rep = _report_module().read_live(dsn, 1.0, now=T0 + timedelta(hours=1))
        finally:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    got = {(p["made_by"], p["offered_to"], k): (c["offered"], c["used"])
           for p in rep["who_uses"]["pairs"] for k, c in p["kinds"].items() if c["offered"]}
    assert got == {
        ("inquiry", "prime", "reading_turn"): (2, 1),        # offered in s1 and s2, named in s1; s3 is left out
        ("imagining", "prime", "dream_cycle"): (1, 0),
        ("seeing", "prime", "vision_percept"): (1, 0),       # the arc use is not a named use; s3 and s6 are left out
        ("seeing", "prime", "presence_transition"): (1, 0),
        ("prime", "inquiry", "prime_thought"): (1, 1),
        ("seeing", "inquiry", "vision_percept"): (1, 0),
        ("seeing", "imagining", "vision_percept"): (1, 0),   # the seed use is not a named use
    }
