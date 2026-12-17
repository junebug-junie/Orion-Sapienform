"""A failed Mind call, end to end (issue #5295, Orion's review of PR #5324, question 1).

orion-thought's own code makes and publishes the envelope, this service's handler stores it, and the view Orion reads
(orion_scope.mind_run_phase) must show it. orion-thought runs in its own process: both services name their package "app".
Opt-in like the other DB tests (ORION_SQL_WRITER_TEST_DATABASE_URI); the table lives in a throwaway schema.
"""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import scoped_session, sessionmaker

from app import worker
from app.db import Base
from app.models.mind_run import MindRunSQL
from orion.core.bus.bus_schemas import BaseEnvelope

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[3]
VIEW_SQL = REPO / "scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql"
# A real turn id is a UUID; the writer replaces any other correlation_id with the envelope's.
PUBLISH = """
import asyncio
from types import SimpleNamespace
import httpx
from app import mind_enrichment as me
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1

TURN = "0f9d5a52-1111-4222-8333-444455556666"

def timeout(request):
    raise httpx.ReadTimeout("", request=request)

class Bus:
    async def publish(self, channel, envelope):
        print("ENVELOPE " + envelope.model_dump_json())

async def main():
    me._mind_transport = lambda: httpx.MockTransport(timeout)
    request = StanceReactRequestV1(
        correlation_id=TURN, session_id="sess-1", user_message="hello", stance_inputs={}, repair_bundle=None,
        association=HubAssociationBundleV1(correlation_id=TURN, broadcast=None, broadcast_stale=True,
                                           read_source="hub_sql_fallback"))
    mind_req = me.build_light_mind_request(request, wall_time_ms=1000, router_profile="default")
    settings = SimpleNamespace(mind_base_url="http://mind.test", mind_timeout_sec=1.0)
    result = await me.run_mind_for_thought(mind_req, settings=settings, correlation_id=TURN)
    await me.publish_mind_run_artifact_for_thought(
        Bus(), source=ServiceRef(name="orion-thought"), request=request, mind_req=mind_req, mind_res=result,
        channel="orion:mind:artifact")

asyncio.run(main())
"""


@pytest.fixture
def engine(monkeypatch):
    uri = os.environ.get("ORION_SQL_WRITER_TEST_DATABASE_URI")
    if not uri:
        pytest.skip("ORION_SQL_WRITER_TEST_DATABASE_URI not set")
    schema = f"mind_fail_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    eng = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    Base.metadata.create_all(bind=eng, tables=[MindRunSQL.__table__])
    sessions = scoped_session(sessionmaker(bind=eng))
    monkeypatch.setattr(worker, "get_session", sessions)
    monkeypatch.setattr(worker, "remove_session", sessions.remove)
    try:
        yield eng
    finally:
        sessions.remove()
        eng.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def test_a_timed_out_mind_call_reaches_the_view(engine) -> None:
    out = subprocess.run([sys.executable, "-c", PUBLISH], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": f"{REPO / 'services/orion-thought'}:{REPO}"})
    sent = [line for line in out.stdout.splitlines() if line.startswith("ENVELOPE ")]
    assert len(sent) == 1, out.stderr[-2000:]

    asyncio.run(worker.handle_envelope(BaseEnvelope.model_validate_json(sent[0].removeprefix("ENVELOPE "))))

    sql = "\n".join(line.split("--", 1)[0] for line in VIEW_SQL.read_text().splitlines())
    query = re.search(r"mind_run_phase AS\s+(SELECT.*?);", sql, re.S).group(1).replace("public.mind_runs", "mind_runs")
    with engine.connect() as conn:
        rows = conn.exec_driver_sql(
            f"SELECT correlation_id, ok, error_code, phase_name, caller_waited_ms FROM ({query}) v").all()
    assert len(rows) == 1
    assert tuple(rows[0][:4]) == ("0f9d5a52-1111-4222-8333-444455556666", False, "mind_http_timeout", None)
    assert rows[0][4] >= 0
