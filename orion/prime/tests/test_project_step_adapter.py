"""Project-step intention adapter: active row becomes a notes_only carry; closed or missing refuses."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from orion.prime.intention_sources import project_step
from orion.prime.state import PrimeConcernV1
from orion.schemas.intention import IntentionSourceV1

PID = "proj_aaaaaaaaaaaa"
OPENED = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
WORKDIR = f"/mnt/orion-fcc/projects/{PID}"


def project_row(**kw):
    base = {
        "project_id": PID,
        "title": "Sky trail map",
        "why": "I want a lasting map of hops I take.",
        "status": "active",
        "workdir": WORKDIR,
        "opened_at": OPENED,
        "closed_at": None,
    }
    return {**base, **kw}


def test_adapt_active_project_is_a_notes_only_step():
    src = project_step.adapt(f"project:{PID}", project_row(), why="the next ridge is unmapped")
    assert isinstance(src, IntentionSourceV1)
    assert src.source == "project_step"
    assert src.route == "notes_only"
    assert src.workdir == WORKDIR
    assert src.quote_ref == f"orion_project:{PID}"
    assert src.horizon_at == OPENED + timedelta(seconds=project_step.HORIZON_SEC)
    assert "Sky trail map" in src.prompt
    assert "lasting map of hops" in src.prompt
    assert WORKDIR in src.prompt
    assert "project step" in src.prompt
    assert src.promised_at == OPENED


def test_adapt_accepts_a_naive_opened_at_as_utc():
    naive = datetime(2026, 12, 1, 12, 0)
    src = project_step.adapt(f"project:{PID}", project_row(opened_at=naive), why="w")
    assert isinstance(src, IntentionSourceV1)
    assert src.horizon_at == naive.replace(tzinfo=timezone.utc) + timedelta(seconds=project_step.HORIZON_SEC)


@pytest.mark.parametrize("row,words", [
    (None, "no project"),
    (project_row(status="closed", closed_at=OPENED), "is closed"),
    (project_row(status="paused"), "not active"),
    (project_row(status="active", workdir="/tmp/elsewhere/proj_aaaaaaaaaaaa"), "not under projects root"),
])
def test_adapt_refuses_missing_closed_and_non_active(row, words):
    out = project_step.adapt(f"project:{PID}", row, why="w")
    assert isinstance(out, str) and words in out


def test_take_on_refusal_is_none_for_an_active_project_concern():
    concern = PrimeConcernV1(
        concern_id="aabbccddeeff0011", text="a project I opened", event_ref=f"project:{PID}",
        opened_at=OPENED, last_evidence_at=OPENED,
    )
    assert project_step.take_on_refusal(concern) is None


def test_fetch_reads_orion_project_by_id():
    class Conn:
        async def fetchrow(self, sql, pid):
            self.args = (sql, pid)
            return {"project_id": pid, "status": "active"}

    conn = Conn()
    assert asyncio.run(project_step.fetch(conn, f"project:{PID}"))["project_id"] == PID
    assert conn.args[1] == PID and "orion_project" in conn.args[0] and "project_id = $1" in conn.args[0]


def test_adapt_refuses_when_the_kill_switch_is_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(project_step.ENABLED_ENV, "off")
    out = project_step.adapt(f"project:{PID}", project_row(), why="w")
    assert isinstance(out, str) and "off" in out
