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
NOW = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)  # 30 days later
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
    src = project_step.adapt(f"project:{PID}", project_row(), why="the next ridge is unmapped", now=NOW)
    assert isinstance(src, IntentionSourceV1)
    assert src.source == "project_step"
    assert src.route == "notes_only"
    assert src.workdir == WORKDIR
    assert src.quote_ref == f"orion_project:{PID}"
    assert src.horizon_at == NOW + timedelta(seconds=project_step.HORIZON_SEC)
    assert "Sky trail map" in src.prompt
    assert "lasting map of hops" in src.prompt
    assert WORKDIR in src.prompt
    assert "project step" in src.prompt
    assert src.promised_at == OPENED


def test_the_step_prompt_repeats_the_scope_card():
    card = {"first_step": "draw one hop", "done_when": "ten hops are drawn", "stop_when": "two weeks without one"}
    src = project_step.adapt(f"project:{PID}", project_row(**card), why="w", now=NOW)
    assert ("What I wrote before it started:\nThe first step I planned: draw one hop\n"
            "It is done when: ten hops are drawn\nI stop if: two weeks without one\n") in src.prompt
    # A project opened before the shelf existed joins to no idea: no heading over nothing.
    for empty in ({}, dict.fromkeys(card)):
        src = project_step.adapt(f"project:{PID}", project_row(**empty), why="w", now=NOW)
        assert "What I wrote before it started" not in src.prompt


def test_adapt_accepts_a_naive_opened_at_as_utc():
    naive = datetime(2026, 12, 1, 12, 0)
    src = project_step.adapt(f"project:{PID}", project_row(opened_at=naive), why="w", now=NOW)
    assert isinstance(src, IntentionSourceV1)
    assert src.promised_at == naive.replace(tzinfo=timezone.utc)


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


def test_the_deadline_counts_from_the_order_and_the_act_outlives_it():
    """Issue #5258: counted from the project's opened_at, a project older than 7 days got no step."""
    from orion.prime.intention import PrimeIntentionsStateV1, act_horizon_sec, make_act, order_horizon_for, take_on

    concern = PrimeConcernV1(concern_id="aabbccddeeff0011", text="t", event_ref=f"project:{PID}",
                             opened_at=NOW - timedelta(hours=20), last_evidence_at=NOW)
    start = NOW + timedelta(days=2)  # not_before
    deadline = order_horizon_for(concern, start)
    assert deadline == start + timedelta(days=7)
    hsec = act_horizon_sec(deadline, NOW)
    assert NOW + timedelta(seconds=hsec) > deadline
    st = take_on(PrimeIntentionsStateV1(), concern, why="w", thought_id="t1",
                 act=make_act(concern.concern_id, source="project_step", horizon_sec=hsec), horizon_sec=hsec,
                 not_before=start, now=NOW)
    assert st.open[0].horizon_at == deadline
    promise = concern.model_copy(update={"event_ref": "turn:abc"})
    assert order_horizon_for(promise, start) == promise.opened_at + timedelta(hours=72)
