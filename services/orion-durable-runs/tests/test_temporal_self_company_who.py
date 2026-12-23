"""GET /temporal-self/frame says who is at the camera now, and never fails for want of it (2026-12-23)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.temporal_self_store import ChronicleStore

NOW = datetime(2026, 12, 23, 19, 30, tzinfo=timezone.utc)
ARC = {"arc_id": "a1", "kind": "company", "subject_ref": "carbon", "subject_label": "", "status": "open"}


class _Pool:
    def __init__(self, frame, visits):
        self.frame, self.visits, self.reads = frame, visits, []

    def connection(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def execute(self, sql, params=None):
        self.reads.append(sql)
        visits, frame = self.visits, self.frame

        class _Cur:
            async def fetchone(self):
                return {"projection_json": frame} if frame is not None else None

            async def fetchall(self):
                return visits

        if "vision_office_session" in sql and isinstance(visits, Exception):
            raise visits
        return _Cur()


def visit(age=20):
    return {"stream_id": "carbon", "started_at": NOW, "updated_at": NOW - timedelta(seconds=age),
            "who": {"people": [{"name": "Juniper", "basis": "face"}], "unknown": 0, "prior_dominant": "juniper",
                    "face": {"last_at": NOW.isoformat()}}}


def frame(arc=ARC):
    return {"active_by_kind": {"company": arc}, "arcs_today": [arc]}


def read(stored, visits):
    pool = _Pool(stored, visits)
    return asyncio.run(ChronicleStore(pool).frame_with_company(NOW)), pool


def test_an_open_company_arc_is_served_with_who_and_the_ground():
    got, _ = read(frame(), [visit()])
    assert got["arcs_today"][0]["subject_label"] == got["active_by_kind"]["company"]["subject_label"] == \
        "Juniper (from the face)"


@pytest.mark.parametrize("visits", [[], [visit(age=3600)], RuntimeError("relation does not exist")])
def test_no_fresh_visit_or_a_failed_read_serves_the_stored_frame(visits):
    assert read(frame(), visits)[0] == frame()


def test_no_company_no_extra_read():
    stored = {"active_by_kind": {}, "arcs_today": [{**ARC, "status": "closed"}]}
    got, pool = read(stored, [visit()])
    assert got == stored and len(pool.reads) == 1
    assert read(None, [visit()])[0] is None
