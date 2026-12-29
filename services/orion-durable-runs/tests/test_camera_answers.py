"""What a camera answered Prime becomes one experience (app/camera_answers.py, POST /prime/look-answer). The real-database half needs
ORION_ADMISSION_TEST_DSN, a disposable database."""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

sys.path[:0] = [str(Path(__file__).resolve().parent)]      # with_db, run alone too

from fastapi import HTTPException  # noqa: E402

from app.camera_answers import row_of, store_answer  # noqa: E402
from orion.schemas.prime_look import CameraAnswerV1  # noqa: E402

AT = datetime(2026, 12, 25, 5, tzinfo=timezone.utc)
ANSWER = CameraAnswerV1(look_id="look_" + "a" * 16, camera="office", stream_id="cam0", question="Is there a red box on the shelf?", status="answered",
                        answer="A red box stands on the shelf.", picture_at=AT - timedelta(seconds=20), asked_at=AT - timedelta(seconds=21),
                        answered_at=AT, thought_id="t1")
TZ = "America/Denver"


def test_the_row_is_the_one_its_own_reader_makes():
    row = row_of(ANSWER, TZ)
    assert (row["event_id"], row["source_kind"], row["source_table"]) == ("camera_answer:" + ANSWER.look_id, "camera_answer", "prime_look")
    assert (row["occurred_at"], str(row["day_id"]), row["verdict"], row["subject_ref"]) == (AT, "2026-12-24", "answered", "camera:cam0")


def test_a_bad_answer_is_refused_and_no_database_is_said(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/none")
    from app import main

    monkeypatch.setattr(main, "_checkpointer_cm", None, raising=False)
    with pytest.raises(HTTPException) as no_db:
        asyncio.run(main.prime_look_answer(ANSWER.model_dump(mode="json")))
    assert no_db.value.status_code == 503
    monkeypatch.setattr(main, "_checkpointer_cm", object())
    half = {k: v for k, v in ANSWER.model_dump(mode="json").items() if k != "camera"}
    for bad in (half, {**ANSWER.model_dump(mode="json"), "answer": ""}, {**ANSWER.model_dump(mode="json"), "status": "failed"}, {}):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(main.prime_look_answer(bad))
        assert refused.value.status_code == 422 and "red box" not in str(refused.value.detail)


def test_nothing_is_taken_while_the_switch_is_off(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/none")
    from fastapi.testclient import TestClient

    from app import main
    from app.settings import Settings
    from orion.schemas.prime_look import ANSWER_PATH

    assert Settings.model_fields["prime_look_enabled"].default is False
    monkeypatch.setattr(main, "_checkpointer_cm", None, raising=False)
    client, body = TestClient(main.app), ANSWER.model_dump(mode="json")     # no ``with``: the service itself does not start
    monkeypatch.setattr(main._settings, "prime_look_enabled", False)
    assert client.post(ANSWER_PATH, json=body).status_code == 404
    monkeypatch.setattr(main._settings, "prime_look_enabled", True)
    assert client.post(ANSWER_PATH, json=body).status_code == 503           # taken, and there is no database here


@pytest.mark.skipif(not os.getenv("ORION_ADMISSION_TEST_DSN"), reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_it_is_stored_once_and_read_back_by_its_own_query():
    from app.temporal_self_sources import SourceReader
    from test_temporal_self_chronicle_postgres import with_db

    async def scenario_fn(pool):
        first, again = await store_answer(pool, ANSWER, TZ), await store_answer(pool, ANSWER.model_copy(update={"answer": "Something else."}), TZ)
        assert first == {"stored": True, "event_id": "camera_answer:" + ANSWER.look_id} and again["stored"] is False
        _, events = await SourceReader(pool, TZ).read(AT, AT + timedelta(minutes=1), ticks=False, kinds=["camera_answer"])
        [event] = [e for e in events if e is not None]
        assert event.payload["answer"] == "A red box stands on the shelf." and event.payload["picture_at"].startswith("2026-12-25T04:59:40")
        async with pool.connection() as conn:       # what the others read: no arc took it in
            row = await (await conn.execute("SELECT salience, label FROM temporal_self_event WHERE source_kind = 'camera_answer'")).fetchone()
        assert row["salience"] is None and row["label"] == event.label

    with_db(scenario_fn)
