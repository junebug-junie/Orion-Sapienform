"""Who spoke a chat row, from the bus events to the stored row, against a REAL Postgres.

The live tables are built as they are today (without the new columns), then the migration file itself is applied.
``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP both chat tables and chat_message.

    docker run --rm --init -d --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_chat_speaker_pg.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

MIGRATION = Path(__file__).resolve().parents[2] / "orion-sql-db" / "manual_migration_chat_history_speaker_v1.sql"
SAID = ("speaker", "speaker_basis", "door")
HERS = {"speaker": "juniper", "speaker_basis": "assumed", "door": "hub"}
TOWN = {"external_room": {"platform": "aitown"}}


@pytest.fixture
def chat(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import scoped_session, sessionmaker

    from app import main, worker

    engine = create_engine(PG)
    models = (worker.ChatHistoryLogSQL, worker.AitownChatHistoryLogSQL, worker.ChatMessageSQL)
    with engine.begin() as conn:
        for model in models:
            conn.exec_driver_sql(f"DROP TABLE IF EXISTS {model.__tablename__}")
    for model in models:
        model.__table__.create(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE chat_history_log " + ", ".join(f"DROP COLUMN {c}" for c in SAID))
    factory = sessionmaker(bind=engine)
    scoped = scoped_session(factory)
    monkeypatch.setattr(worker, "get_session", lambda: scoped())
    monkeypatch.setattr(worker, "remove_session", scoped.remove)
    monkeypatch.setattr(worker, "session_factory", factory)

    class Chat:
        def migrate(self):
            with engine.begin() as conn:
                conn.exec_driver_sql(MIGRATION.read_text())
            main.check_chat_columns(engine)

        def check(self):
            main.check_chat_columns(engine)

        def turn(self, cid, prompt="hi", client_meta=None, **said):
            return worker._write_row(worker.ChatHistoryLogSQL, {
                "id": cid, "correlation_id": cid, "source": "hub_orion", "prompt": prompt, "response": "hello",
                "session_id": "s1", "client_meta": client_meta, "turn_origin": "typed", **said})

        def message(self, cid, role, content, client_meta=None, said=None):
            return worker._write_row(worker.ChatMessageSQL, {
                "message_id": f"{cid}:{role}", "correlation_id": cid, "session_id": "s1", "role": role,
                "speaker": "user" if role == "user" else "orion-hub", "content": content, "client_meta": client_meta,
                "said": said})

        def row(self, cid, columns, table="chat_history_log"):
            with engine.connect() as conn:
                return conn.exec_driver_sql(
                    f"SELECT {', '.join(columns)} FROM {table} WHERE id = %s", (cid,)).one_or_none()

        opened_by = staticmethod(lambda cid: (worker._fetch_chat_turn_for_memory_emit(cid) or {}).get("initiated_by"))

    yield Chat()
    worker.set_chat_columns_ready(chat=(), town=())
    scoped.remove()
    engine.dispose()


def test_before_the_migration_the_turn_lands_and_only_the_speaker_is_missing(chat, caplog):
    chat.check()
    assert "speaker, speaker_basis, door" in caplog.text and "MISSING: turn_origin" not in caplog.text
    chat.turn("c1", **HERS)
    assert chat.row("c1", ("prompt", "response", "turn_origin")) == ("hi", "hello", "typed")
    assert chat.opened_by("c1") == "juniper"    # a read of the whole row works too


@pytest.mark.parametrize("turn_first", [True, False])
def test_the_turn_says_who_spoke_and_the_message_lines_do_not_change_it(chat, turn_first):
    chat.migrate()
    guest = {"speaker": "unknown", "speaker_basis": "none", "door": "game"}
    for cid, said in (("hers", HERS), ("guest", guest)):
        events = [lambda: chat.turn(cid, **said),
                  lambda: (chat.message(cid, "user", "hi"), chat.message(cid, "assistant", "hello"))]
        for event in events if turn_first else reversed(events):
            event()
        assert chat.row(cid, SAID) == tuple(said.values())
    assert (chat.opened_by("hers"), chat.opened_by("guest")) == ("juniper", "someone_else")


def test_orions_outreach_has_only_a_message_event_and_still_says_orion(chat):
    chat.migrate()
    chat.message("out", "assistant", "I was thinking.", {"unsolicited": True})
    assert chat.row("out", SAID) == ("orion", "none", "hub")
    assert chat.opened_by("out") == "orion"
    chat.message("painting", "assistant", "The little car at the door.", {"source": "orion_paint", "run_id": "r", "turn_correlation_id": "t"})
    assert chat.row("painting", SAID) == ("orion", "none", "hub"), "a blank speaker reads as Juniper"
    chat.message("plain", "assistant", "hello", {"mode": "orion"})
    assert chat.row("plain", SAID) == (None, None, None)


def test_a_line_whose_turn_event_never_comes_still_says_who_spoke(chat):
    """A turn that failed, and Juniper's mirror, send only the message."""
    chat.migrate()
    chat.message("failed", "user", "hi", said=HERS)
    assert chat.row("failed", SAID) == tuple(HERS.values())
    # An event from an older Hub says nothing: the row stays empty and the live check counts it.
    chat.message("old", "user", "hi")
    assert chat.row("old", SAID) == (None, None, None)


@pytest.mark.parametrize("turn_first", [True, False])
def test_the_turn_event_is_right_when_the_message_says_otherwise(chat, turn_first):
    chat.migrate()
    guest = {"speaker": "unknown", "speaker_basis": "none", "door": "game"}
    events = [lambda: chat.turn("c", **guest), lambda: chat.message("c", "user", "hi", said=HERS)]
    for event in events if turn_first else reversed(events):
        event()
    assert chat.row("c", SAID) == tuple(guest.values())


HUB_CAR_CLIP = """
import json
from scripts.chat_history import build_chat_history_envelope, build_chat_turn_envelope
same = dict(session_id="s", correlation_id="6f1d2c1e-0000-4000-8000-000000000001", turn_origin="car_voice", source_label="hub_orion")
words = "My sister is selling her boat in Marlow."
line = build_chat_history_envelope(content=words, role="user", speaker="user", **same)
turn = build_chat_turn_envelope(prompt=words, response="Boats are a lot of work.", user_id=None, turn_id=same["correlation_id"], **same)
print("OUT" + json.dumps([line.payload.model_dump(mode="json"), turn.payload.model_dump(mode="json")]))
"""


@pytest.mark.parametrize("turn_arrives", [True, False])
def test_a_car_clip_from_hubs_envelope_to_a_refused_memory(chat, turn_arrives):
    """Hub's own code builds the events, this service stores them, the distiller's own loader reads the row. Not here: the
    car's socket, which sets turn_origin, and the bus."""
    import json
    import subprocess
    import sys

    from orion.memory.episode.distill import turns_from_rows
    from orion.memory.episode.validate import validate_distillation
    from orion.schemas.memory_episode import EpisodeDistillationV1

    root = Path(__file__).resolve().parents[3]
    ran = subprocess.run([sys.executable, "-c", HUB_CAR_CLIP], cwd=root / "services" / "orion-hub", text=True, capture_output=True,
                         env={**os.environ, **{f"CHANNEL_{c}": "unused" for c in (
                             "VOICE_TRANSCRIPT", "VOICE_LLM", "VOICE_TTS", "COLLAPSE_INTAKE", "COLLAPSE_TRIAGE")}, "PYTHONPATH": f"{root}:{root / 'services' / 'orion-hub'}"})
    assert ran.returncode == 0, ran.stderr[-2000:]
    line, turn = json.loads(next(x for x in ran.stdout.splitlines() if x.startswith("OUT"))[3:])
    cid = turn["correlation_id"]
    chat.migrate()
    chat.message(cid, "user", line["content"], said=line["said"])
    if turn_arrives:
        chat.turn(cid, **{k: turn[k] for k in ("prompt", *SAID)})
    assert chat.row(cid, SAID) == ("juniper", "assumed", "car")
    columns = ("correlation_id", "prompt", "response", "created_at", *SAID)
    turns = turns_from_rows([dict(zip(columns, chat.row(cid, columns)))])
    memory = {"purpose": "happened", "voice": "juniper_said", "channel": "chat", "stakes": "low", "stakes_reason": "none",
              "statement": "Juniper told me her sister is selling a boat.",
              "evidence": [{"turn": "t1", "field": "prompt", "quote": "My sister is selling her boat"}]}
    result = validate_distillation(EpisodeDistillationV1.model_validate({"memories": [memory]}), turns, episode_id="car")
    assert result.memories == [] and [r.reason for r in result.rejections] == ["somebody_elses_words_labelled_as_junipers"]


def test_a_row_from_before_the_columns_is_junipers(chat):
    chat.turn("old")
    chat.migrate()
    assert chat.row("old", SAID) == (None, None, None)
    assert chat.opened_by("old") == "juniper"


def test_a_town_row_still_lands_in_the_mirror_which_has_no_speaker(chat):
    chat.migrate()
    chat.turn("npc", client_meta=TOWN, **HERS)
    assert chat.row("npc", ("prompt",)) is None
    assert chat.row("npc", ("prompt", "turn_origin"), "aitown_chat_history_log") == ("hi", "typed")


def test_the_database_refuses_a_basis_or_door_it_does_not_know(chat):
    from sqlalchemy.exc import IntegrityError

    chat.migrate()
    for wrong in ({"speaker_basis": "guessed"}, {"door": "window"}):
        with pytest.raises(IntegrityError):
            chat.turn("bad", **{**HERS, **wrong})
