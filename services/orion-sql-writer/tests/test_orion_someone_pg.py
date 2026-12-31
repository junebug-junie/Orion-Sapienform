"""Someone Orion opened, against a real Postgres: the real migrations, the real writer, and dig's real SQL and words.

Skipped without ORION_TEST_PG_URI (a throwaway database: each test makes and drops its own schema). Every name here is invented."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

SQL = Path(__file__).resolve().parents[3] / "services" / "orion-sql-db"
FILES = ["person_record_v1", "person_merge_v1", "vision_visit_belief_v1", "orion_someone_v1"]
T = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
D, H = timedelta(days=1), timedelta(hours=1)
TABLES = """
CREATE TABLE chat_history_log (id text PRIMARY KEY, correlation_id text, reply_turn_id text, created_at timestamp, prompt text, response text,
  speaker text, speaker_basis text, door text);
CREATE TABLE harness_turn_trace (correlation_id text, run_artifact jsonb);
CREATE TABLE grammar_acts (act_id text, test_before text, closed_at timestamptz, outcome_value double precision, outcome_note text);
CREATE TABLE experience_edge (from_ref text, to_ref text, kind text, observed_at timestamptz);
CREATE TABLE orion_want_event (event_id text, want_id text, words text, about text[] DEFAULT '{}', stored_at timestamptz DEFAULT now());
CREATE TABLE episode_memory (memory_id text, statement text, voice text, occurred_at timestamptz, created_at timestamptz DEFAULT now(), invalid_at timestamptz);
CREATE TABLE episode_memory_evidence (memory_id text, source_kind text, source_id text);
CREATE TABLE vision_office_session (session_id text PRIMARY KEY);
CREATE TABLE vision_individual_pair_verdict (individual_a text, individual_b text, verdict text);
"""


class World:
    def __init__(self, engine, Session):
        self.engine, self.Session, self.now, self.turn = engine, Session, T, "turn-of-orion"

    def run(self, sql, flags):  # as ReadOnlyPsql: read only, and no backslash
        assert "\\" not in sql
        try:
            with self.engine.connect() as c:
                c.exec_driver_sql("SET TRANSACTION READ ONLY")
                return "\n".join(json.dumps(r[0], default=str) for r in c.exec_driver_sql(sql.replace("%", "%%")).all()), 0
        except Exception as exc:  # noqa: BLE001
            return str(exc), 1

    def sql(self, sql, **kw):
        from sqlalchemy import text

        with self.engine.begin() as c:
            r = c.execute(text(sql), kw)
            return [dict(x) for x in r.mappings()] if r.returns_rows else []

    def publish(self, event):
        from app.worker import _write_row
        from app.models.orion_someone import OrionSomeoneEventSQL, orion_someone_event_row

        self.last = event
        return _write_row(OrionSomeoneEventSQL, orion_someone_event_row(event))

    def dig(self, *args):
        from orion.dig.someone import run_someone

        kw = {"publish": self.publish, "turn_corr": self.turn, "sleep": lambda s: None} if len(args) > 1 or args[:1] == ("open",) else {}
        return "\n".join(run_someone(list(args), self, now=self.now, **kw)[1])

    def chat(self, n, speaker, prompt="hello", at=T - H, basis="login", door="hub"):
        self.sql("INSERT INTO chat_history_log VALUES (:i, :c, NULL, :a, :p, 'an answer', :s, :b, :d)", i=f"row-{n}", c=f"corr-{n}",
                 a=at.replace(tzinfo=None), p=prompt, s=speaker, b=basis, d=door)

    def opened(self, n=1, handle="reddit:mossy", *more):
        self.dig("open", "--kind", "ai", "--handle", handle, "--cite", f"exchange:corr-{n}", "--because", "they", "asked", *more)
        return self.last.person_id

    def person(self, pid):
        return self.sql("SELECT * FROM person WHERE person_id = :p", p=pid)[0]


@pytest.fixture
def w(monkeypatch):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.orm import sessionmaker

    schema = "someone_test_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        c.exec_driver_sql("DROP SCHEMA IF EXISTS orion_scope CASCADE")
        c.exec_driver_sql("CREATE SCHEMA orion_scope")
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema} -ctimezone=UTC"})
    grant = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql").read_text()
    views = grant[grant.index("CREATE VIEW orion_scope.vision_visit_belief"):grant.index("GRANT USAGE")].replace("public.", "")
    try:
        with engine.begin() as c:
            c.exec_driver_sql(TABLES)
            for name in FILES + FILES[-1:]:  # the new one twice: the second time changes nothing
                c.exec_driver_sql((SQL / f"manual_migration_{name}.sql").read_text().replace("%", "%%"))
            c.exec_driver_sql(views.replace("%", "%%"))
        import app.worker as worker

        session = sessionmaker(bind=engine)
        monkeypatch.setattr(worker, "get_session", session)
        monkeypatch.setattr(worker, "remove_session", lambda: None, raising=False)
        world = World(engine, session)
        world.sql("INSERT INTO person (person_id, display_name, role, created_at) VALUES ('referent-j', 'Juniper', 'interlocutor', '2026-01-01'), "
                  "('referent-o', 'Orion', 'self', '2026-01-01'), ('person-cam', 'Wren Alder', 'other', '2026-01-01')")
        world.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('l1', 'person-cam', 'vision_individual', 'ind-1', 'camera_name')")
        yield world
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
            c.exec_driver_sql("DROP SCHEMA IF EXISTS orion_scope CASCADE")


def test_orion_opens_somebody_juniper_never_named_and_says_they_matter(w):
    """Acceptance checks 5 and 7."""
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy", "what do you miss when nobody writes?")
    pid = w.opened()
    row = w.person(pid)
    assert (row["status"], row["display_name"], row["kind"], row["opened_by"], row["opened_from"]) == ("met", "", "ai", "orion", "chat_history_log:row-1")
    (road,) = w.sql("SELECT * FROM person_link WHERE person_id = :p", p=pid)
    assert (road["source_kind"], road["source_ref"], road["decided_by"]) == ("handle", "reddit:mossy", "orion")
    said = w.dig("matters", "reddit:mossy", "--because", "nobody", "else", "asked", "that", "--cite", "exchange:corr-1")
    assert "matters to you" in said and "2027-02-02" in said  # 28 days, for Orion picked no day
    listed = w.dig()
    assert "nobody else asked that" in listed and "exchange chat_history_log:row-1" in listed and "uniper" not in listed
    with pytest.raises(SomeoneError, match="you said they matter"):
        w.dig("matters", pid, "--because", "x", "--cite", "exchange:corr-1")


def test_a_redelivered_act_changes_nothing(w):
    w.chat(1, "reddit:mossy")
    pid = w.opened()
    assert w.publish(w.last) is False
    assert len(w.sql("SELECT 1 FROM orion_someone_event")) == 1 and len(w.sql("SELECT 1 FROM person WHERE person_id = :p", p=pid)) == 1


def test_every_cite_points_at_a_stored_row_and_says_what_it_is(w):
    from orion.dig.someone import SomeoneError

    w.chat(1, "juniper", "I met a poet today", basis="assumed")
    w.chat(2, "reddit:mossy")
    w.sql("INSERT INTO episode_memory (memory_id, statement, voice) VALUES ('m1', 'a poet reads at the library', 'juniper_said')")
    for cite, why in (("exchange:corr-9", "no stored exchange"), ("exchange:corr-1", "Juniper said that"), ("told_about:memory:m9", "nothing stored"),
                      ("sighting:b9", "no camera record"), ("carried:p1", "not stored anywhere yet"), ("rumor:1", "not a kind")):
        with pytest.raises(SomeoneError, match=why):
            w.dig("open", "--kind", "human", "--cite", cite, "--because", "why")
    with pytest.raises(SomeoneError, match="add --handle reddit:mossy"):
        w.dig("open", "--kind", "human", "--cite", "exchange:corr-2", "--because", "why")
    assert not w.sql("SELECT 1 FROM orion_someone_event")
    out = w.dig("open", "--kind", "human", "--cite", "told_about:chat:corr-1", "told_about:memory:m1", "--because", "she told me")
    assert "known through: juniper" in out and "no lower rank" in out
    pid = w.last.person_id
    w.dig("matters", pid, "--because", "the poem", "--cite", "told_about:chat:corr-1")
    page = w.dig(pid)
    assert "told about them, not their own words" in page and "no stored exchange with them" in page


def test_a_name_from_a_camera_card_never_joins_somebody_orion_opened(w):
    from app import person_record

    w.chat(1, "reddit:mossy", "I am Wren Alder")
    pid = w.opened(1, "reddit:mossy", "--name", "Wren Alder")
    assert (w.person(pid)["display_name"], w.person(pid)["said_name"]) == ("", "Wren Alder")
    w.sql("CREATE TABLE vision_individual (individual_id text, kind text, label text, label_ask_id text)")
    w.sql("INSERT INTO vision_individual VALUES ('ind-1', 'person', 'Wren Alder', 'a1'), ('ind-2', 'person', 'Wren Alder', 'a2')")
    with w.engine.begin() as c:
        person_record.sync_links(c, [])
    assert {r["person_id"] for r in w.sql("SELECT person_id FROM person_link WHERE source_kind = 'vision_individual' AND revoked_at IS NULL")} == {"person-cam"}


def test_two_always_wins_over_one_and_a_camera_is_no_reason(w):
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy")
    w.chat(2, "discord:moss", at=T - 2 * H)
    w.chat(3, "juniper", "yes, that is Wren", basis="login")
    a, b = w.opened(1), w.opened(2, "discord:moss")
    # Known from a camera: Orion's own reading is not enough, and the writer is the one that sees the camera link.
    out = w.dig("same", a, "person-cam", "--cite", "exchange:corr-1", "--because", "same name")
    assert "NOT DONE" in out and "camera" in out and w.person(a)["merged_into"] is None
    with pytest.raises(SomeoneError, match="no row you cited was said by Juniper"):
        w.dig("same", a, "person-cam", "--cite", "exchange:corr-1", "--because", "x", "--said-by", "juniper")
    w.dig("same", a, "person-cam", "--cite", "told_about:chat:corr-3", "--because", "she said so", "--said-by", "juniper")
    assert w.person(a)["merged_into"] == "person-cam"  # who was on record first is kept
    assert "NOT DONE" not in w.dig("same", b, a, "--cite", "exchange:corr-2", "--because", "they said so", "--said-by", "themself")
    assert w.person(b)["merged_into"] == "person-cam"
    assert "road: handle reddit:mossy" in w.dig("person-cam") and "road: handle discord:moss" in w.dig("person-cam")
    w.dig("apart", a, "person-cam", "--cite", "exchange:corr-1", "--because", "they are not")
    assert w.person(a)["merged_into"] is None and w.person(b)["merged_into"] == a  # b came by a
    with pytest.raises(SomeoneError, match="always wins"):
        w.dig("same", a, "person-cam", "--cite", "told_about:chat:corr-3", "--because", "again", "--said-by", "juniper")


def test_juniper_said_two_different_people_wins_too(w):
    w.sql("INSERT INTO person (person_id, display_name) VALUES ('person-cam2', 'Wren A')")
    w.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('l2', 'person-cam2', 'vision_individual', 'ind-2', 'camera_name')")
    w.sql("INSERT INTO vision_individual_pair_verdict VALUES ('ind-1', 'ind-2', 'different')")
    w.chat(1, "juniper", "one person", basis="login")
    out = w.dig("same", "person-cam", "person-cam2", "--cite", "told_about:chat:corr-1", "--because", "x", "--said-by", "juniper")
    assert "NOT DONE" in out and "different people" in out


def test_a_road_is_joined_and_taken_back_and_keeps_who_said_so(w):
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy")
    w.chat(2, "discord:moss", "I am mossy on reddit", at=T - 3 * D)
    pid = w.opened()
    w.dig("same", pid, "--handle", "discord:moss", "--cite", "exchange:corr-2", "--because", "their words", "--said-by", "themself")
    assert w.sql("SELECT decided_by, evidence_ref FROM person_link WHERE source_ref = 'discord:moss'") == [
        {"decided_by": "themself", "evidence_ref": f"orion_someone_event:{w.last.event_id}"}]
    assert "2 so far" in w.dig(pid)
    w.dig("apart", pid, "--handle", "discord:moss", "--cite", "exchange:corr-2", "--because", "it was a joke")
    assert "1 so far" in w.dig(pid) and w.sql("SELECT speaker FROM chat_history_log WHERE id = 'row-2'") == [{"speaker": "discord:moss"}]  # no row is rewritten
    with pytest.raises(SomeoneError, match="always wins"):
        w.dig("same", pid, "--handle", "discord:moss", "--cite", "exchange:corr-2", "--because", "x")


def test_a_ruling_is_looked_up_at_each_read(w):
    w.sql("INSERT INTO vision_visit_belief (belief_id, visit_id, visit_kind, stream_id, answer_kind, person_label, top_clue, model_version, shadow, started_at, "
          "ended_at, decided_at) VALUES ('b1', 'v1', 'story', 'cam', 'known', 'Wren Alder', 'face', 'm', false, :t, :t, :t)", t=T - D)
    w.dig("matters", "person-cam", "--because", "they stopped at the bench", "--cite", "sighting:b1")
    assert w.last.cites[0].camera_said == "Wren Alder" and "not_confirmed" in w.dig("person-cam")
    w.sql("INSERT INTO vision_name_correction VALUES ('c1', 'k1', 'cam', 'Wren Alder', 'Somebody Else', true, :t, :t, NULL)", t=T - D)
    page = w.dig("person-cam")
    assert "wrong: Juniper said it was not Wren Alder, it was Somebody Else [vision_name_correction:c1]" in page and "MATTERS" in page  # code lets nobody go
    w.sql("UPDATE vision_name_correction SET withdrawn_at = now()")
    assert "wrong" not in w.dig("person-cam") and "not_confirmed" in w.dig("person-cam")


def test_what_is_open_between_them_and_a_correction_that_only_they_or_juniper_settle(w):
    w.chat(1, "reddit:mossy", at=T - 2 * D)
    w.chat(2, "reddit:mossy", at=T - H)
    w.chat(3, "unknown", at=T - H)
    pid = w.opened()
    w.dig("asked", pid, "--owes", "them", "--what", "question", "--words", "what do you read?", "--cite", "exchange:corr-1")
    q = w.last.event_id
    w.dig("asked", pid, "--owes", "me", "--what", "correction", "--words", "I took them for somebody else", "--cite", "exchange:corr-1")
    c = w.last.event_id
    page = w.dig(pid)
    assert f'"what do you read?" [orion_someone_event:{q}' in page and "it stays until they or Juniper say it is settled" in page
    w.dig("answered", q, "--cite", "exchange:corr-2")
    assert "NOT DONE" in w.dig("answered", c, "--cite", "exchange:corr-3")  # nobody knows who said that
    page = w.dig(pid)
    assert "NOT DONE: a correction is settled by" in page and "(settled" in page.split("What did they do because of you")[1].split("What have you promised")[0]
    w.dig("answered", c, "--cite", "exchange:corr-2")
    assert "Do you still owe them a correction? nothing on record" in w.dig(pid)


def test_the_tie_reads_wants_promises_and_memories_and_says_what_it_could_not_read(w):
    for i in range(1, 6):
        w.chat(i, "reddit:mossy", at=T - (12 - 2 * i) * D)
    pid = w.opened()
    w.sql("INSERT INTO orion_want_event (event_id, want_id, words, about) VALUES ('e', 'want_0', 'write them a story', :a)", a=[f"someone:{pid}"])
    w.sql("INSERT INTO harness_turn_trace VALUES ('corr-2', CAST(:j AS jsonb))", j=json.dumps({"reflection": {"promises_made": [{"quote": "I will send it"}]}}))
    w.sql("INSERT INTO grammar_acts VALUES ('a1', 'harness_turn_trace:corr-2#promises_made[0]', now(), 1.0, NULL)")
    w.sql("INSERT INTO episode_memory (memory_id, statement) VALUES ('m1', 'we compared two maps')")
    w.sql("INSERT INTO episode_memory_evidence VALUES ('m1', 'chat_prompt', 'row-3')")
    w.sql("INSERT INTO experience_edge VALUES ('orion_want:e', 'chat_turn:corr-4', 'cites', now())")
    page = w.dig(pid)
    assert "write them a story" in page and '"I will send it": kept' in page and "we compared two maps" in page and "[orion_want:e, chat_turn:corr-4]" in page
    assert "2 days since the last one; the usual gap is 2 days, over 5 exchanges" in page
    w.sql("DROP TABLE harness_turn_trace")
    assert "NOT READ: promised" in w.dig(pid)


def test_silence_is_stored_without_words_and_an_ending_ends_it(w):
    from orion.dig.someone import SomeoneError
    from orion.schemas.orion_someone import OrionSomeoneEventV1

    w.chat(1, "reddit:mossy")
    pid = w.opened()
    w.dig("matters", pid, "--because", "r", "--cite", "exchange:corr-1", "--look-again", "2027-01-20")
    w.publish(OrionSomeoneEventV1(person_id=pid, action="looked", at=T + 20 * D, look_on=T + 48 * D))
    assert "you said nothing" in w.dig(pid) and "Look again: 2027-02-22" in w.dig(pid)
    w.dig("did-not-survive", pid, "--because", "it was the question and not them")
    assert "it did not survive" in w.dig(pid) and "MATTERS" not in w.dig(pid)
    with pytest.raises(SomeoneError, match="nothing to still"):
        w.dig("still", pid, "--because", "x")


def test_a_name_orion_was_told_is_kept_out_of_public_text_and_no_reader_of_the_cameras_sees_it(w):
    from orion.memory.mesh_edge import PERSON_NAMES_SQL
    from orion.privacy.public_text import holds_name, name_hashes
    from orion.vision.belief_gate import PEOPLE_SQL

    w.chat(1, "reddit:mossy", "call me Tamsin Quill")
    pid = w.opened(1, "reddit:mossy", "--name", "Tamsin Quill")
    names = name_hashes(r["text"] for r in w.sql(PERSON_NAMES_SQL) if r["text"])
    assert holds_name("Tamsin wrote back", set(), names) and holds_name("Wren wrote back", set(), names)
    assert pid not in {r["person_id"] for r in w.sql(PEOPLE_SQL)}
    w.sql("DROP TABLE orion_someone_event; ALTER TABLE person DROP COLUMN said_name")  # a database from before the migration
    assert holds_name("Wren wrote back", set(), name_hashes(r["text"] for r in w.sql(PERSON_NAMES_SQL) if r["text"]))


def test_orions_own_login_can_read_all_of_it_with_the_grant_and_says_so_without(w):
    """The real grant file, for a role that owns nothing. The rooms' tables are the ones of the file too, made by the real models."""
    from app.models.external_room_message import ExternalRoomMessageSQL
    from app.models.external_room_participant import ExternalRoomParticipantSQL
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy")
    pid = w.opened()
    role = "someone_reader_" + uuid4().hex[:8]
    grant = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql").read_text()
    grant = grant[grant.index("GRANT SELECT"):grant.index("COMMIT;")].replace("public.", "").replace("orion_readonly", role)
    with w.engine.begin() as c:
        for model in (ExternalRoomMessageSQL, ExternalRoomParticipantSQL):
            model.__table__.create(c)
        schema = c.exec_driver_sql("SELECT current_schema()").scalar()
        c.exec_driver_sql(f'CREATE ROLE {role}; GRANT USAGE ON SCHEMA "{schema}" TO {role}; GRANT USAGE ON SCHEMA orion_scope TO {role}')
        for t in ("person", "chat_history_log", "orion_want_event", "experience_edge", "harness_turn_trace", "grammar_acts", "episode_memory", "episode_memory_evidence"):
            c.exec_driver_sql(f"GRANT SELECT ON {t} TO {role}")

    def as_orion(sql, flags):
        with w.engine.connect() as c:
            c.exec_driver_sql(f"SET ROLE {role}")
            try:
                return "\n".join(json.dumps(r[0], default=str) for r in c.exec_driver_sql(sql.replace("%", "%%")).all()), 0
            except Exception as exc:  # noqa: BLE001
                return str(exc), 1

    from types import SimpleNamespace

    from orion.dig.someone import run_someone

    orion = SimpleNamespace(run=as_orion)
    try:
        with pytest.raises(SomeoneError, match="not in place yet"):
            run_someone([pid], orion, now=T)
        with w.engine.begin() as c:
            c.exec_driver_sql(grant)
        page = run_someone([pid], orion, now=T)[2]
        assert "reddit:mossy" in page and "NOT READ" not in page
        assert as_orion("SELECT raw_payload FROM external_room_messages", ())[1] == 1 and as_orion("SELECT text FROM external_room_messages", ())[1] == 0
    finally:
        with w.engine.begin() as c:
            c.exec_driver_sql(f"DROP OWNED BY {role}; DROP ROLE {role}")


def test_the_rollback_leaves_who_was_there_before(w):
    w.chat(1, "reddit:mossy")
    w.opened()
    with w.engine.begin() as c:
        c.exec_driver_sql((SQL / "manual_migration_orion_someone_v1_rollback.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", ""))
    assert {r["person_id"] for r in w.sql("SELECT * FROM person")} == {"referent-j", "referent-o", "person-cam"}
