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
  speaker text, speaker_basis text, door text, client_meta jsonb);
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

    def brought(self, n, *parts, at=T - H, own="look at this thread"):
        """Juniper's own line with other people's words beside it, stored as Hub stores it. A part: (platform, handle, words, text)."""
        from orion.schemas.carried import CARRIED_KEY, carried_from_page

        self.chat(n, "juniper", own, at=at, basis="assumed")
        page = {"parts": [dict(zip(("platform", "handle", "words", "text"), p)) for p in parts]}
        self.sql("UPDATE chat_history_log SET client_meta = CAST(:m AS jsonb) WHERE id = :i", i=f"row-{n}",
                 m=json.dumps({"door": "hub", CARRIED_KEY: carried_from_page(page, own_words=own).model_dump(mode="json")}))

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


def test_somebody_whose_words_juniper_brought_is_found_opened_and_cited_as_themselves(w):
    """One message with five people. Only exact words are theirs, and none of them are ever Juniper's."""
    from orion.dig.someone import SomeoneError

    w.brought(1, ("reddit", "u/Tarn", "own", "what do you keep when nobody asks?"), ("in_person", "the poet's sister", "own", "I read it twice"),
              ("reddit", "fenn", "summary", "fenn disagreed with all of it"), ("discord", "ode", "not_said", "it was fine"), ("other", "", "own", "who wrote this?"))
    seen = w.dig("exchanges")
    for line in ('Juniper brought words of reddit:Tarn, their exact words: "what do you keep when nobody asks?"\n  cite: carried:corr-1#1',
                 "words of in_person:the poet's sister, their exact words", 'reddit:fenn, a summary, not their exact words: "fenn disagreed with all of it"\n  cite: told_about:carried:corr-1#3',
                 "discord:ode, Juniper did not say whether", "brought words of unknown, their exact words"):
        assert line in seen, line
    assert "look at this thread" not in seen            # her own line is hers

    def open_by(cite, *more):
        return w.dig("open", "--kind", "human", *more, "--cite", cite, "--because", "the question stayed")

    for cite, why in (("carried:corr-1#1", "add --handle reddit:Tarn"), ("carried:corr-1#3", "a summary, not their exact words.*told_about:carried:corr-1#3"),
                      ("carried:corr-1#4", "did not say whether"), ("carried:corr-1#9", "no carried words"), ("carried:corr-1", "no carried words"),
                      ("exchange:corr-1", "Juniper said that.*an id of their own")):
        with pytest.raises(SomeoneError, match=why):
            open_by(cite)
    with pytest.raises(SomeoneError, match="reddit:Tarn said that"):        # somebody else's words
        open_by("carried:corr-1#1", "--handle", "reddit:fenn")
    assert not w.sql("SELECT 1 FROM orion_someone_event")

    open_by("carried:corr-1#1", "--handle", "reddit:Tarn")
    pid = w.last.person_id
    (cite,) = w.sql("SELECT cites FROM orion_someone_event")[0]["cites"]
    assert cite == {"kind": "carried", "ref": "carried_part:corr-1#1", "speaker": "reddit:Tarn"}
    assert w.person(pid)["opened_from"] == "carried_part:corr-1#1" and w.last.known_through is None
    w.dig("matters", "reddit:Tarn", "--because", "they asked what I keep", "--cite", "carried:corr-1#1")
    page = w.dig(pid)
    assert "What was carried to you from them?" in page and "(their exact words; cite carried:corr-1#1)" in page and "too few to know a usual gap (1 so far)" in page
    assert "fenn" not in page and "somebody else said that" not in page and "NOT READ" not in page
    with pytest.raises(SomeoneError, match="reddit:fenn|summary"):
        w.dig("still", pid, "--because", "x", "--cite", "carried:corr-1#3")
    with pytest.raises(SomeoneError, match="the poet's sister said that"):
        w.dig("still", pid, "--because", "x", "--cite", "carried:corr-1#2")

    # A name as Juniper typed it, with spaces and a quote mark, is a road too.
    open_by("carried:corr-1#2", "--handle", "in_person:the", "poet's", "sister")
    sister = w.last.person_id
    assert w.sql("SELECT source_ref FROM person_link WHERE person_id = :p", p=sister) == [{"source_ref": "in_person:the poet's sister"}]
    assert "I read it twice" in w.dig(sister)
    # A summary is Juniper's description of them.
    assert "known through: juniper" in open_by("told_about:carried:corr-1#3", "--handle", "reddit:fenn")
    fenn = w.dig(w.last.person_id)
    assert "told about them, not their own words: carried_part:corr-1#3" in w.dig(w.last.person_id) + w.dig("matters", w.last.person_id, "--because", "why", "--cite", "told_about:carried:corr-1#3") + w.dig(w.last.person_id)
    assert "a summary, not their exact words; cite told_about:carried:corr-1#3" in fenn and "no stored exchange with them" in fenn
    with pytest.raises(SomeoneError, match="not their exact words"):
        w.dig("asked", w.last.person_id, "--owes", "me", "--what", "question", "--words", "why", "--cite", "carried:corr-1#3")
    # Somebody Juniper could not name: theirs to judge, and no road comes of it.
    open_by("carried:corr-1#5")
    assert not w.sql("SELECT 1 FROM person_link WHERE person_id = :p", p=w.last.person_id)


def test_words_that_juniper_brought_join_nobody_in_their_name(w):
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy")
    pid = w.opened()
    w.brought(2, ("reddit", "mossy", "own", "I am tarn on discord too"))
    for who in ("themself", "juniper"):
        with pytest.raises(SomeoneError, match="on her word"):
            w.dig("same", pid, "--handle", "discord:tarn", "--said-by", who, "--cite", "carried:corr-2#1", "--because", "they said")
    w.dig("same", pid, "--handle", "discord:tarn", "--cite", "carried:corr-2#1", "--because", "I read it so")
    assert {r["source_ref"] for r in w.sql("SELECT source_ref FROM person_link WHERE person_id = :p", p=pid)} == {"reddit:mossy", "discord:tarn"}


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
                      ("sighting:b9", "no camera record"), ("carried:p1", "no carried words"), ("rumor:1", "not a kind")):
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
    # a is somebody the cameras know now, so a stranger's own word is not enough: it has to come by a road that is theirs already.
    assert "NOT DONE" in w.dig("same", b, a, "--cite", "exchange:corr-2", "--because", "they said so", "--said-by", "themself")
    assert "NOT DONE" not in w.dig("same", b, a, "--cite", "exchange:corr-1", "--because", "they said so", "--said-by", "themself")
    assert w.person(b)["merged_into"] == "person-cam"
    assert "road: handle reddit:mossy" in w.dig("person-cam") and "road: handle discord:moss" in w.dig("person-cam")
    w.dig("apart", a, "person-cam", "--cite", "exchange:corr-1", "--because", "they are not")
    assert w.person(a)["merged_into"] is None and w.person(b)["merged_into"] == a  # b came by a
    with pytest.raises(SomeoneError, match="always wins"):
        w.dig("same", a, "person-cam", "--cite", "told_about:chat:corr-3", "--because", "again", "--said-by", "juniper")


def standing(w, pid):
    from orion.dig.someone import read_events, read_people
    from orion.someone.someone import fold

    return fold(read_events(w), read_people(w)).get(read_people(w).kept(pid))


def three(w):
    for n, handle in enumerate(("reddit:a", "discord:b", "town:c"), 1):
        w.chat(n, handle, at=T - n * H)
    return w.opened(1, "reddit:a"), w.opened(2, "discord:b"), w.opened(3, "town:c")


def test_two_that_were_one_by_mistake_have_nothing_of_each_other_afterwards(w):
    """Review of PR #6116, 1: every act, road and name is stored on the one Orion named."""
    a, b, _ = three(w)
    w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "same words")
    w.chat(9, "unknown")
    w.dig("matters", b, "--because", "about", "B", "--cite", "exchange:corr-9")
    w.dig("same", b, "--handle", "discord:bb", "--cite", "exchange:corr-9", "--because", "x")
    w.dig("same", "discord:b", "--name", "Bee", "--cite", "exchange:corr-9", "--because", "x")   # named by a road of B's
    w.dig("asked", b, "--owes", "them", "--what", "question", "--words", "which boat?", "--cite", "exchange:corr-9")
    q = w.last.event_id
    w.dig("answered", q, "--cite", "exchange:corr-9")
    assert w.last.person_id == b and standing(w, a).matters and "Bee" in w.dig(a)                 # one person while they are one
    w.dig("asked", a, "--owes", "them", "--what", "question", "--words", "said of the one kept", "--cite", "exchange:corr-9")
    out = w.dig("apart", a, b, "--cite", "exchange:corr-1", "--because", "two after all")
    assert "said of the one kept" in out and "which boat?" not in out and "about B" not in out    # only what Orion said of the kept id is in doubt
    assert (w.person(a)["said_name"], w.person(b)["said_name"]) == (None, "Bee")
    assert {r["source_ref"]: r["person_id"] for r in w.sql("SELECT * FROM person_link WHERE revoked_at IS NULL AND source_kind = 'handle'")} == {
        "reddit:a": a, "discord:b": b, "discord:bb": b, "town:c": _}
    assert not standing(w, a).matters and standing(w, b).because == "about B"
    assert [x.words for x in standing(w, a).asked] == ["said of the one kept"] and [x.closed_by is None for x in standing(w, b).asked] == [False]


def test_what_was_said_of_the_one_kept_can_go_over_to_the_other(w):
    a, b, _ = three(w)
    w.dig("same", a, "--name", "Ash", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "same words")
    w.dig("same", a, "--name", "Bee", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("same", a, "--handle", "discord:bb", "--cite", "exchange:corr-1", "--because", "x")
    out = w.dig("apart", b, a, "--cite", "exchange:corr-1", "--because", "two")
    assert "the name Bee" in out and "handle discord:bb" in out and "Ash" not in out
    w.dig("apart", a, "--name", "Bee", "--cite", "exchange:corr-1", "--because", "it was the other's")
    w.dig("apart", a, "--handle", "discord:bb", "--cite", "exchange:corr-1", "--because", "it was the other's")
    assert "NOT DONE" not in w.dig("same", b, "--handle", "discord:bb", "--cite", "exchange:corr-2", "--because", "theirs")
    w.dig("same", b, "--name", "Bee", "--cite", "exchange:corr-2", "--because", "theirs")
    assert (w.person(a)["said_name"], w.person(b)["said_name"]) == ("Ash", "Bee") and "road: handle discord:bb" in w.dig(b)


def test_nobody_stays_joined_to_somebody_orion_never_said_they_were(w):
    """Review of PR #6116, 2."""
    a, b, c = three(w)
    w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "x")
    w.dig("same", c, b, "--cite", "exchange:corr-3", "--because", "x")
    assert {w.person(i)["merged_into"] for i in (b, c)} == {a}
    out = w.dig("apart", b, c, "--cite", "exchange:corr-3", "--because", "x")
    assert [w.person(i)["merged_into"] for i in (a, b, c)] == [None, a, None]
    # Still joined through a third: one of the two ties is wrong and nobody can say which, so both go, and Orion hears it.
    w.chat(4, "town:d")
    d = w.opened(4, "town:d")
    w.dig("same", c, d, "--cite", "exchange:corr-3", "--because", "x")
    w.chat(5, "town:e")
    e = w.opened(5, "town:e")
    w.dig("same", d, e, "--cite", "exchange:corr-4", "--because", "x")
    out = w.dig("apart", c, e, "--cite", "exchange:corr-3", "--because", "x")
    assert d in out and [w.person(i)["merged_into"] for i in (c, d, e)] == [None, None, None]


def test_a_road_one_was_said_not_to_have_keeps_the_two_apart(w):
    """Review of PR #6116, 3: in dig, and in the writer when dig read too early."""
    from orion.dig.someone import SomeoneError
    from orion.schemas.orion_someone import OrionSomeoneEventV1

    a, b, _ = three(w)
    w.dig("same", a, "--handle", "discord:hh", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("apart", a, "--handle", "discord:hh", "--cite", "exchange:corr-1", "--because", "not theirs")
    w.chat(7, "discord:hh")
    h = w.opened(7, "discord:hh")
    for pair in ((a, h), (h, a)):
        with pytest.raises(SomeoneError, match="always wins"):
            w.dig("same", *pair, "--cite", "exchange:corr-1", "--because", "x")
        w.publish(OrionSomeoneEventV1(person_id=pair[0], other_person_id=pair[1], action="same", because="x", said_by="orion", at=T, turn_corr="t",
                                      cites=[{"kind": "exchange", "ref": "chat_history_log:row-1"}]))
        assert "always wins" in w.sql("SELECT refused FROM orion_someone_event WHERE event_id = :e", e=w.last.event_id)[0]["refused"]
    assert w.person(h)["merged_into"] is None
    w.dig("same", b, h, "--cite", "exchange:corr-2", "--because", "x")
    with pytest.raises(SomeoneError, match="always wins"):
        w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "x")


def test_a_stranger_can_not_say_that_they_are_somebody_the_cameras_know(w):
    """Review of PR #6116, 5."""
    w.chat(1, "reddit:aa", "I am Wren Alder")
    w.chat(2, "juniper", "yes, reddit:aa is Wren", basis="login")
    a = w.opened(1, "reddit:aa")
    for args in ((a, "person-cam", "--said-by", "themself"), ("person-cam", a, "--said-by", "themself"), ("person-cam", a)):
        assert "NOT DONE" in w.dig("same", *args, "--cite", "exchange:corr-1", "--because", "they say so")
    w.chat(3, "discord:new", "I am Wren")
    for by in ((), ("--said-by", "themself")):
        assert "NOT DONE" in w.dig("same", "person-cam", "--handle", "discord:new", "--cite", "exchange:corr-3", "--because", "they say so", *by)
    assert w.person(a)["merged_into"] is None and len(w.sql("SELECT 1 FROM person_link WHERE person_id = 'person-cam'")) == 1
    assert "NOT DONE" not in w.dig("same", "person-cam", a, "--cite", "told_about:chat:corr-2", "--because", "she says so", "--said-by", "juniper")
    # From a road that is theirs by her word, they can say it themself.
    assert "NOT DONE" not in w.dig("same", "person-cam", "--handle", "discord:new", "--cite", "exchange:corr-1", "--because", "x", "--said-by", "themself")


@pytest.mark.parametrize("road", ["unknown", "juniper", "orion", "several", "Unknown"])
def test_a_word_for_everybody_is_no_road(w, road):
    """Review of PR #6116, 6."""
    from orion.dig.someone import SomeoneError

    w.chat(1, "unknown")
    with pytest.raises(SomeoneError, match="no road to one person"):
        w.dig("open", "--kind", "human", "--login", road, "--cite", "exchange:corr-1", "--because", "x")


def test_what_juniper_joined_on_record_comes_apart_and_what_she_said_goes_back(w):
    """Review of PR #6116, 7: Orion's word stands, and nothing of hers is lost."""
    w.sql("INSERT INTO person (person_id, display_name, merged_into) VALUES ('person-b', 'Bram', 'person-cam'), ('person-old', 'Old', 'person-cam')")
    w.sql("INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by, moved_facts) VALUES ('j1', 'person-b', 'person-cam', true, 'juniper', '{f1}')")
    w.sql("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice) VALUES ('f1', 'person-cam', 'age', 'ten', 'hub_edit'), "
          "('f2', 'person-cam', 'age', 'forty', 'hub_edit')")
    w.chat(1, "juniper", "two people", basis="login")
    for other in ("person-b", "person-old"):
        w.dig("apart", other, "person-cam", "--cite", "told_about:chat:corr-1", "--because", "different voices")
    assert w.person("person-b")["merged_into"] is None and w.person("person-old")["merged_into"] is None
    assert {r["fact_id"]: r["person_id"] for r in w.sql("SELECT * FROM person_fact")} == {"f1": "person-b", "f2": "person-cam"}
    assert w.sql("SELECT person_id, said_by FROM person_join WHERE join_id <> 'j1'") == [{"person_id": "person-old", "said_by": "on_record"}]


def test_when_juniper_took_two_apart_orion_can_not_join_them(w):
    a, b, _ = three(w)
    w.sql("INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by) VALUES ('j1', :a, :b, false, 'juniper')", a=a, b=b)
    assert "Juniper said" in w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "x") and w.person(b)["merged_into"] is None


@pytest.mark.parametrize("seed", range(12))
def test_in_any_order_two_are_two_and_nothing_of_one_stands_on_the_other(w, seed):
    """Random open, same, apart, roads, names and matters, named by id or by a road. After every act: "apart" holds, everybody joined was
    joined by words that stand, and each act, road and name is on the one Orion named."""
    import random

    from orion.dig.someone import SomeoneError, read_people

    rnd = random.Random(seed)
    w.chat(0, "unknown")
    handles = [f"town:h{i}" for i in range(5)]
    for i, h in enumerate(handles):
        w.chat(f"h{i}", h)
    who, names, roads, same, two, no_road, said, spoke, open_ = [], {}, {}, set(), set(), set(), {}, {}, {}

    def name(pid):
        mine = [r for r, p in roads.items() if p == pid]
        return rnd.choice([pid, *mine])

    done, wrong = 0, set()
    for step in range(60):
        act = rnd.choice(["same", "same", "same", "apart", "apart", "road", "road", "no-road", "name", "matters", "asked", "asked", "answered", "answered"]) if len(who) > 2 else "open"
        if act == "open" or (act == "road" and rnd.random() < 0.15):
            h = f"reddit:p{step}"
            w.chat(f"p{step}", h)
            who.append(w.opened(f"p{step}", h))
            roads[h] = who[-1]
            said[w.last.event_id] = who[-1]
            spoke[w.last.event_id] = h
            continue
        a, b = rnd.sample(who, 2)
        h = rnd.choice(handles)
        # What Orion says of a rests on a row that a, or whoever a is joined to now, spoke by one of their roads.
        now = read_people(w)
        by = rnd.choice(sorted(r for r, p in roads.items() if now.kept(p) == now.kept(a)) or [None])
        q = rnd.choice(sorted(open_) or [None])
        if act in ("matters", "asked", "answered"):
            if act == "answered":
                a = said.get(q) or a
                by = rnd.choice(sorted(r for r, p in roads.items() if now.kept(p) == now.kept(a)) or [None])
            if by is None or (act == "answered" and q is None):
                continue
        cite = f"exchange:corr-{by.removeprefix('reddit:').removeprefix('town:')}" if act in ("matters", "asked", "answered") else "exchange:corr-0"
        args = {"same": ("same", name(a), name(b)), "apart": ("apart", name(a), name(b)), "road": ("same", name(a), "--handle", h),
                "no-road": ("apart", name(a), "--handle", h), "name": ("same", name(a), "--name", f"N{step}"), "matters": ("matters", name(a)),
                "asked": ("asked", name(a), "--owes", "them", "--what", rnd.choice(["question", "correction"]), "--words", f"q{step}"),
                "answered": ("answered", q)}[act]
        try:
            out = w.dig(*args, "--cite", cite, "--because", "x")
        except SomeoneError:
            out = "NOT DONE"
        if "NOT DONE" not in out:
            done += 1
            assert w.last.person_id == a and w.last.other_person_id in (None, b)
            said[w.last.event_id] = a
            if act in ("matters", "asked", "answered"):
                spoke[w.last.event_id] = by
            if act == "asked":
                open_[w.last.event_id] = []
            elif act == "answered":
                open_[q].append(w.last.event_id)
            if act == "same":
                same.add(frozenset((a, b)))
            elif act == "apart":
                same.discard(frozenset((a, b)))
                two.add(frozenset((a, b)))
            elif act == "road":
                roads[h] = a
            elif act == "no-road":
                roads.pop(h, None)     # also said of a road that nobody has yet
                no_road.add((a, h))
            elif act == "name":
                names[a] = f"N{step}"
        people = read_people(w)
        assert all(people.kept(x) != people.kept(y) for x, y in map(tuple, two)), "two are two"
        assert not any(h in people.speakers(p) for p, h in no_road), "a road that is not theirs"
        assert {r["source_ref"]: r["person_id"] for r in people.roads} == roads
        assert {p: people.rows[p]["said_name"] for p in who if people.rows[p]["said_name"]} == names
        def another(e):  # who said the row that act rests on is somebody else now, or came by a road that is not theirs
            at = people.who(spoke[e])
            return at != people.kept(said[e]) if at else any(h == spoke[e] and people.kept(p) == people.kept(said[e]) for p, h in no_road)

        for q, answers in open_.items():  # settled only by words that are still theirs
            asked = next(x for x in standing(w, said[q]).asked if x.event_id == q)
            assert (asked.closed_by is not None) == any(not another(e) for e in answers), "an answer that another gave"
        if act in ("apart", "no-road") and "NOT DONE" not in out:   # each act on another's words is named when it comes to that
            assert all(f"[{e}] rests on" in out for e in set(filter(another, spoke)) - wrong)
        wrong = set(filter(another, spoke))
        for p in who:  # everybody in a group is reached by standing ties, and what is read of one is only what was said of the group
            reach, todo = {p}, [p]
            while todo:
                at = todo.pop()
                new = {next(iter(t - {at})) for t in same if at in t} - reach
                reach |= new
                todo += new
            assert people.ids(p) <= reach
            s = standing(w, p)
            assert all(said[e["event_id"]] in people.ids(p) for e in s.events)
    assert done > 8


def test_juniper_is_always_the_one_kept(w):
    """An older camera name may be hers. Her row has her role, and what only she may have on record."""
    from orion.dig.someone import read_people
    from orion.memory.events.source import PEOPLE_SQL, people_from_rows

    w.sql("INSERT INTO person (person_id, display_name, role, created_at) VALUES ('person-old', 'June', 'other', '2025-01-01'), ('person-older', 'J', 'other', '2024-01-01')")
    w.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('l9', 'person-old', 'vision_individual', 'ind-9', 'camera_name')")
    w.sql("INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by, at) VALUES ('j', 'person-older', 'person-old', true, 'juniper', '2026-02-01')")
    w.sql("UPDATE person SET merged_into = 'person-old' WHERE person_id = 'person-older'")
    w.chat(1, "juniper", "June is me", basis="login")
    for a, b in (("juniper", "person-old"), ("person-old", "juniper")):
        assert "NOT DONE" not in w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "June is me", "--said-by", "juniper")
        assert [w.person(p)["merged_into"] for p in ("referent-j", "person-old", "person-older")] == [None, "referent-j", "referent-j"]
        assert read_people(w).who("juniper") == "referent-j" and read_people(w).role("person-old") == "interlocutor"
        assert [p.role for p in people_from_rows(w.sql(PEOPLE_SQL))].count("juniper") == 1
        w.sql("DELETE FROM orion_someone_event; UPDATE person SET merged_into = NULL WHERE person_id = 'person-old'; "
              "UPDATE person SET merged_into = 'person-old' WHERE person_id = 'person-older'")


def test_taking_two_apart_leaves_the_name_juniper_kept(w):
    """She joined an older name to a newer one. Orion joined and parted a third, older than both."""
    w.sql("INSERT INTO person (person_id, display_name, created_at) VALUES ('p-new', 'Fern Holt', '2026-01-03'), ('p-mid', 'Fern', '2026-01-02'), ('p-first', 'Fernie', '2025-01-01')")
    w.sql("INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by, at) VALUES ('j', 'p-mid', 'p-new', true, 'juniper', '2026-02-01')")
    w.sql("UPDATE person SET merged_into = 'p-new' WHERE person_id = 'p-mid'")
    w.chat(1, "unknown", "x")
    kept = lambda: [w.person(p)["merged_into"] for p in ("p-new", "p-mid", "p-first")]  # noqa: E731
    w.dig("same", "p-mid", "p-first", "--cite", "exchange:corr-1", "--because", "x")
    assert kept() == [None, "p-new", "p-new"]
    w.dig("apart", "p-mid", "p-first", "--cite", "exchange:corr-1", "--because", "x")
    assert kept() == [None, "p-new", None]


def test_after_apart_orion_hears_what_rests_on_the_others_words(w):
    a, b, _ = three(w)
    w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "same words")
    w.dig("matters", b, "--because", "the boat", "--cite", "exchange:corr-1")                       # a's words
    w.dig("asked", b, "--owes", "me", "--what", "correction", "--words", "it was not you", "--cite", "exchange:corr-2")
    c = w.last.event_id
    w.dig("asked", b, "--owes", "them", "--what", "question", "--words", "which one?", "--cite", "exchange:corr-2")
    q = w.last.event_id
    w.dig("answered", c, "--cite", "exchange:corr-1")
    w.dig("answered", q, "--cite", "exchange:corr-1", "exchange:corr-2")
    assert not standing(w, b).open
    out = w.dig("apart", a, b, "--cite", "exchange:corr-1", "--because", "two after all")
    assert f'matters of {b}: "the boat"' in out and "chat_history_log:row-1, which somebody with no name (" + a in out
    assert 'So "it was not you" is open again' in out and 'So "which one?"' not in out
    s = standing(w, b)
    assert s.matters and [x.event_id for x in s.open] == [c] and "somebody else said that: reddit:a" in w.dig(b)
    assert "is settled" in w.dig("answered", c, "--cite", "exchange:corr-2") and not standing(w, b).open


def test_a_road_that_nobody_has_yet_can_be_said_not_to_be_theirs(w):
    from orion.dig.someone import SomeoneError

    a, b, _ = three(w)
    w.dig("apart", a, "--handle", "town:x", "--cite", "exchange:corr-1", "--because", "they said that is another")
    assert w.sql("SELECT refused FROM orion_someone_event WHERE event_id = :e", e=w.last.event_id) == [{"refused": None}]
    with pytest.raises(SomeoneError, match="always wins"):
        w.dig("same", a, "--handle", "town:x", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("same", b, "--handle", "town:x", "--cite", "exchange:corr-2", "--because", "x")
    with pytest.raises(SomeoneError, match="always wins"):                                          # so the two are two
        w.dig("same", a, b, "--cite", "exchange:corr-1", "--because", "x")
    with pytest.raises(SomeoneError, match="leads to somebody with no name"):
        w.dig("apart", a, "--handle", "discord:b", "--cite", "exchange:corr-1", "--because", "x")
    # Taken back by its string, whatever kind of road it was joined as.
    w.dig("apart", b, "--login", "town:x", "--cite", "exchange:corr-2", "--because", "x")
    assert not w.sql("SELECT 1 FROM person_link WHERE source_ref = 'town:x' AND revoked_at IS NULL")


def test_a_name_taken_back_stays_out_of_public_text_and_an_ais_name_is_no_private_name(w):
    from orion.memory.mesh_edge import PERSON_NAMES_SQL, TOLD_NAMES_MAY_SQL, _told_names
    from orion.privacy.public_text import holds_name, name_hashes

    class Cur:
        def execute(self, sql):
            self.rows = w.sql(sql)

        def fetchall(self):
            return self.rows

    def held(text):
        return holds_name(text, set(), name_hashes([*(r["text"] or "" for r in w.sql(PERSON_NAMES_SQL)), *_told_names(Cur())]))

    a, _, _ = three(w)
    w.dig("same", a, "--name", "Tamsin Quill", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("same", a, "--name", "Ottoline", "--cite", "exchange:corr-1", "--because", "x")
    w.dig("apart", a, "--name", "Ottoline", "--cite", "exchange:corr-1", "--because", "a joke")
    w.dig("same", a, "--name", "Perpetua", "--cite", "exchange:corr-1", "--because", "x")
    assert w.person(a)["kind"] == "ai" and not held("Tamsin wrote") and not held("Perpetua wrote")
    w.sql("UPDATE person SET kind = 'not_known' WHERE person_id = :p", p=a)
    assert held("Tamsin wrote") and held("Ottoline wrote") and held("Perpetua wrote")
    w.sql("DROP TABLE orion_someone_event")
    assert w.sql(TOLD_NAMES_MAY_SQL) == [{"there": False, "may": False}] and held("Perpetua wrote") and not held("Tamsin wrote")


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
    w.sql("UPDATE person SET kind = 'human' WHERE person_id = :p", p=pid)
    names = name_hashes(r["text"] for r in w.sql(PERSON_NAMES_SQL) if r["text"])
    assert holds_name("Tamsin wrote back", set(), names) and holds_name("Wren wrote back", set(), names)
    assert pid not in {r["person_id"] for r in w.sql(PEOPLE_SQL)}
    w.sql("DROP TABLE orion_someone_event; ALTER TABLE person DROP COLUMN said_name")  # a database from before the migration
    assert holds_name("Wren wrote back", set(), name_hashes(r["text"] for r in w.sql(PERSON_NAMES_SQL) if r["text"]))


def sql_of(path, name):
    """One SQL constant of another service, read without importing it (every service has a package called app)."""
    import ast

    tree = ast.parse((SQL.parent / path).read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == name)


def test_somebody_orion_opened_is_found_in_what_they_remember_and_by_no_camera(w):
    from orion.memory.episode.name_aliases import _PERSON_NAMES_SQL
    from orion.memory.events.source import PEOPLE_SQL as REMEMBERED_SQL, people_from_rows
    from orion.vision.belief_gate import PEOPLE_SQL as CAMERA_SQL

    known = sql_of("orion-recall/app/lived_entities.py", "PERSON_NAMES_SQL")
    w.chat(1, "reddit:mossy", "call me Tamsin Quill")
    w.chat(2, "reddit:fern", "no name")
    named, nameless = w.opened(1, "reddit:mossy", "--name", "Tamsin Quill"), w.opened(2, "reddit:fern")
    assert sorted(r["display_name"] for r in w.sql(known)) == ["Juniper", "Orion", "Tamsin Quill", "Wren Alder"]
    row, = w.sql("SELECT " + _PERSON_NAMES_SQL)
    assert (set(row["person_names"]), row["told_names"]) == ({"Juniper", "Orion", "Wren Alder"}, ["Tamsin Quill"])
    people = {p.ref: p.name for p in people_from_rows(w.sql(REMEMBERED_SQL))}
    assert people[f"referent:{named}"] == "Tamsin Quill" and f"referent:{nameless}" not in people
    assert not {named, nameless} & {r["person_id"] for r in w.sql(CAMERA_SQL)}
    # The one kept has no name, and the one joined to them has: they are found by it.
    w.dig("same", nameless, named, "--cite", "exchange:corr-2", "--because", "their words")
    one, = {w.person(p)["merged_into"] for p in (named, nameless)} - {None}
    assert {p.ref: p.name for p in people_from_rows(w.sql(REMEMBERED_SQL))}[f"referent:{one}"] == "Tamsin Quill"
    # A name that turned out to be Juniper's is hers, and never somebody a chat is about.
    w.sql("UPDATE person SET merged_into = 'referent-j' WHERE person_id = :p", p=named)
    assert {r["role"] for r in w.sql(known) if r["display_name"] == "Tamsin Quill"} == {"interlocutor"}
    w.sql("DROP TABLE orion_someone_event; ALTER TABLE person DROP COLUMN said_name")  # a database from before the migration
    assert len(w.sql(known)) == len(w.sql(REMEMBERED_SQL)) - 2 == len(w.sql("SELECT " + _PERSON_NAMES_SQL)[0]["person_names"]) == 3


def test_one_road_leads_to_one_person_also_when_two_claims_come_at_once(w):
    from concurrent.futures import ThreadPoolExecutor

    from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
    from orion.schemas.orion_someone import OrionSomeoneEventV1

    def claim(n, kind="handle", ref="reddit:mossy"):
        return OrionSomeoneEventV1(person_id=f"person-{n}", action="open", because="b", cites=[{"kind": "exchange", "ref": "chat_history_log:row-1"}], at=T,
                                   turn_corr="t", person_kind="human", road_kind=kind, road_ref=ref)

    w.chat(1, "reddit:mossy")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(w.publish, [claim(n) for n in range(6)]))
    (road,) = w.sql("SELECT person_id FROM person_link WHERE source_ref = 'reddit:mossy' AND revoked_at IS NULL")
    first, = w.sql("SELECT person_id FROM orion_someone_event WHERE refused IS NULL")
    assert road == first and len(w.sql("SELECT 1 FROM orion_someone_event WHERE refused LIKE 'that road leads to%'")) == 5
    # The same string as another kind of road is the same road: a reader looks a speaker up by the string alone.
    w.publish(claim("late", "login"))
    assert len(w.sql("SELECT 1 FROM person_link WHERE source_ref = 'reddit:mossy'")) == 1
    # The table refuses a second of one kind by itself. Of another kind, put in by hand, the first claim still stands at every read.
    with pytest.raises(Exception, match="person_link_active_source_idx"):
        w.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('x', 'person-cam', 'handle', 'reddit:mossy', 'x')")
    w.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('0', 'person-cam', 'login', 'reddit:mossy', 'x')")
    assert People(w.sql(PERSONS_SQL), w.sql(ROADS_SQL)).who("reddit:mossy") == road["person_id"]


def test_what_public_text_does_with_a_name_somebody_told_orion(w):
    """A write that names them is held whole (the hook on gh, the push check); copies that Hub posts have only the name taken out. A handle
    that is not written as a name goes through: it is public already."""
    from orion.memory.mesh_edge import PERSON_NAMES_SQL
    from orion.privacy.public_text import LEFT_OUT, leave_names_out, lines_with_names, name_hashes

    w.chat(1, "reddit:mossy", "call me Tamsin Quill")
    pid = w.opened(1, "reddit:mossy", "--name", "Tamsin Quill")
    w.sql("UPDATE person SET kind = 'human' WHERE person_id = :p", p=pid)
    names = name_hashes(r["text"] for r in w.sql(PERSON_NAMES_SQL) if r["text"])
    text = "To reddit:mossy\nTamsin, I kept your question."
    assert lines_with_names(text, set(), names) == [2]
    assert leave_names_out(text, set(), names) == (f"To reddit:mossy\n{LEFT_OUT}, I kept your question.", 1)
    # A handle that holds the name, with capitals: the loader reads it from the road, so it stands, until the road is taken back.
    from orion.memory.mesh_edge import _handles
    from orion.privacy.public_text import handle_marks

    class Cur:
        def execute(self, sql):
            self.rows = w.sql(sql)

        def fetchall(self):
            return self.rows

    w.chat(2, "reddit:mossy", "I am TamsinQuill on bluesky too")
    w.dig("same", pid, "--handle", "bluesky:TamsinQuill", "--cite", "exchange:corr-2", "--because", "their words")
    known = names | handle_marks(_handles(Cur()))
    assert lines_with_names("To bluesky:TamsinQuill\nTo Tamsin", set(), names) == [1, 2] and lines_with_names("To bluesky:TamsinQuill\nTo Tamsin", set(), known) == [2]
    assert "is refused" in w.dig(pid) and "may stand there, whole: " in w.dig(pid)
    w.dig("apart", pid, "--handle", "bluesky:TamsinQuill", "--cite", "exchange:corr-2", "--because", "a joke")
    assert lines_with_names("To bluesky:TamsinQuill", set(), names | handle_marks(_handles(Cur()))) == [1]


def test_orions_own_login_can_read_all_of_it_with_the_grant_and_says_so_without(w):
    """The real grant file, for a role that owns nothing."""
    from orion.dig.someone import SomeoneError

    w.chat(1, "reddit:mossy")
    pid = w.opened()
    role = "someone_reader_" + uuid4().hex[:8]
    grant = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql").read_text()
    grant = grant[grant.index("GRANT SELECT"):grant.index("COMMIT;")].replace("public.", "").replace("orion_readonly", role)
    with w.engine.begin() as c:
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
        from orion.memory.mesh_edge import TOLD_NAMES_MAY_SQL, TOLD_NAMES_SQL
        may = lambda: json.loads(as_orion(f"SELECT row_to_json(t) FROM ({TOLD_NAMES_MAY_SQL}) t", ())[0])  # noqa: E731
        assert may() == {"there": True, "may": False}      # the names check asks first, so a login without the grant is not refused
        with w.engine.begin() as c:
            c.exec_driver_sql(grant)
        assert may() == {"there": True, "may": True} and as_orion(TOLD_NAMES_SQL, ())[1] == 0
        page = run_someone([pid], orion, now=T)[2]
        assert "reddit:mossy" in page and "NOT READ" not in page
    finally:
        with w.engine.begin() as c:
            c.exec_driver_sql(f"DROP OWNED BY {role}; DROP ROLE {role}")


def test_the_rollback_leaves_who_was_there_before(w):
    w.chat(1, "reddit:mossy")
    w.opened()
    with w.engine.begin() as c:
        c.exec_driver_sql((SQL / "manual_migration_orion_someone_v1_rollback.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", ""))
    assert {r["person_id"] for r in w.sql("SELECT * FROM person")} == {"referent-j", "referent-o", "person-cam"}
