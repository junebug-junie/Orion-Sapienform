"""name_told, name_correction and who_told on real Postgres: the live tables' own columns, the real queries, the real store.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT, SERVICE = Path(__file__).resolve().parents[3], Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE), str(SERVICE / "tests"), str(SERVICE / "evals")]
DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

TZ = "America/Denver"
T0 = datetime(2027, 2, 20, 18, tzinfo=timezone.utc)      # 11 am for Juniper
MIN, HOUR = timedelta(minutes=1), timedelta(hours=1)
KINDS = ["name_told", "name_correction", "who_told"]
# The live columns (psql \d, 2026-12-25).
TURNS_DDL = """
CREATE TABLE cockpit_turn_sighting (correlation_id varchar NOT NULL, seq integer NOT NULL, ts timestamp NOT NULL, stage varchar NOT NULL,
  visor_line varchar NOT NULL DEFAULT '', status varchar NOT NULL DEFAULT 'ok', summary jsonb NOT NULL DEFAULT '{}', raw jsonb NOT NULL,
  producer varchar NOT NULL DEFAULT 'hub', created_at timestamp NOT NULL DEFAULT now(), PRIMARY KEY (correlation_id, seq));
CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id varchar PRIMARY KEY, created_at timestamp NOT NULL, updated_at timestamp NOT NULL DEFAULT now(),
  run_artifact jsonb, workflow text, chat_correlation_id text);
"""
BELIEF_DDL = (REPO_ROOT / "services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql").read_text()
WHO_DDL = (REPO_ROOT / "services/orion-sql-db/manual_migration_sitting_pictures_v1.sql").read_text()


class World:
    """One database, the real reader and store, and the steps the chronicle takes with them."""

    def __init__(self, conn, pool):
        from app.temporal_self_chronicle import ChronicleConfig, Chronicler
        from app.temporal_self_sources import SourceReader
        from app.temporal_self_store import ChronicleStore
        from orion.temporal_self import ReducerConfig

        self.conn, self.reader, self.at = conn, SourceReader(pool, TZ), T0
        self.chronicle = Chronicler(store=ChronicleStore(pool), reader=self.reader, now=lambda: self.at,
                                    cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=0))

    async def run(self, until):
        while self.at < until:
            self.at += 10 * MIN
            assert (await self.chronicle.step())["error"] is None

    async def rows(self):
        return await (await self.conn.execute(
            "SELECT event_id, label, occurred_at, correlation_id, related_refs, verdict, payload_json AS p FROM temporal_self_event"
            " WHERE source_kind = ANY(%s) ORDER BY ingested_at, event_id", (KINDS,))).fetchall()

    async def belief(self, name="Zelda", *, visit="v1", shadow=False, started=T0 - 20 * MIN):
        await self.conn.execute(
            "INSERT INTO vision_visit_belief (belief_id, visit_id, visit_kind, stream_id, answer_kind, person_label, top_clue, model_version,"
            " shadow, started_at, ended_at, decided_at) VALUES (%s, %s, 'story', 'walkway', 'known', %s, 'face', 'm', %s, %s, %s, now())"
            " ON CONFLICT (belief_id) DO UPDATE SET shadow = EXCLUDED.shadow",
            ("b-" + visit, visit, name, shadow, started, started + 5 * MIN))
        return {"belief_id": "b-" + visit, "visit_id": visit, "visit_kind": "story", "person_label": name, "stream_id": "walkway", "top_clue": "face",
                "last_seen_at": (started + 5 * MIN).isoformat()}

    async def turn(self, corr, at, told=(), *, steps=3, served="qwen", resumed=None, trace=True, text=None, may_resume=False):
        """What Hub and the governor store of one turn. ``text``: the brief, when it is not the one that says every name. ``served``: the
        model that replied, None when none did. ``resumed``: the session record's reason, on a durable run. ``may_resume``: Hub sent a resume key."""
        naive = at.replace(tzinfo=None)
        raw = {"compact_text": text if text is not None else "Names: " + "; ".join(t["person_label"] for t in told),
               "diagnostics": {"provider_status": {}, "face_names_told": list(told)}}
        for seq, stage, body in ((0, "ingress", {"may_resume": True} if may_resume else {}), (2, "situation", raw)):
            await self.conn.execute("INSERT INTO cockpit_turn_sighting (correlation_id, seq, ts, stage, raw) VALUES (%s, %s, %s, %s, %s::jsonb)",
                                    (corr, seq, naive, stage, json.dumps(body)))
        if trace:
            await self.conn.execute("INSERT INTO harness_turn_trace (correlation_id, created_at, run_artifact) VALUES (%s, %s, %s::jsonb)",
                                    (corr, naive + 2 * MIN, json.dumps({"step_count": steps, "fcc_served_model": served,
                                                               "session_continuation": resumed and {"resume_key": "r:1", "reason": resumed}})))

    async def correct(self, cid, at, said="Zelda", true=None, *, was_told=True, seen=T0 - 20 * MIN):
        await self.conn.execute(
            "INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at)"
            " VALUES (%s, %s, 'walkway', %s, %s, %s, %s, %s)", (cid, "k-" + cid, said, true, was_told, seen, at))

    async def take_back(self, cid, at):
        await self.conn.execute("UPDATE vision_name_correction SET withdrawn_at = %s WHERE correction_id = %s", (at, cid))

    async def say_who(self, tid, at, answer="named", names=("Kit Marlow",), *, other=False, stream="doorbell", card="card"):
        """What orion-hub writes for one answer on a "Who is this?" card (services/orion-hub/scripts/sitting_routes.py)."""
        await self.conn.execute(
            "INSERT INTO vision_who_told (told_id, card_id, belief_id, stream_id, seen_at, answer, names, other_people, told_at)"
            " VALUES (%s, %s, 'b-v1', %s, %s, %s, %s, %s, %s)", (tid, card, stream, T0 - 20 * MIN, answer, list(names), other, at))

    async def take_back_who(self, tid, at):
        await self.conn.execute("UPDATE vision_who_told SET withdrawn_at = %s WHERE told_id = %s", (at, tid))


def in_world(scenario, *, beliefs=True, turns=True, who=True):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import temporal_self_fixture_db as fdb

    async def go():
        schema = "name_moments_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as admin:
            await admin.execute(f'CREATE SCHEMA "{schema}"')
            try:
                async with AsyncConnectionPool(DSN, min_size=1, max_size=3, open=False, kwargs={
                        "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path={schema}"}) as pool:
                    async with pool.connection() as conn:
                        await fdb.create_schema(conn)
                        if beliefs:
                            await conn.execute(BELIEF_DDL, prepare=False)
                        if turns:
                            await conn.execute(TURNS_DDL, prepare=False)
                        if who:
                            await conn.execute(WHO_DDL, prepare=False)
                        await scenario(World(conn, pool))
            finally:
                await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(go())


def test_a_name_a_turn_carried_is_one_moment_however_many_turns():
    async def scenario(w):
        told = await w.belief()
        await w.turn("turn-1", T0 + 5 * MIN, [told])
        await w.turn("turn-2", T0 + 9 * MIN, [told])
        await w.turn("turn-3", T0 + 40 * MIN, [told])
        await w.run(T0 + 2 * HOUR)
        (row,) = await w.rows()
        assert row["label"] == "Orion was told a name: Zelda on the walkway, last seen 10:45 am on February 20 (from the face)"
        assert (row["correlation_id"], row["occurred_at"], row["verdict"]) == ("turn-1", T0 + 5 * MIN, None)
        assert row["related_refs"] == ["vision_visit_belief:b-v1"]
        assert [row["p"][k] for k in ("belief_id", "visit_id", "visit_kind")] == ["b-v1", "v1", "story"]
        assert row["p"]["brief_row"] == "cockpit_turn_sighting:turn-1#2"
        assert row["p"]["privacy_class"] == "juniper_chat"
        assert w.chronicle.moved_total == 0
        # another visit of the same person is its own moment
        await w.turn("turn-4", w.at + MIN, [await w.belief(visit="v2", started=T0 + HOUR)])
        await w.run(w.at + HOUR)
        assert [r["p"]["visit_id"] for r in await w.rows()] == ["v1", "v2"]

    in_world(scenario)


@pytest.mark.parametrize("never", ["no turn", "cut", "cut, but another line says the name", "not in the text", "no record of the turn", "no step", "only the tool's start", "only the tool's start-up hooks", "no word on the model", "a resumed attempt", "old brief", "silent since"])
def test_a_name_that_never_reached_orion_is_no_moment(never):
    async def scenario(w):
        told, at = await w.belief(), T0 + 5 * MIN
        if never == "cut":
            await w.turn("t", at, [], text="a full brief")
        elif never == "cut, but another line says the name":      # a street line, or a correction's
            await w.turn("t", at, [], text="Street: Zelda (named by Juniper) walked by. People your cameras knew by their fa…")
        elif never == "not in the text":
            await w.turn("t", at, [told], text="a full brief")
        elif never == "no record of the turn":
            await w.turn("t", at, [told], trace=False)
        elif never == "no step":
            await w.turn("t", at, [told], steps=0, served=None)
        elif never == "only the tool's start":
            await w.turn("t", at, [told], steps=1, served=None)
        elif never == "only the tool's start-up hooks":      # live 2026-12-25: 75 turns in 14 days ended after these five system steps
            await w.turn("t", at, [told], steps=5, served=None)
        elif never == "no word on the model":
            await w.turn("t", at, [told])
            await w.conn.execute("UPDATE harness_turn_trace SET run_artifact = run_artifact - 'fcc_served_model'")
        elif never == "a resumed attempt":                   # the model got "Resumed after an interruption", not this new brief
            await w.turn("t", at, [told], resumed="resumed_after_interrupted")
            await w.turn("t2", at + MIN, [told], resumed="resumed_after_running")
        elif never == "old brief":               # stored before the list existed, or by the chat path that has none
            await w.turn("t", at, [told])
            await w.conn.execute("UPDATE cockpit_turn_sighting SET raw = raw #- '{diagnostics,face_names_told}'")
        elif never == "silent since":
            await w.turn("t", at, [told])
            await w.belief(shadow=True)
        await w.run(T0 + 2 * HOUR)
        assert await w.rows() == []

    in_world(scenario)


def test_a_failed_count_costs_only_its_log_line(caplog, monkeypatch):
    from app import temporal_self_sources as sources

    monkeypatch.setattr(sources, "NAMED_BRIEFS_SQL", "SELECT 1 / 0 AS named, %(lo)s::text, %(hi)s::text")

    async def scenario(w):
        await w.turn("t", T0 + 5 * MIN, [await w.belief()])
        await w.run(T0 + 2 * HOUR)       # every step: no error
        assert len(await w.rows()) == 1

    in_world(scenario)
    assert "temporal_self_named_briefs_unread err=division by zero" in caplog.text


def test_a_named_brief_without_its_proof_is_counted_in_the_log(caplog):
    """No moment can mean "no camera named anybody" or "the proof never came". Only the second is a warning."""
    async def scenario(w):
        await w.turn("quiet", T0 + 4 * MIN)
        await w.run(T0 + 7 * HOUR)
        assert "temporal_self_named_briefs" not in caplog.text       # nobody was named
        told, at = await w.belief(), w.at
        await w.turn("good", at + 5 * MIN, [told])
        await w.run(at + 7 * HOUR)
        at = w.at
        await w.turn("cut-off", at + 5 * MIN, [told], trace=False)
        await w.turn("no-model", at + 6 * MIN, [told], served=None)
        await w.turn("resumed", at + 7 * MIN, [told], resumed="resumed_after_running")
        await w.turn("lost-stamp", at + 8 * MIN, [told], may_resume=True)
        await w.run(at + 5 * HOUR)
        assert not [r for r in caplog.records if "named_briefs" in r.message and r.levelname == "WARNING"]      # the record may still come
        await w.run(at + 9 * HOUR)

    with caplog.at_level("INFO"):
        in_world(scenario)
    lines = [(r.levelname, r.getMessage()) for r in caplog.records if "named_briefs" in r.getMessage()]
    assert lines == [("INFO", "temporal_self_named_briefs named=1 proven=1 no_record=0 no_model=0 resumed=0 no_reason=0"),
                     ("WARNING", "temporal_self_named_briefs named=4 proven=0 no_record=1 no_model=1 resumed=1 no_reason=1")]


def test_a_correction_is_its_own_moment_and_the_first_stays_as_it_was():
    async def scenario(w):
        await w.turn("turn-1", T0 + 5 * MIN, [await w.belief()])
        await w.run(T0 + HOUR)
        (first,) = await w.rows()
        await w.correct("c1", w.at + MIN, true="Link")
        await w.run(w.at + HOUR)
        rows = await w.rows()
        assert rows[0] == first
        assert rows[1]["event_id"] == "name_correction:c1" and rows[1]["related_refs"] == [first["event_id"]]
        assert [rows[1]["p"][k] for k in ("correction_id", "belief_id", "visit_id", "visit_kind")] == ["c1", "b-v1", "v1", "story"]
        assert rows[1]["label"] == ("Juniper said a name Orion was told was wrong: at 10:40 am on February 20 on the walkway "
                                    "the cameras took somebody for Zelda. She said it was Link")

    in_world(scenario)


def test_a_telling_and_its_correction_read_together_are_still_linked():
    async def scenario(w):
        await w.turn("turn-1", T0 + MIN, [await w.belief()])               # both are there before the first window is read
        await w.correct("c1", T0 + 4 * MIN, true="Link")
        read = (await w.reader.read(T0, T0 + HOUR, ticks=False, kinds=KINDS))[1]
        assert [e.source_kind for e in read] == ["name_told", "name_correction"] and read[1].related_refs == [read[0].event_id]
        assert read[1].label.startswith("Juniper said a name Orion was told was wrong")

    in_world(scenario)


def test_taking_back_a_correction_stored_without_its_link_brings_the_link():
    """She corrected while the turn still ran: its record, and so the telling, came later."""
    async def scenario(w):
        told = await w.belief()
        await w.correct("c1", T0 + MIN, true="Link")
        await w.run(T0 + HOUR)
        assert (await w.rows())[0]["related_refs"] == []
        await w.turn("turn-1", w.at, [told])
        await w.run(w.at + HOUR)
        await w.take_back("c1", w.at + MIN)
        await w.run(w.at + HOUR)
        rows = {r["p"].get("correction_id") or "told": r for r in await w.rows()}
        assert rows["c1"]["related_refs"] == [rows["told"]["event_id"]] and "Orion was told" in rows["c1"]["label"]

    in_world(scenario)


def test_a_withheld_name_still_points_at_the_first_moment_and_names_nobody_new():
    """true_label is empty when she said a stranger, or typed a name the check for GitHub would not know (sitting_routes.py): that name
    stays on her own check row."""
    async def scenario(w):
        await w.turn("turn-1", T0 + 5 * MIN, [await w.belief()])
        await w.run(T0 + HOUR)
        (first,) = await w.rows()
        await w.conn.execute(
            "INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, seen_at, picked_at,"
            " verdict, true_label) VALUES ('k-c1', 's', 'belief', 'b-v1', 'walkway', 'face', 'Zelda', true, %s, now(), 'wrong', 'Quillon (mail)')",
            (T0 - 20 * MIN,))
        await w.correct("c1", w.at + MIN, true=None)
        await w.run(w.at + HOUR)
        kept, said = await w.rows()
        assert kept == first and said["related_refs"] == [first["event_id"]] and said["p"]["told_event_id"] == first["event_id"]
        assert said["label"].endswith("the cameras took somebody for Zelda. She said it was somebody else")
        assert said["p"]["true_label"] is None and "Quillon" not in json.dumps(said, default=str)

    in_world(scenario)


@pytest.mark.parametrize("reason", ["first_attempt", "previous_attempt_completed", "compacted_transcript"])
def test_an_attempt_that_started_anew_read_its_brief(reason):
    """A digest of the attempt before it goes in beside the whole prompt."""
    async def scenario(w):
        await w.turn("t", T0 + 5 * MIN, [await w.belief()], resumed=reason)
        await w.run(T0 + HOUR)
        assert [r["event_id"] for r in await w.rows()] == ["name_told:b-v1:t"]

    in_world(scenario)


@pytest.mark.parametrize("may_resume, reason, stored", [(True, None, 0), (True, "first_attempt", 1), (True, "resumed_after_running", 0), (False, None, 1)])
def test_a_turn_that_may_resume_counts_only_when_its_record_says_how_it_began(may_resume, reason, stored):
    """Most kinds of turn never resume and have no reason. One that may, and has none, lost its stamp (Orion's round 3 on PR #5945)."""
    async def scenario(w):
        await w.turn("t", T0 + 5 * MIN, [await w.belief()], resumed=reason, may_resume=may_resume)
        await w.run(T0 + HOUR)
        assert len(await w.rows()) == stored

    in_world(scenario)


@pytest.mark.parametrize("there, said", [({}, 1), ({"beliefs": False}, 0)])
def test_the_running_service_says_once_that_it_reads_names(there, said, caplog):
    """No wait line can also mean an old image or a missing table. This line can not."""
    async def scenario(w):
        await w.run(T0 + HOUR)

    with caplog.at_level("INFO"):
        in_world(scenario, **there)
    assert [r.getMessage() for r in caplog.records].count("temporal_self_source_reading kind=name_told") == said


def test_the_words_a_resumed_attempt_starts_with_are_the_ones_the_harness_writes():
    import inspect

    from orion.harness import session_resume

    assert 'reason="resumed_after_" + ' in inspect.getsource(session_resume._plan_locked)
    assert session_resume.REASON_COMPACTED == "compacted_transcript"


def test_a_told_moments_id_gives_no_name_away():
    """Orion may cite the id in public: no name in it, and no hash a list of names could undo. Still one id per moment."""
    async def scenario(w):
        one, two = await w.belief(), await w.belief("Link", visit="v2")
        await w.turn("t1", T0 + MIN, [one, two])
        await w.turn("t2", T0 + 2 * MIN, [dict(one, person_label="Impa")])          # the same belief, decided again as somebody else
        await w.run(T0 + HOUR)
        rows = await w.rows()
        assert {r["event_id"]: r["p"]["said_label"] for r in rows} == {
            "name_told:b-v1:t1": "Zelda", "name_told:b-v2:t1": "Link", "name_told:b-v1:t2": "Impa"}

    in_world(scenario)


def test_a_correction_with_no_told_moment_does_not_say_orion_was_told():
    async def scenario(w):
        await w.belief()
        await w.correct("c1", T0 + MIN)                                    # she named nobody Orion may read
        await w.correct("c2", T0 + MIN, said="Ganon", true="Link")         # a body match: it has no belief row
        await w.correct("c3", T0 + MIN, said="Impa", was_told=False)
        await w.run(T0 + HOUR)
        one, two = await w.rows()
        assert one["label"].startswith("Juniper said a name the cameras gave was wrong: ") and one["label"].endswith("She said it was somebody else")
        assert one["related_refs"] == [] and one["p"]["true_label"] is None and "Ganon" in two["label"]
        assert one["p"]["visit_id"] == "v1" and one["p"]["told_event_id"] is None       # the visit is known, the telling is not
        assert two["p"]["visit_id"] is None and two["p"]["correction_id"] == "c2"

    in_world(scenario)


def test_a_correction_taken_back_says_so_and_touches_nothing_else():
    async def scenario(w):
        await w.turn("turn-1", T0 + 5 * MIN, [await w.belief()])
        await w.run(T0 + HOUR)
        (first,) = await w.rows()
        await w.correct("c1", w.at + MIN, true="Link")
        await w.run(w.at + HOUR)
        said = (await w.rows())[1]
        await w.take_back("c1", w.at + MIN)
        await w.correct("c2", w.at + MIN, true="Saria")                    # a changed answer: the old row goes back, a new one comes
        await w.run(w.at + HOUR)
        rows = {r["event_id"]: r for r in await w.rows()}
        assert len(rows) == 3 and rows[first["event_id"]] == first
        back = rows["name_correction:c1"]
        assert back["label"].startswith("Juniper took back a correction of a name Orion was told: ") and "Link" not in back["label"]
        assert back["p"]["withdrawn_at"] and [s["label"] for s in back["p"]["supersedes"]] == [said["label"]]
        assert back["occurred_at"] == said["occurred_at"] and rows["name_correction:c2"]["label"].endswith("Saria")
        assert w.chronicle.moved_total == 0

    in_world(scenario)


def test_a_correction_taken_back_before_it_was_stored_is_no_moment():
    async def scenario(w):
        await w.correct("c1", T0 + MIN, true="Link")
        await w.take_back("c1", T0 + 2 * MIN)
        await w.run(T0 + 2 * HOUR)
        assert await w.rows() == []

    in_world(scenario)


def test_a_silent_name_is_never_said_in_a_correction():
    async def scenario(w):
        await w.belief(shadow=True)
        await w.correct("c1", T0 + MIN, true="Link")
        await w.run(T0 + HOUR)
        assert await w.rows() == []

    in_world(scenario)


@pytest.mark.parametrize("there", [{"beliefs": False}, {"turns": False}, {"who": False}])
def test_a_missing_table_costs_only_these_moments(there):
    async def scenario(w):
        await w.run(T0 + HOUR)          # step() reports an error when any read fails
        assert await w.rows() == []

    in_world(scenario, **there)


def test_without_the_read_grant_the_chronicle_goes_on():
    async def scenario(w):
        role = "nm_" + uuid4().hex[:8]
        schema = (await (await w.conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
        told = await w.belief()
        await w.turn("t", T0 + 5 * MIN, [told])
        await w.conn.execute(f'CREATE ROLE {role}; GRANT USAGE ON SCHEMA "{schema}" TO {role};'
                             f'GRANT SELECT ON ALL TABLES IN SCHEMA "{schema}" TO {role}; REVOKE SELECT ON cockpit_turn_sighting FROM {role}', prepare=False)
        try:
            async with w.reader._pool.connection() as conn:
                await conn.execute(f"SET ROLE {role}")
                class One:                                          # the reader on that login
                    def connection(self):
                        return self
                    async def __aenter__(self):
                        return conn
                    async def __aexit__(self, *exc):
                        return None
                from app.temporal_self_sources import SourceReader
                read = lambda: SourceReader(One(), TZ).read(T0, T0 + HOUR, ticks=False)  # noqa: E731
                assert (await read())[1] == []
                await w.conn.execute(f"GRANT SELECT ON cockpit_turn_sighting TO {role}")
                assert [e.source_kind for e in (await read())[1]] == ["name_told"]
                await conn.execute("RESET ROLE")
        finally:
            await w.conn.execute(f"DROP OWNED BY {role}; DROP ROLE {role}", prepare=False)

    in_world(scenario)


WHO = "Juniper said who somebody was: at 10:40 am on February 20 at the door "


@pytest.mark.parametrize("answer, names, other, words", [
    ("named", ["Kit Marlow"], False, "it was Kit Marlow"),
    ("named", [], True, "Juniper answered about somebody the cameras could not name, and there is no name to give here: "),
    ("stranger", [], True, "Juniper said she does not know somebody the cameras could not name: "),
    ("mixed", ["Kit Marlow", "Bo"], False, "it was Kit Marlow and Bo"),
    ("mixed", ["Kit Marlow"], True, "it was Kit Marlow and somebody else"),
    ("mixed", ["Kit Marlow", "Bo"], True, "it was Kit Marlow, Bo and somebody else"),
    ("mixed", ["Kit Marlow"], False, "in some of the pictures it was Kit Marlow"),
    ("mixed", [], True, "Juniper answered about somebody the cameras could not name, and there is no name to give here: ")])
def test_who_she_said_it_was_is_one_moment_in_plain_words(answer, names, other, words):
    async def scenario(w):
        await w.say_who("t1", T0 + 5 * MIN, answer, names, other=other)
        await w.run(T0 + 2 * HOUR)
        (row,) = await w.rows()
        assert row["label"] == (WHO + words if names else words + "at 10:40 am on February 20 at the door")
        assert (row["event_id"], row["occurred_at"], row["verdict"], row["related_refs"]) == (
            "who_told:t1", T0 + 5 * MIN, None, ["vision_visit_belief:b-v1"])
        assert (row["p"]["names"], row["p"]["other_people"], row["p"]["privacy_class"]) == (names, other, "juniper_chat")
        assert w.chronicle.moved_total == 0

    in_world(scenario)


def test_who_she_said_it_was_taken_back_rewrites_the_same_moment():
    async def scenario(w):
        await w.say_who("t1", T0 + 5 * MIN)
        await w.run(T0 + HOUR)
        (said,) = await w.rows()
        await w.take_back_who("t1", w.at + MIN)
        await w.say_who("t2", w.at + MIN, names=["Bo"])            # a changed answer: the old row goes back, a new one comes
        await w.run(w.at + HOUR)
        rows = {r["event_id"]: r for r in await w.rows()}
        back = rows["who_told:t1"]
        assert len(rows) == 2 and rows["who_told:t2"]["label"] == WHO + "it was Bo"
        assert back["label"] == "Juniper took back who somebody was: at 10:40 am on February 20 at the door"
        assert back["p"]["withdrawn_at"] and [s["label"] for s in back["p"]["supersedes"]] == [said["label"]]
        assert back["occurred_at"] == said["occurred_at"] and w.chronicle.moved_total == 0

    in_world(scenario)


def test_who_she_said_it_was_taken_back_before_it_was_stored_is_no_moment():
    async def scenario(w):
        await w.say_who("t1", T0 + MIN)
        await w.take_back_who("t1", T0 + 2 * MIN)
        await w.run(T0 + 2 * HOUR)
        assert await w.rows() == []

    in_world(scenario)


def test_without_the_grant_on_who_told_the_chronicle_goes_on(caplog):
    """The reader as a login with every other right: it waits, says so, and reads the rest. The grant is the one of the role file."""
    async def scenario(w):
        from app.temporal_self_sources import SourceReader

        role = "wt_" + uuid4().hex[:8]
        schema = (await (await w.conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
        await w.say_who("t1", T0 + 5 * MIN)
        await w.correct("c1", T0 + 5 * MIN)
        await w.conn.execute(f'CREATE ROLE {role}; GRANT USAGE ON SCHEMA "{schema}" TO {role};'
                             f'GRANT SELECT ON ALL TABLES IN SCHEMA "{schema}" TO {role};'
                             f'REVOKE ALL ON vision_who_told, vision_who_card, vision_picture_answer FROM {role}', prepare=False)
        try:
            async with w.reader._pool.connection() as conn:
                await conn.execute(f"SET ROLE {role}")

                class One:
                    def connection(self):
                        return self

                    async def __aenter__(self):
                        return conn

                    async def __aexit__(self, *exc):
                        return None

                async def read():
                    return [e.source_kind for e in (await SourceReader(One(), TZ).read(T0, T0 + HOUR, ticks=False))[1]]

                assert await read() == ["name_correction"]
                assert "temporal_self_source_waits_for_grant table=vision_who_told" in caplog.text
                await w.conn.execute(f"GRANT SELECT ON vision_who_told TO {role}")
                assert await read() == ["name_correction", "who_told"]
                await conn.execute("RESET ROLE")
        finally:
            await w.conn.execute(f"DROP OWNED BY {role}; DROP ROLE {role}", prepare=False)

    in_world(scenario)
    role_file = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
    assert "GRANT SELECT ON public.vision_who_told TO orion_durable_runs;" in role_file
    assert "vision_who_card" not in role_file and "vision_picture_answer" not in role_file      # they hold names Orion may not read


def test_every_frame_that_names_a_model_also_says_whether_it_was_resumed():
    """name_told takes a named model as proof that the brief was read, unless session_continuation says "resumed". A frame of the harness with the
    model and without that record would be a false memory."""
    import ast      # it sees dict literals, the only way the harness writes this key today (2026-12-25)

    tree = ast.parse((REPO_ROOT / "orion/harness/fcc_motor.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    stamped = {id(a) for c in calls if c.func.id == "_stamp_continuation" for a in c.args}
    # the second run of a held final: _with_metadata adds to a frame that is stamped already
    stamped |= {id(k.value) for c in calls if c.func.id == "_with_metadata" for k in c.keywords if k.arg is None}
    named = [d for d in ast.walk(tree) if isinstance(d, ast.Dict)
             and any(isinstance(k, ast.Constant) and k.value == "fcc_served_model" for k in d.keys)]
    assert len(named) >= 5
    assert [d.lineno for d in named if id(d) not in stamped] == []


@pytest.mark.parametrize("missing", [None, "cockpit_turn_sighting"])
def test_the_rehearsal_stores_both_moments_as_the_service_and_leaves_nothing(missing):
    """scripts/rehearse_name_moment.py, with the grants of the role file and no others."""
    import re

    import psycopg
    from psycopg.rows import dict_row

    sys.path.insert(0, str(SERVICE / "scripts"))
    from rehearse_name_moment import rehearse

    tables = ("cockpit_turn_sighting", "harness_turn_trace", "vision_visit_belief", "vision_name_correction", "temporal_self_event")
    role_file = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
    grants = {t: p for p, t in re.findall(r"^GRANT ([A-Z, ]+) ON public\.(\w+) TO orion_durable_runs;$", role_file, re.M)}

    async def scenario(w):
        schema = (await (await w.conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
        await w.conn.execute("DO $$ BEGIN CREATE ROLE orion_durable_runs; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        await w.conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO orion_durable_runs')
        for t in tables:
            if t != missing:
                await w.conn.execute(f"GRANT {grants[t]} ON {t} TO orion_durable_runs")

        def run():
            with psycopg.connect(DSN, autocommit=True, row_factory=dict_row, options=f"-c search_path={schema}") as conn:
                return rehearse(conn, T0)

        if missing:
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match=missing):
                await asyncio.to_thread(run)
        else:
            told, wrong = await asyncio.to_thread(run)
            assert told.startswith("Orion was told a name: Rehearsal Person on the walkway")
            assert wrong.startswith("Juniper said a name Orion was told was wrong") and wrong.endswith("She said it was somebody else")
        for t in tables:
            assert (await (await w.conn.execute(f"SELECT count(*) AS n FROM {t}")).fetchone())["n"] == 0

    in_world(scenario)


def test_who_she_said_it_was_is_not_lost_when_it_could_not_be_read_for_days():
    async def scenario(w):
        await w.run(T0 + 72 * HOUR)
        assert await w.rows() == []
        await w.say_who("t1", T0 + 5 * MIN)              # said on the first day, readable only now
        await w.run(w.at + HOUR)
        (row,) = await w.rows()
        assert (row["event_id"], row["occurred_at"]) == ("who_told:t1", T0 + 5 * MIN)
        await w.run(w.at + 2 * HOUR)
        assert len(await w.rows()) == 1 and w.chronicle.moved_total == 0

    in_world(scenario)
