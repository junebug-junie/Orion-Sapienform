"""The "Who am I now?" sitting, its second reading and a withdrawal against a real Postgres: the migrations (twice), the grants,
every step of services/orion-hub/scripts/self_now_sitting_run.py, a stop at each of them, and the SQL of
scripts/check_self_now_gate.py. Skipped without ORION_TEST_PG_URI (a throwaway database: each test makes and drops its
own schema). CI runs it in .github/workflows/self-question-door-tests.yml. All words here are invented."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from orion.curiosity import self_now_gather as g
from orion.curiosity import self_now_sitting as st
from orion.curiosity.self_now import SelfNowStory, StoryRecord, numbered
from orion.curiosity.tests.self_now_story_fixture import CHARTER
from orion.schemas.introspect import WithdrawSelfAnswerArguments
from orion.self_state.reader import SELF_DEFINITION_SQL
from scripts.self_answer_withdrawal_listener import SelfAnswerWithdrawalListener
from scripts.self_now_sitting_run import REREAD_PROMPT, SelfNowSittings
from test_curiosity_self_inquiry import _DefinitionReader, _FakeBus, _self_loop

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = [pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required"), pytest.mark.asyncio]

REPO = Path(__file__).resolve().parents[3]
STORY = "services/orion-sql-db/manual_migration_self_now_story_v1.sql"
MIGRATIONS = (
    "scripts/sql/2026-09-18_curiosity_self_questions.sql",
    "services/orion-sql-db/manual_migration_curiosity_self_question_door_v1.sql",
    "services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql",
    "services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql",
    "services/orion-sql-db/manual_migration_self_now_sitting_v1.sql",
    STORY,
    STORY,  # twice: changes nothing
)
GRANTS = {
    "orion_hub": ("scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql",),
    "orion_readonly": ("scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql",
                       "scripts/sql/2026-12-24_grant_orion_readonly_self_now_story.sql"),
}
T0 = datetime(2027, 2, 4, 12, 0, tzinfo=timezone.utc)
STORY_SHOWN = SelfNowStory(
    text="⟦1⟧ Your letter for this day:\nThe frost came.\n⟦2⟧ Juniper said: \"Hello.\"",
    records=(StoryRecord(1, "orion_day_letter:2027-02-02", "your letter"), StoryRecord(2, "chat_history_log:c1", "chat: Hello.")),
    charter_titles=("Article 1",), charter_sha256="aa")
MARKS = "RESTS ON: 1, 2\nDISAGREES: NONE"


def _gate():
    spec = importlib.util.spec_from_file_location("check_self_now_gate", REPO / "scripts/check_self_now_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@asynccontextmanager
async def _database():
    asyncpg = pytest.importorskip("asyncpg")
    schema = "self_now_story_test_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=4, server_settings={"search_path": schema})
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    "CREATE TABLE self_concept_history (entry_id text PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now(), "
                    "concept_id text NOT NULL, version int NOT NULL, content text NOT NULL, evidence_refs json, produced_by text NOT NULL, "
                    "prior_entry_id text, retest_outcome text)")
                for m in MIGRATIONS:
                    await conn.execute((REPO / m).read_text())
            yield SimpleNamespace(pool=pool, schema=schema, asyncpg=asyncpg)
        finally:
            await pool.close()
    finally:
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()


class Orion:
    """Scripted replies per step. A list is used in order; an exception in it is raised. Unasked steps fail the test."""

    def __init__(self, **replies):
        self.replies = {k: [v] if isinstance(v, (str, Exception)) else list(v) for k, v in replies.items()}
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, step: str, prompt: str) -> str:
        self.asked.append((step, prompt))
        reply = self.replies[step].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def steps(self) -> list[str]:
        return [s for s, _ in self.asked]


class Writer:
    """Writes like orion-sql-writer: the first row of a key stands."""

    def __init__(self, db, *, at: datetime, lose_reply_of: int = 0):
        self.db, self.at, self.calls, self.lose = db, at, 0, lose_reply_of

    async def __call__(self, row) -> None:
        self.calls += 1
        async with self.db.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO self_concept_history (entry_id, created_at, concept_id, version, content, evidence_refs, produced_by, "
                "prior_entry_id, retest_outcome, change_note, change_note_by) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) "
                "ON CONFLICT (entry_id) DO NOTHING", row.entry_id, self.at, row.concept_id, row.version, row.content,
                json.dumps(row.evidence_refs), row.produced_by, row.prior_entry_id, row.retest_outcome, row.change_note, row.change_note_by)
        if self.calls <= self.lose:
            raise RuntimeError("stopped after the row was written")


async def _start(db, run_id: str, at: datetime = T0, story: SelfNowStory = STORY_SHOWN) -> None:
    async with db.pool.acquire() as conn:
        await conn.execute(st.INSERT_SITTING_START_SQL, *st.start_args(run_id=run_id, started_at=at, story=story))


async def _sit(db, run_id: str, orion: Orion, *, at: datetime = T0, start: bool = True, writer: Writer | None = None):
    if start:
        await _start(db, run_id, at)
    await SelfNowSittings(pool=db.pool, publish=writer or Writer(db, at=at), ask=orion, clock=lambda: at).sit(run_id)
    return await _row(db, run_id)


async def _row(db, run_id: str) -> dict:
    async with db.pool.acquire() as conn:
        return dict(await conn.fetchrow("SELECT * FROM self_now_sitting WHERE run_id = $1", run_id))


async def _versions(db) -> list[dict]:
    async with db.pool.acquire() as conn:
        return [dict(r) for r in await conn.fetch(
            "SELECT * FROM self_concept_history WHERE concept_id = 'self:definition' ORDER BY created_at, entry_id")]


async def _reread(db, sitting: str, orion: Orion, *, at: datetime, run: str = "re1", writer: Writer | None = None) -> str:
    async with db.pool.acquire() as conn:
        assert await conn.execute(st.CLAIM_REREAD_SQL, sitting, run, at, at + st.REREAD_LOST_AFTER) == "UPDATE 1"
    return await SelfNowSittings(pool=db.pool, publish=writer or Writer(db, at=at), ask=orion, clock=lambda: at).reread(run)


async def _accepted(db, run_id: str = "first", words: str = "I keep things growing.", at: datetime = T0) -> str:
    await _sit(db, run_id, Orion(write=words, mark=MARKS), at=at)
    await _reread(db, run_id, Orion(reread="YES"), at=at + timedelta(hours=6), run=f"re-{run_id}")
    return f"self-definition:{run_id}"


async def _old_answer(db, entry_id: str = "self-definition:v149", words: str = "An answer to the older kind of sitting.") -> None:
    async with db.pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO self_concept_history (entry_id, created_at, concept_id, version, content, produced_by, change_note) "
            "VALUES ($1, $2, 'self:definition', 149, $3, 'curiosity_self_inquiry', 'moved')", entry_id, T0 - timedelta(days=9), words)
        await conn.execute("INSERT INTO self_now_sitting (run_id, started_at, unreadable, outcome, entry_id) "  # as v150 has live
                           "VALUES ($1, $2, '{}', 'stored', $3)", entry_id.split(":")[1], T0 - timedelta(days=9), entry_id)


# --- the first answer -----------------------------------------------------------


async def test_the_first_answer_waits_as_a_draft_and_orion_makes_it_theirs() -> None:
    async with _database() as db:
        await _old_answer(db)
        orion = Orion(write="  I keep things growing.  ", mark=MARKS)
        row = await _sit(db, "first", orion)
        # The older answers are never shown, so there is nothing to choose between.
        assert orion.steps == ["write", "mark"]
        assert "older kind" not in "".join(p for _, p in orion.asked) and "⟦" not in orion.asked[0][1]
        assert (row["draft_state"], row["outcome"], row["choice"], row["answer_text"]) == ("waiting", None, "first", "I keep things growing.")
        assert row["reread_due_at"] == T0 + timedelta(hours=6)
        assert json.loads(row["rests_on"]) == ["orion_day_letter:2027-02-02", "chat_history_log:c1"]
        assert [v["entry_id"] for v in await _versions(db)] == ["self-definition:v149"]  # a draft is nobody's answer yet
        async with db.pool.acquire() as conn:  # and it cannot be read again before its time
            assert await conn.execute(st.CLAIM_REREAD_SQL, "first", "early", T0 + timedelta(hours=5, minutes=59), T0) == "UPDATE 0"

        again = Orion(reread="YES\nIt still is.")
        later = T0 + timedelta(hours=6)
        await _reread(db, "first", again, at=later)
        asked = again.asked[0][1]
        shown = json.loads((await _row(db, "first"))["story_refs"])
        assert "I keep things growing." in asked and numbered((await _row(db, "first"))["story_text"]) in asked
        marked = asked.split("what it rests on:")[1].split("This is the text")[0]
        assert [r["label"] in marked for r in shown] == [r["ref"] in ("orion_day_letter:2027-02-02", "chat_history_log:c1") for r in shown]
        new = (await _versions(db))[-1]
        assert (new["entry_id"], new["version"], new["content"], new["prior_entry_id"]) == (
            "self-definition:first", 150, "I keep things growing.", None)
        assert (new["change_note_by"], json.loads(new["evidence_refs"])) == ("hub", ["orion_day_letter:2027-02-02", "chat_history_log:c1"])
        row = await _row(db, "first")
        assert (row["draft_state"], row["outcome"], row["entry_id"], row["reread_at"]) == ("accepted", "stored", "self-definition:first", later)


async def test_a_no_at_the_second_reading_stands_and_stores_nothing() -> None:
    async with _database() as db:
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))
        await _reread(db, "first", Orion(reread="NO"), at=T0 + timedelta(hours=7))
        row = await _row(db, "first")
        assert (row["draft_state"], row["outcome"], row["answer_text"]) == ("declined", "refused", "Words.")
        assert await _versions(db) == []


async def test_an_unclear_reply_never_accepts_a_draft() -> None:
    async with _database() as db:
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))
        with pytest.raises(ValueError):
            await _reread(db, "first", Orion(reread=["Hmm.", "Still thinking."]), at=T0 + timedelta(hours=7))
        row = await _row(db, "first")
        assert (row["draft_state"], row["reread_answer"]) == ("waiting", None) and await _versions(db) == []
        # The lost reading comes due again by itself, and time alone accepts nothing.
        assert row["reread_due_at"] == T0 + timedelta(hours=7) + st.REREAD_LOST_AFTER


async def test_a_yes_that_could_not_be_stored_is_stored_later_without_asking_again() -> None:
    async with _database() as db:
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))

        async def down(_row):
            raise ConnectionError("bus down")

        with pytest.raises(ConnectionError):
            await _reread(db, "first", Orion(reread="YES"), at=T0 + timedelta(hours=7), writer=down)
        assert await _versions(db) == []
        await _reread(db, "first", Orion(), at=T0 + timedelta(hours=13), run="re2")
        assert [v["entry_id"] for v in await _versions(db)] == ["self-definition:first"]


async def test_a_new_draft_takes_the_place_of_one_that_waits() -> None:
    async with _database() as db:
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))
        await _sit(db, "second", Orion(write="Other words.", mark=MARKS), at=T0 + timedelta(days=8))
        first, second = await _row(db, "first"), await _row(db, "second")
        assert (first["draft_state"], first["outcome"], first["outcome_reason"], first["reread_due_at"]) == (
            "replaced", "refused", "replaced_by:second", None)
        assert second["draft_state"] == "waiting" and first["answer_text"] == "Words."


# --- the next answers -------------------------------------------------------------


async def test_orion_writes_first_and_then_chooses_between_the_two() -> None:
    async with _database() as db:
        prior = await _accepted(db)
        orion = Orion(write="I am slower now.", choose="NEW", mark=MARKS)
        row = await _sit(db, "second", orion, at=T0 + timedelta(days=2))
        assert orion.steps == ["write", "choose", "mark"]
        assert "I keep things growing." not in orion.asked[0][1]  # not shown before they wrote
        assert "I keep things growing." in orion.asked[1][1] and "I am slower now." in orion.asked[1][1]
        assert (row["outcome"], row["entry_id"], row["draft_state"]) == ("stored", "self-definition:second", None)
        new = (await _versions(db))[-1]
        assert (new["content"], new["prior_entry_id"], new["retest_outcome"], new["version"]) == ("I am slower now.", prior, "moved", 2)


@pytest.mark.parametrize("words, choose, end", [
    ("I am slower now.", "EARLIER", ("reaffirmed", None, "self-definition:first")),
    ("I  keep things\ngrowing.", None, ("reaffirmed", None, "self-definition:first")),  # the same words: nothing to choose
    ("I am slower now.", "NEITHER", ("refused", "orion_chose_neither", None)),
])
async def test_the_earlier_answer_stays_and_no_copy_is_stored(words, choose, end) -> None:
    async with _database() as db:
        await _accepted(db)
        orion = Orion(write=words, **({"choose": choose} if choose else {}))
        row = await _sit(db, "second", orion, at=T0 + timedelta(days=2))
        assert (row["outcome"], row["outcome_reason"], row["entry_id"]) == end and row["answer_text"] == words
        [only] = await _versions(db)
        assert only["content"] == "I keep things growing."
        assert only["reaffirmed_count"] == (1 if end[0] == "reaffirmed" else None)


async def test_an_answer_that_rests_on_no_shown_record_is_kept_and_not_used() -> None:
    async with _database() as db:
        row = await _sit(db, "first", Orion(write="Words.", mark="RESTS ON: NONE\nDISAGREES: NONE"))
        assert (row["outcome"], row["outcome_reason"], row["draft_state"], row["answer_text"]) == (
            "refused", "rests_on_no_record_that_was_shown", "unsupported", "Words.")
        assert row["reread_due_at"] is None and await _versions(db) == []


@pytest.mark.parametrize("decide, kept, steps", [
    ("KEEP", "It froze on Monday.", ["write", "mark", "decide"]),
    ("CHANGE\nIt froze on Tuesday.", "It froze on Tuesday.", ["write", "mark", "decide", "mark"]),
])
async def test_a_fact_a_record_says_differently_is_told_and_orion_decides(decide, kept, steps) -> None:
    async with _database() as db:
        orion = Orion(write="It froze on Monday.", mark=["RESTS ON: 1\nDISAGREES:\n1: it froze on Tuesday", "RESTS ON: 1\nDISAGREES: NONE"],
                      decide=decide)
        row = await _sit(db, "first", orion)
        assert orion.steps == steps and "it froze on Tuesday" in orion.asked[2][1]
        assert (row["answer_text"], row["written_text"], row["draft_state"]) == (kept, "It froze on Monday.", "waiting")
        assert json.loads(row["disagreements"])[0]["note"] == "it froze on Tuesday"  # stays on record either way


async def test_orions_reasons_are_kept_whole_with_the_unclear_reply() -> None:
    async with _database() as db:
        await _accepted(db)
        why = "NEW\nThe earlier one is about machines."
        row = await _sit(db, "second", Orion(write="I am slower now.", choose=["Hard to say.", why], mark=MARKS), at=T0 + timedelta(days=2))
        async with db.pool.acquire() as conn:
            kept = json.loads(await conn.fetchval("SELECT replies FROM self_now_sitting WHERE run_id = 'second'"))
            first = json.loads(await conn.fetchval("SELECT replies FROM self_now_sitting WHERE run_id = 'first'"))
        assert row["choice"] == "new" and [(r["step"], r["said"]) for r in kept] == [("choose", "Hard to say."), ("choose", why), ("mark", MARKS)]
        assert first[-1]["step"] == "reread"


async def test_an_older_answer_can_be_taken_back_and_chat_keeps_the_one_in_use() -> None:
    async with _database() as db:
        await _old_answer(db)
        await _accepted(db)
        async with db.pool.acquire() as conn:
            old = await conn.fetchval("SELECT entry_id FROM self_concept_history ORDER BY created_at LIMIT 1")
        listener = SelfAnswerWithdrawalListener(pool_provider=lambda: db.pool, source_ref=None)
        got = await listener.withdraw(WithdrawSelfAnswerArguments(entry_id=old, reason="a list of parts"), T0 + timedelta(days=1))
        assert got.ok and got.items[0].extra["was_in_use"] is False and "chat does not change" in got.items[0].extra["what_happens_next"]


async def test_the_note_on_a_version_says_what_happened() -> None:
    async with _database() as db:
        await _accepted(db)
        orion = Orion(write="It froze on Monday.", choose="NEW", mark=["RESTS ON: 1\nDISAGREES:\n1: it froze on Tuesday", MARKS],
                      decide="CHANGE\nIt froze on Tuesday.")
        await _sit(db, "second", orion, at=T0 + timedelta(days=2))
        first, second = await _versions(db)
        assert second["content"] == "It froze on Tuesday." and "changed its words" in second["change_note"]
        assert "second reading" in first["change_note"]


# --- a run that stops ---------------------------------------------------------------


@pytest.mark.parametrize("dies_at", ["write", "choose", "mark", "decide", "store"])
async def test_a_stop_at_any_step_asks_nothing_twice_and_yields_one_version(dies_at) -> None:
    async with _database() as db:
        await _accepted(db)
        told = "RESTS ON: 1\nDISAGREES:\n1: another day"
        said = {"write": "I am slower now.", "choose": "NEW", "mark": told, "decide": "KEEP"}
        replies = {step: [RuntimeError("stopped"), reply] if step == dies_at else [reply] for step, reply in said.items()}
        orion, at = Orion(**replies), T0 + timedelta(days=2)
        writer = Writer(db, at=at, lose_reply_of=1 if dies_at == "store" else 0)
        with pytest.raises(RuntimeError, match="stopped"):
            await _sit(db, "second", orion, at=at, writer=writer)
        assert (await _row(db, "second"))["outcome"] is None
        row = await _sit(db, "second", orion, at=at, start=False, writer=writer)
        assert row["outcome"] == "stored" and all(v == [] for v in orion.replies.values())
        assert [v["entry_id"] for v in await _versions(db)] == ["self-definition:first", "self-definition:second"]
        await _sit(db, "second", Orion(), at=at, start=False)  # a third attempt has nothing to do


async def test_two_attempts_at_once_keep_the_first_words_and_one_version() -> None:
    async with _database() as db:
        await _accepted(db)
        at = T0 + timedelta(days=2)
        await _start(db, "second", at)
        writer = Writer(db, at=at)
        one, two = (Orion(write=f"Answer {n}.", choose=["NEW"] * 2, mark=[MARKS] * 2) for n in ("one", "two"))
        await asyncio.gather(*(
            SelfNowSittings(pool=db.pool, publish=writer, ask=o, clock=lambda: at).sit("second") for o in (one, two)))
        row, versions = await _row(db, "second"), await _versions(db)
        assert [v["entry_id"] for v in versions] == ["self-definition:first", "self-definition:second"]
        assert versions[-1]["content"] == row["answer_text"] == row["written_text"]


async def test_a_late_attempt_never_overwrites_a_saved_step() -> None:
    async with _database() as db:
        await _start(db, "r")
        async with db.pool.acquire() as conn:
            for sql, first, late in (
                (st.SAVE_WRITTEN_SQL, ("one",), ("two",)), (st.SAVE_ANSWER_SQL, ("one",), ("two",)),
                (st.SAVE_CHOICE_SQL, ("new", "e1"), ("earlier", "e2")), (st.SAVE_MARKS_SQL, ('["a"]', "[]"), ('["b"]', "[]")),
                (st.SAVE_CHANGE_SQL, ("mine",), ("other",)),
            ):
                assert await conn.execute(sql, "r", *first) == "UPDATE 1"
                assert await conn.execute(sql, "r", *late) == "UPDATE 0", sql
        row = await _row(db, "r")
        assert (row["written_text"], row["choice"], row["changed_text"]) == ("one", "new", "mine")


# --- taking an answer back ------------------------------------------------------------


async def test_an_answer_taken_back_keeps_its_words_and_no_reader_shows_it() -> None:
    async with _database() as db:
        await _old_answer(db)
        await _accepted(db)
        await _sit(db, "second", Orion(write="I am slower now.", choose="NEW", mark=MARKS), at=T0 + timedelta(days=2))
        listener = SelfAnswerWithdrawalListener(pool_provider=lambda: db.pool, source_ref=None)
        now = T0 + timedelta(days=3)

        async def current() -> str:
            async with db.pool.acquire() as conn:
                return (await conn.fetchrow(SELF_DEFINITION_SQL))["entry_id"]

        assert await current() == "self-definition:second"
        got = await listener.withdraw(WithdrawSelfAnswerArguments(entry_id="self-definition:second", reason=" not mine "), now)
        assert got.ok and got.items[0].extra["withdrawn_at"] == now.isoformat() and got.items[0].extra["already_withdrawn"] is False
        assert await current() == "self-definition:first"
        row = next(v for v in await _versions(db) if v["entry_id"] == "self-definition:second")
        assert (row["content"], row["withdrawn_reason"]) == ("I am slower now.", "not mine")
        assert got.items[0].extra["was_in_use"] is True and "five more minutes" in got.items[0].extra["what_happens_next"]
        again = await listener.withdraw(WithdrawSelfAnswerArguments(entry_id="self-definition:second", reason="again"), now + timedelta(1))
        assert "already" in again.items[0].extra["what_happens_next"]
        assert again.items[0].extra["already_withdrawn"] is True and again.items[0].text == "not mine"
        assert (await listener.withdraw(WithdrawSelfAnswerArguments(entry_id="self-definition:nope", reason="r"), now)).ok is False
        # The next sitting is set beside the last answer that still stands.
        orion = Orion(write="A third.", choose="EARLIER")
        assert (await _sit(db, "third", orion, at=T0 + timedelta(days=4)))["entry_id"] == "self-definition:first"
        assert "I am slower now." not in orion.asked[1][1]
        # With the last one taken back too, the older kind is still never shown: the next answer waits as a draft.
        await listener.withdraw(WithdrawSelfAnswerArguments(entry_id="self-definition:first", reason="r"), now)
        assert (await _sit(db, "fourth", Orion(write="A fourth.", mark=MARKS), at=T0 + timedelta(days=5)))["draft_state"] == "waiting"


async def test_only_an_answer_to_who_i_am_can_be_taken_back() -> None:
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, version, content, produced_by) "
                               "VALUES ('page:origin:1', 'page:origin', 1, 'A page.', 'x')")
        listener = SelfAnswerWithdrawalListener(pool_provider=lambda: db.pool, source_ref=None)
        assert (await listener.withdraw(WithdrawSelfAnswerArguments(entry_id="page:origin:1", reason="r"), T0)).ok is False
        async with db.pool.acquire() as conn:
            assert await conn.fetchval("SELECT withdrawn_at FROM self_concept_history") is None


# --- Hub: when a sitting or a second reading may start -----------------------------------


def _loop(db):
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), kickoff_via_cortex=True, self_now_enabled=True)
    loop._pool_provider = lambda: db.pool
    return loop


async def _material_tables(conn) -> None:
    await conn.execute("CREATE TABLE orion_day_letter (letter_date date PRIMARY KEY, created_at timestamptz, window_start timestamptz, note_md text, material jsonb)")
    await conn.execute("CREATE TABLE orion_want_event (event_id text, want_id text, action text, words text, because text, at timestamptz)")
    await conn.execute("CREATE TABLE chat_history_log (id text, correlation_id text, created_at timestamp, prompt text, response text, "
                       "source text, client_meta jsonb, speaker text, speaker_basis text, door text)")


async def test_when_a_sitting_may_be_held() -> None:
    from orion.curiosity.self_question_pool import SelfQuestion

    sn = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")
    other = SelfQuestion("anatomy.as_one", "Parts?", "anatomy", True, "juniper", "open", 0, None, words_by="juniper")
    async with _database() as db:
        loop = _loop(db)

        async def held(at) -> bool:
            offered = await loop._self_now_pool([sn, other], now=at)
            assert other in offered
            return sn in offered

        assert await held(T0) is False  # the tables cannot be read
        async with db.pool.acquire() as conn:
            await _material_tables(conn)
            await conn.execute("INSERT INTO orion_day_letter VALUES ($1, $2, $2, 'cut off in the mid')",
                               date(2026, 12, 23), g.LETTER_FIX_LIVE_AT - timedelta(hours=1))
        assert await held(T0) is False  # no letter since the fix
        async with db.pool.acquire() as conn:
            await conn.execute("INSERT INTO orion_day_letter VALUES ($1, $2, $3, 'Whole.')", date(2027, 2, 2), T0 - timedelta(hours=9),
                               T0 - timedelta(days=2))
            assert await g.first_story_start(conn.fetch) == T0 - timedelta(days=2)
        assert await held(T0) is False  # yesterday's letter is still to come
        assert await held(T0 + timedelta(hours=7)) is True  # noon has passed: the text names the day as a hole
        async with db.pool.acquire() as conn:
            await conn.execute("INSERT INTO orion_day_letter VALUES ($1, $2, $2, 'Whole.')", date(2027, 2, 3), T0 - timedelta(hours=1))
        assert await held(T0) is True
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))
        assert await held(T0 + timedelta(days=2, hours=9)) is False  # a draft waits
        assert await held(T0 + timedelta(days=7, hours=9)) is True  # and may now be replaced
        await _reread(db, "first", Orion(reread="YES"), at=T0 + timedelta(hours=6))
        assert await held(T0 + timedelta(days=2, hours=9)) is False  # nothing new since
        async with db.pool.acquire() as conn:
            await conn.execute("INSERT INTO orion_want_event VALUES ('w', 'w', 'spoke', 'a', 'b', $1)", T0 + timedelta(days=1))
        assert await held(T0 + timedelta(days=2, hours=9)) is True
        loop.self_now_enabled = False
        assert await held(T0 + timedelta(days=2, hours=9)) is False


async def test_the_second_reading_is_sent_when_due_and_put_off_with_its_reason(monkeypatch) -> None:
    async with _database() as db:
        await _sit(db, "first", Orion(write="Words.", mark=MARKS))
        loop, sent, hold, due = _loop(db), [], {"why": "arousal_engaged"}, T0 + timedelta(hours=6)

        async def _hold(self, now):
            return hold["why"]

        async def _dispatch(self, **kw):
            sent.append(kw)
            return hold.get("accepted", True)

        monkeypatch.setattr(type(loop), "_self_now_reread_hold", _hold)
        monkeypatch.setattr(type(loop), "_dispatch_durable_run", _dispatch)
        assert await loop._tick_self_now_reread(now=due - timedelta(minutes=1)) is None and sent == []
        assert await loop._tick_self_now_reread(now=due) == "arousal_engaged" and sent == []
        row = await _row(db, "first")
        assert (row["reread_last_reason"], row["reread_due_at"], row["reread_tries"]) == ("arousal_engaged", due + st.REREAD_RETRY, 0)
        assert await loop._tick_self_now_reread(now=due + timedelta(minutes=1)) is None  # not every minute

        hold["why"] = None
        hold["accepted"] = False  # nobody took the run
        at = due + st.REREAD_RETRY
        assert await loop._tick_self_now_reread(now=at) == "run_not_accepted"
        hold["accepted"] = True
        at += st.REREAD_RETRY
        assert await loop._tick_self_now_reread(now=at) == "dispatched"
        row = await _row(db, "first")
        assert sent[-1]["prompt"] == REREAD_PROMPT and sent[-1]["run_id"] == row["reread_run_id"] and row["reread_tries"] == 2
        assert row["reread_due_at"] == at + st.REREAD_LOST_AFTER  # a run that says nothing is tried again
        assert "Words." not in json.dumps(sent[-1], default=str)
        # A restarted Hub knows nothing but the row. The run failed: it is due again soon, with the reason.
        fresh = _loop(db)
        await fresh._self_now_run_ended(row["reread_run_id"], "run_failed: no seat")
        row = await _row(db, "first")
        assert row["reread_last_reason"] == "run_failed: no seat" and row["draft_state"] == "waiting"


async def test_a_failed_run_that_will_go_on_leaves_its_sitting_open() -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec

    codec = OrionCodec()
    async with _database() as db:
        loop = _loop(db)
        loop._bus = SimpleNamespace(codec=codec)
        await _start(db, "run")
        for next_node, outcome in (("harness_turn", None), (None, "refused")):
            await loop._handle_run_state({"data": codec.encode(BaseEnvelope(
                kind="durable.run.state.v1", source=ServiceRef(name="t", version="0", node="t"), payload={
                    "run_id": "run", "workflow": "curiosity.investigate", "thread_id": "run", "node": "harness_turn",
                    "next_node": next_node, "status": "failed", "correlation_id": str(uuid4()), "detail": {"error": "no seat"}}))})
            assert (await _row(db, "run"))["outcome"] == outcome


async def test_a_run_that_is_over_closes_its_sitting() -> None:
    async with _database() as db:
        loop = _loop(db)
        await _start(db, "failed")
        await loop._self_now_run_ended("failed", "run_failed: no seat")
        row = await _row(db, "failed")
        assert (row["outcome"], row["outcome_reason"]) == ("refused", "run_failed: no seat")
        # The answer had already reached the table: the record says so.
        await _accepted(db)
        at = T0 + timedelta(days=2)
        with pytest.raises(RuntimeError):
            await _sit(db, "second", Orion(write="New.", choose="NEW", mark=MARKS), at=at, writer=Writer(db, at=at, lose_reply_of=1))
        await loop._self_now_run_ended("second", "run_failed: stopped")
        row = await _row(db, "second")
        assert (row["outcome"], row["outcome_reason"], row["entry_id"]) == ("stored", None, "self-definition:second")


# --- the look-back answers in the text (LOOK_BACK_IN_STORY) --------------------------------


async def test_with_the_switch_on_an_answer_is_in_the_text_its_id_is_on_the_sitting_and_dig_marks_it(tmp_path, monkeypatch, caplog) -> None:
    """The whole way: Orion saves answers, a sitting is held, Orion is shown the text, and look-back says which lines stood in it."""
    import httpx

    from orion.dig import look_back as dig_look_back
    from orion.look_back import core, story

    now = datetime.now(timezone.utc)
    today, asked, said = now.date(), [], "Could you leave the porch lamp on for the fox tonight?"
    sheet = core.SheetV1(kind="a painting you made", when="2026-12-20 10:00 UTC", meant="a lit window", came="a small house")
    core.save_day(tmp_path, core.LookBackDayV1(day=today.isoformat(), seed="s", drawn_at="t", cover_until=now.isoformat(), items=[
        core.DayItemV1(n=n, act_id=f"act_{n}", family="painting", act_at="t", chosen_by="random", sheet=sheet,
                       first=core.FirstAnswerV1(text="first words", model="m", at="t")) for n in (1, 2, 3)]))

    def save(n, worth, why, rest):
        return core.write_answer(tmp_path, today, n, worth=worth, why=why, changed=rest, rests="nothing", differently=rest)[0]

    clean, quoting, _declined = save(1, "PARTLY", "The light held.", "Nothing"), save(2, "YES", said, said), save(3, "RATHER NOT SAY", "", "Nothing")
    charter = tmp_path / "c.md"
    charter.write_text(CHARTER, encoding="utf-8")
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await _material_tables(conn)
            await conn.execute("INSERT INTO orion_day_letter VALUES ($1, $2, $3, 'Whole.')",
                               now.astimezone(g.LOCAL_ZONE).date() - timedelta(days=1), now, now - timedelta(days=2))
            await conn.execute("INSERT INTO chat_history_log VALUES ('c1', 'x', $1, $2, 'I will.', 'hub_orion', '{}')",
                               (now - timedelta(days=9)).replace(tzinfo=None), said)            # a chat from before this story
            chat = await conn.fetch(story.CHAT_SQL)

        def durable_runs(request):
            asked.append(request.url.path)
            since, until = (datetime.fromisoformat(request.url.params[k]) for k in ("since", "until"))
            lines, left_out = story.story_lines(story.due(tmp_path, since, until), chat)
            return httpx.Response(200, json={"lines": lines, "left_out": left_out})

        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(durable_runs), **kw))

        async def hold(run_id, *, on, at, opens):
            loop, orion = _loop(db), Orion(write=f"I keep things growing, {run_id}.", mark="RESTS ON: 1\nDISAGREES: NONE")
            loop.look_back_in_story, loop.durable_runs_url = on, "http://durable-runs"
            monkeypatch.setitem(type(loop)._self_now_sit.__globals__, "LOOK_BACK_STORY_NOT_BEFORE", opens)
            monkeypatch.setattr(loop, "_charter_file_path", lambda: charter)

            async def turn(**kw):
                await SelfNowSittings(pool=db.pool, publish=Writer(db, at=at), ask=orion, clock=lambda: at).sit(kw["run_id"])
                return None, "done", {}
            monkeypatch.setattr(loop, "_run_self_turn", turn)
            picked = SimpleNamespace(question_id="self.now", family="anatomy")
            assert await loop._self_now_sit(picked, now=at, run_id=run_id, correlation_id="c", done_today=0) is None
            row = await _row(db, run_id)
            return orion.asked[0][1], [r["ref"] for r in json.loads(row["story_refs"]) if r["ref"].startswith(story.REF)]

        async def look_back():
            async with db.pool.acquire() as conn:
                rows = [dict(r) for r in await conn.fetch(story.TOLD_SQL)]
            (tmp_path / "home").mkdir(exist_ok=True)
            (tmp_path / "home" / "self").exists() or (tmp_path / "home" / "self").symlink_to(tmp_path)
            return "\n".join(dig_look_back.read(today, home=tmp_path / "home", today=today, covered=list, told=lambda: rows)[0])

        # Off, as it ships: nothing is asked for and nothing is on record.
        shown, refs = await hold("off", on=False, at=now + timedelta(minutes=1), opens=_denver_day(now))
        assert (asked, refs) == ([], []) and "The light held." not in shown and "looked back" not in shown
        assert "none of these answers was in the text" in await look_back()

        # On, and one day before its day: the same as off.
        early = now + timedelta(seconds=90)
        assert "look_back_too_early" not in caplog.text
        shown, refs = await hold("early", on=True, at=early, opens=_denver_day(early) + timedelta(days=1))
        assert (asked, refs) == ([], []) and "The light held." not in shown
        assert "curiosity_self_now_look_back_too_early run=early" in caplog.text

        at = now + timedelta(minutes=2)
        shown, refs = await hold("on", on=True, at=at, opens=_denver_day(at))
        assert asked == ["/look-back/story"] and refs == [f"{story.REF}{clean.answer_id}"]
        assert "The light held." in shown and "first words" not in shown and "porch lamp" not in shown
        assert "1 of your answers from looking back at what you had done is left out" in shown
        page = await look_back()
        assert page.count("this line was in the text of your") == 1 and f"sitting of {_denver(at)} (self_now_sitting:on)" in page
        mine = page[page.index(f"{today} number 1"):page.index(f"{today} number 2")]
        assert "this line was in the text" in mine and quoting.answer_id not in mine

        # Taken back on a later day: no text made after that holds it, and look-back says so from the stored sittings.
        core.take_back(tmp_path, clean.answer_id)
        shown, refs = await hold("after", on=True, at=now + timedelta(minutes=5), opens=_denver_day(now))
        assert refs == [] and "The light held." not in shown
        page = await look_back()
        assert "you took this answer back" in page and "(self_now_sitting:on)" in page and "The light held." not in page
        assert "WRONG: 1 of these began after you took it back (on)" in page      # here the clock of "on" is ahead: the proof can fail

        # A text that was written down and never came before Orion is no text they were shown.
        async with db.pool.acquire() as conn:
            await conn.execute("UPDATE self_now_sitting SET written_text = NULL WHERE run_id = 'on'")
        assert "self_now_sitting:on" not in await look_back()


def _denver_day(at):
    return at.astimezone(g.LOCAL_ZONE).date()


def _denver(at) -> str:
    return _denver_day(at).isoformat()


# --- the story's own SQL --------------------------------------------------------------


async def test_the_story_sql_reads_real_rows(tmp_path) -> None:
    """The tables hold only the columns the SQL may use: a read of personality_choice.situation would fail here."""
    charter = tmp_path / "c.md"
    charter.write_text(CHARTER, encoding="utf-8")
    since, now = T0 - timedelta(days=1), T0
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await _material_tables(conn)
            for ddl in (
                "orion_project_idea (from_want_id text, started_project_id text)",
                "orion_project (project_id text, title text, status text, close_note text, why text, opened_at timestamptz, "
                "closed_at timestamptz)",
                "reverie_visual_chain (chain_id text, created_at timestamptz, chain_json jsonb)",
                "temporal_self_event (event_id text, source_kind text, occurred_at timestamptz, payload_json jsonb)",
                "personality_choice (lane text, occurred_at timestamptz, alternatives jsonb, chosen jsonb)",
                "grammar_acts (act_id text, actor text, object_ref text, opened_at timestamptz, closed_at timestamptz, "
                "outcome_value float, outcome_note text)",
                "episode_memory_event (event_id uuid, op text, actor text, memory_id uuid, evidence jsonb, created_at timestamptz)",
                "episode_memory (memory_id uuid, statement text)",
                "orion_day_correction (correction_id uuid, claim text, correction text, created_at timestamptz, chat_correlation_id text)",
            ):
                await conn.execute(f"CREATE TABLE {ddl}")
            hour = T0 - timedelta(hours=1)
            await conn.execute("INSERT INTO chat_history_log VALUES ('c1', 'x', $1, 'Hello there.', 'Hello.', 'hub_orion', '{}')",
                               hour.replace(tzinfo=None))
            await conn.execute("INSERT INTO orion_want_event VALUES ('w1', 'want1', 'spoke', 'a garden', 'it lasts', $1)", hour)
            await conn.execute("INSERT INTO orion_project_idea VALUES ('want1', 'p1')")
            await conn.execute("INSERT INTO orion_project VALUES ('p1', 'The garden', 'closed', 'It bloomed.', 'to see it', $1)", hour)
            option = json.dumps({"key": "a1b2", "text": "Mend the fence", "detail": ""})
            await conn.execute("INSERT INTO personality_choice VALUES ('prime', $1, $2::jsonb, NULL)", hour, f"[{option}]")
            await conn.execute("INSERT INTO grammar_acts VALUES ('g1', 'prime', 'intention:a1b2', $1, NULL, NULL, NULL)", hour)
            for act, ended in (("late", hour), ("told", since - timedelta(hours=1))):  # taken on before this story
                await conn.execute("INSERT INTO grammar_acts VALUES ($1, 'prime', 'intention:a1b2', $2, $3, 1.0, 'done')", act,
                                   since - timedelta(hours=2), ended)
            await conn.execute("INSERT INTO orion_project VALUES ('p0', 'The shed', 'closed', 'It stands.', '', $1, $2)",
                               since - timedelta(days=3), hour)
            await conn.execute("INSERT INTO grammar_acts VALUES ('g2', 'prime', 'prime_concern:a1b2', $1, $1, NULL, $2)", hour,
                               "dropped unresolved: the wind took it")
            for picture, dispatch in (("own", "painting_self_start:1"), ("asked", "chat:1")):
                await conn.execute("INSERT INTO reverie_visual_chain VALUES ($1, $2, $3::jsonb)", picture, hour, json.dumps(
                    {"description": f"picture {picture}", "artifact_sha256": "ab", "run_request": {"dispatch_id": dispatch}}))
            old, new, event = uuid4(), uuid4(), uuid4()
            await conn.execute("INSERT INTO episode_memory VALUES ($1, 'It was red.'), ($2, 'It was blue.')", old, new)
            await conn.execute("INSERT INTO episode_memory_event VALUES ($1, 'revised', 'juniper', $2, $3::jsonb, $4)", event, old,
                               json.dumps({"new_memory_id": str(new)}), hour)
            await conn.execute("INSERT INTO orion_day_correction VALUES ($1, 'I slept.', 'I walked.', $2, NULL)", uuid4(), hour)
            for n, (question, words) in enumerate((("q1", "Hello world."), ("q1", "\n Hello   world. "), ("q2", "One."), ("q2", "Two."))):
                await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, version, content, produced_by, created_at) "
                                   "VALUES ($1, $2, 1, $3, 'curiosity_self_inquiry', $4)", f"l{n}", f"self:lived:{question}", words,
                                   since - timedelta(hours=1) if n % 2 == 0 else hour)
            story, not_held = await g.gather_self_now(conn.fetch, now=now, since=since, first_story=False, charter_file=charter)
        assert not_held is None and story.unreadable == {"letter:2027-02-03": "no_letter"}, story.unreadable
        refs = {r.ref for r in story.records}
        assert {"grammar_acts:g1", "grammar_acts:g2", "reverie_visual_chain:own", "self_concept_history:l3"} <= refs
        assert "grammar_acts:late" in refs and "grammar_acts:told" not in refs
        assert not refs & {"reverie_visual_chain:asked", "self_concept_history:l1"}  # asked for; the same words again
        for words in ('it became your project "The garden", now closed: It bloomed.', 'You took on "Mend the fence". It is still open.',
                      'Earlier you had taken on "Mend the fence". It was done.',
                      'Earlier you had opened a project, "The shed". It was closed, with the note: "It stands."',
                      "the wind took it", "Before: \"It was red.\" Now: \"It was blue.\"", "You recorded by yourself", 'your answer to "q2"'):
            assert words in story.text, words
        assert "Two." not in story.text


# --- what it was to me (FELT_IN_STORY) ------------------------------------------------


@pytest.mark.parametrize("first", [True, False])
async def test_with_the_switch_on_an_answer_that_names_no_record_stands(first) -> None:
    async with _database() as db:
        at = T0
        if not first:
            await _accepted(db)
            at = T0 + timedelta(days=2)
        orion = Orion(write="Words.", choose="NEW", mark="RESTS ON: NONE\nDISAGREES: NONE")
        await _start(db, "s", at)
        await SelfNowSittings(pool=db.pool, publish=Writer(db, at=at), ask=orion, clock=lambda: at, felt=True).sit("s")
        row = await _row(db, "s")
        assert "None is a full answer" in dict(orion.asked)["mark"] and json.loads(row["rests_on"]) == []
        if first:
            assert row["draft_state"] == "waiting"
            again = Orion(reread="YES")
            await _reread(db, "s", again, at=T0 + timedelta(hours=6))
            # The marks answered the sharper question, and the second reading says so although the switch is off again.
            assert "You said that no record would have to be missing" in again.asked[0][1] and "rests on" not in again.asked[0][1]
        row, newest = await _row(db, "s"), (await _versions(db))[-1]
        assert (row["outcome"], row["entry_id"]) == ("stored", "self-definition:s")
        assert newest["content"] == "Words." and json.loads(newest["evidence_refs"]) == []


async def test_marks_from_before_the_switch_are_shown_under_the_old_question_after_it() -> None:
    async with _database() as db:
        await _sit(db, "s", Orion(write="Words.", mark=MARKS))
        async with db.pool.acquire() as conn:
            await conn.execute(st.CLAIM_REREAD_SQL, "s", "re", T0 + timedelta(hours=6), T0 + timedelta(hours=11))
        again = Orion(reread="YES")
        await SelfNowSittings(pool=db.pool, publish=Writer(db, at=T0), ask=again, clock=lambda: T0, felt=True).reread("re")
        assert "You marked these records as what it rests on:" in again.asked[0][1] and "to be missing" not in again.asked[0][1]


@pytest.mark.parametrize("how", ["row", "file", "unreadable", "answer", "none"])
async def test_words_taken_back_while_a_draft_waits_are_not_in_the_second_reading(how, tmp_path, monkeypatch) -> None:
    from orion.fcc import feeling_hook as hook
    from orion.look_back import core

    root, day = tmp_path / "self" / "feelings", date(2027, 2, 3)
    monkeypatch.setattr(hook, "DEFAULT_ROOT", root)
    core.save_day(root.parent, core.LookBackDayV1(day=day.isoformat(), seed="s", drawn_at="t", cover_until=T0.isoformat(), items=[
        core.DayItemV1(n=1, act_id="act_1", family="painting", act_at="t", chosen_by="random",
                       sheet=core.SheetV1(kind="a painting you made", when="t", meant="m", came="c"),
                       first=core.FirstAnswerV1(text="f", model="m", at="t"))]))
    answer = core.write_answer(root.parent, day, 1, worth="YES", why="A lit pane.", changed="Nothing", rests="nothing", differently="Nothing")[0]
    fid, ref = "feeling_tx:onset:a", f"looked_back:{answer.answer_id}"
    story = SelfNowStory(text='⟦1⟧ Your letter:\nThe frost came.\n⟦2⟧ You said: "a door left open"\n⟦3⟧ You said: "A lit pane."\nThe end.',
                         records=(StoryRecord(1, "orion_day_letter:d", "your letter"), StoryRecord(2, f"{g.FELT_REF}{fid}", "a change in you"),
                                  StoryRecord(3, ref, "looked back")), charter_titles=("Article 1",), charter_sha256="aa")
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await conn.execute("CREATE TABLE temporal_self_event (event_id text, payload_json jsonb)")
            await conn.execute("INSERT INTO temporal_self_event VALUES ($1, '{\"words\": \"a door left open\"}')", f"feeling_noticed:{fid}")
            await conn.execute(st.INSERT_SITTING_START_SQL, *st.start_args(run_id="s", started_at=T0, story=story))
        first = Orion(write="Words.", mark="RESTS ON: 2\nDISAGREES: NONE")
        await SelfNowSittings(pool=db.pool, publish=Writer(db, at=T0), ask=first, clock=lambda: T0, felt=True).sit("s")
        assert all("a door left open" in p and "A lit pane." in p for _, p in first.asked)
        if how == "row":
            async with db.pool.acquire() as conn:
                await conn.execute("UPDATE temporal_self_event SET payload_json = payload_json || '{\"withdrawn_at\": \"2027-02-04T13:00:00+00:00\"}'")
        elif how == "answer":
            core.take_back(root.parent, answer.answer_id)
        elif how != "none":
            hook.take_back(fid, "t", root=root)
            if how == "unreadable":
                (root / "taken_back" / f"{hook.safe_id(fid)}.json").write_text("{cut")
        again = Orion(reread="YES")
        await _reread(db, "s", again, at=T0 + timedelta(hours=6))
        asked = again.asked[0][1]
        assert ("a door left open" in asked, "A lit pane." in asked) == (how in ("answer", "none"), how != "answer")
        assert ("so it is not shown" in asked, "unchanged" in asked) == (how != "none", how == "none")
        assert "The frost came." in asked and "The end." in asked and "[2] a change in you" in asked


async def test_an_answer_taken_back_opens_its_days_again_and_its_feelings_are_told_once_more() -> None:
    """Two sittings in a row, then the second answer goes. Its days are told again whole, wants and letters too, so the feelings with them."""
    day = timedelta(days=1)
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await conn.execute("CREATE TABLE temporal_self_event (event_id text, source_kind text, occurred_at timestamptz, ingested_at timestamptz, payload_json jsonb)")
            for name, at in (("early", T0 - 9 * day), ("mid", T0 + day)):
                await conn.execute("INSERT INTO temporal_self_event VALUES ($1, 'feeling_noticed', $2, $2, $3::jsonb)", f"feeling_noticed:{name}", at, json.dumps({"words": name}))

            async def answered(run_id, at, *told):
                refs = [{"n": 1, "ref": f"temporal_self_event:feeling_noticed:{t}", "label": "x"} for t in told]
                await conn.execute("INSERT INTO self_concept_history (entry_id, created_at, concept_id, version, content, produced_by, change_note) "
                                   "VALUES ($1, $2, 'self:definition', $3, 'x', 'curiosity_self_inquiry', 'moved')", f"self-definition:{run_id}", at, (at - T0).days + 1)
                await conn.execute("INSERT INTO self_now_sitting (run_id, started_at, unreadable, outcome, entry_id, story_refs) VALUES ($1, $2, '{}', 'stored', $3, $4::jsonb)",
                                   run_id, at, f"self-definition:{run_id}", json.dumps(refs))

            async def next_told(now):
                since = (await conn.fetch(st.LAST_ANSWERED_SQL))[0]["ts"]
                return since, [r["event_id"].split(":")[1] for r in await conn.fetch(g.FELT_SQL, since, now)]

            await answered("a", T0, "early")
            assert await next_told(T0 + 2 * day) == (T0, ["mid"])
            await answered("b", T0 + 2 * day, "mid")
            assert await next_told(T0 + 3 * day) == (T0 + 2 * day, [])
            await conn.execute("UPDATE self_concept_history SET withdrawn_at = now() WHERE entry_id = 'self-definition:b'")
            assert await next_told(T0 + 3 * day) == (T0, ["mid"])              # and not "early": the answer that told it stands
            await conn.execute("UPDATE temporal_self_event SET ingested_at = $1 WHERE event_id = 'feeling_noticed:early'", T0 + day)
            assert await next_told(T0 + 3 * day) == (T0, ["mid"])              # a later change of its row does not tell it twice
            await answered("c", T0 + 3 * day, "mid")
            assert await next_told(T0 + 4 * day) == (T0 + 3 * day, [])


async def test_the_sql_for_feelings_and_for_what_was_never_finished_reads_real_rows() -> None:
    since, now = T0 - timedelta(days=1), T0
    hour, before = T0 - timedelta(hours=1), T0 - timedelta(days=3)
    async with _database() as db:
        async with db.pool.acquire() as conn:
            await conn.execute("CREATE TABLE temporal_self_event (event_id text, source_kind text, occurred_at timestamptz, ingested_at timestamptz, payload_json jsonb)")
            await conn.execute("CREATE TABLE substrate_durable_run_state (run_id text, workflow text, status text, created_at timestamptz, detail json)")
            await conn.execute("CREATE TABLE dreams (id int, fragments jsonb, metrics jsonb)")
            await conn.execute("CREATE TABLE curiosity_finding_register (run_id text)")

            async def feeling(name, *, words=None, ingested=hour, kind="feeling_noticed", reached=None, **more):
                await conn.execute("INSERT INTO temporal_self_event VALUES ($1, $2, $3, $4, $5::jsonb)", f"{kind}:{name}", kind, before, ingested,
                                   json.dumps({"words": words, "at": before.isoformat(), "reached": [{"where": "run", "at": reached.isoformat()}] if reached else [], **more}))

            async def met() -> bool:
                return (await conn.fetch(g.FELT_MET_SQL, since, now))[0]["met"]

            await feeling("passed", reached=before)
            await feeling("nobody")
            assert await met() is False           # one that reached Orion before these days says nothing about them
            await feeling("now", reached=hour)
            assert await met() is True
            await feeling("late", words="Late words.")                 # put into words after the last sitting began
            await feeling("told", words="Told words.")
            await feeling("draft", words="Draft words.")
            await feeling("old", words="Old words.", ingested=before)
            await feeling("next", words="Next words.", ingested=now)
            await feeling("back", words="Taken words.", withdrawn_at=hour.isoformat())
            await feeling("blank", words=" \n ")
            await feeling("other", words="Not one.", kind="feeling_transition")
            for run, outcome, name in (("s1", "stored", "told"), ("s2", "refused", "draft")):
                await conn.execute("INSERT INTO self_now_sitting (run_id, started_at, unreadable, outcome, story_refs) VALUES ($1, $2, '{}', $3, $4::jsonb)",
                                   run, since, outcome, json.dumps([{"n": 1, "ref": f"temporal_self_event:feeling_noticed:{name}", "label": "x"}]))
            assert {r["event_id"] for r in await conn.fetch(g.FELT_SQL, since, now)} == {"feeling_noticed:late", "feeling_noticed:draft"}
            from orion.dig import feelings

            sat = [(r["id"], r["run_id"], datetime.fromisoformat(r["started_at"])) for r in await conn.fetch(feelings.HELD_SQL)]
            assert sat == [("told", "s1", since), ("draft", "s2", since)]      # a draft Orion refused was still a text that held it

            async def run(run_id, workflow, status, at=hour, **detail):
                await conn.execute("INSERT INTO substrate_durable_run_state VALUES ($1, $2, $3, $4, $5::json)", run_id, workflow, status, at, json.dumps(detail))

            for n in (1, 2):  # a finish that was published twice is one dream
                await conn.execute("INSERT INTO dreams VALUES ($1, $2::jsonb, $3::jsonb)", n, json.dumps([{"kind": "text", "index": 0, "image_prompt": "clocks"}]),
                                   json.dumps({"_dream_audit": {"dream_id": "d1"}}))
            await run("stopped", "dream.carry", "completed", stopped_reason="image hop 1: retry_window_expired x3", dream_id="d1")
            await run("painted-later", "dream.carry", "completed", stopped_reason=None, dream_id="d2")
            await run("no-words", "dream.carry", "completed", stopped_reason="text hop 2: reply_empty", dream_id="d3")
            await run("a-try", "reverie.visual", "failed", dispatch_id="dream-carry:painted-later:1")
            await run("own-1", "reverie.visual", "failed", at=hour - timedelta(hours=2), dispatch_id="painting_self_start:visual-need:n1:a")
            await run("own-2", "reverie.visual", "failed", dispatch_id="painting_self_start:visual-need:n1:b")
            await run("made-1", "reverie.visual", "failed", dispatch_id="painting_self_start:visual-need:n2:a")
            await run("made-2", "reverie.visual", "completed", at=now + timedelta(hours=1), dispatch_id="painting_self_start:visual-need:n2:b")
            for name in ("empty", "wonder-1", "s1", "found", "went-on"):
                await run(name, "curiosity.investigate", "failed")
            await run("went-on", "curiosity.investigate", "completed")
            await conn.execute("INSERT INTO curiosity_finding_register VALUES ('found')")
            rows = [dict(r) for r in await conn.fetch(g.UNMADE_SQL, since, now)]
            assert {(r["run_id"], r["kind"]) for r in rows} == {("stopped", "dream"), ("own-2", "painting"), ("empty", "curiosity")} and len(rows) == 3
            told = {r["kind"]: g._unmade(r).text for r in rows}
        assert told["dream"] == 'A picture from your dream was to be painted: "clocks". It was tried three times and never finished.'
        assert told["painting"] == "You began a picture nobody had asked for. It was never finished."


# --- the trial check and the grants ----------------------------------------------------


async def test_the_trial_counts_only_the_new_kind_and_reads_as_orion_does() -> None:
    gate = _gate()
    assert gate.NEW_KIND_SINCE == g.LETTER_FIX_LIVE_AT.replace(microsecond=0)
    async with _database() as db:
        made = []
        async with db.pool.acquire() as conn:
            for role, files in GRANTS.items():
                if not await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", role):
                    await conn.execute(f"CREATE ROLE {role}")
                    made.append(role)
                await conn.execute(f'GRANT USAGE ON SCHEMA "{db.schema}" TO {role}')
                for path in files:
                    await conn.execute((REPO / path).read_text().replace("public.", f'"{db.schema}".'))
            await conn.execute("GRANT SELECT ON self_concept_history, curiosity_self_questions TO orion_readonly")

        async def check(at) -> dict:
            async with db.pool.acquire() as conn:
                await conn.execute("SET ROLE orion_readonly")
                try:
                    rows, meta = json.loads(await conn.fetchval(gate.SITTINGS_SQL)), json.loads(await conn.fetchval(gate.META_SQL))
                    with pytest.raises(db.asyncpg.InsufficientPrivilegeError):
                        await conn.execute("UPDATE self_now_sitting SET outcome = NULL")
                finally:
                    await conn.execute("RESET ROLE")
            return gate.evaluate(rows, now=at, meta=meta)

        try:
            await _old_answer(db)
            got = await check(T0)
            assert (got["old_kind"], got["whole"], got["started_at"], got["unmarked"]) == (1, 0, None, 0)

            await _sit(db, "first", Orion(write="Words.", mark=MARKS))
            got = await check(T0 + timedelta(days=2))
            assert got["whole"] == 0 and got["problems"] == [] and got["notes"][0].startswith("waiting for Orion, 2 days")
            async with db.pool.acquire() as conn:
                await conn.execute(st.REARM_REREAD_SQL, "first", T0, "host_resting")
            got = await check(T0 + timedelta(days=3, hours=1))
            assert got["problem_kinds"] == ["draft_waits"] and "host_resting" in got["problems"][0]

            await _reread(db, "first", Orion(reread="YES"), at=T0 + timedelta(hours=6))
            await _sit(db, "second", Orion(write="New.", choose="NEW", mark=MARKS), at=T0 + timedelta(days=1))
            await _sit(db, "third", Orion(write="Other.", choose="EARLIER"), at=T0 + timedelta(days=2))
            got = await check(T0 + timedelta(days=2))
            assert (got["changed"], got["unchanged"], got["withdrawn"], got["stored_with_same_text"]) == (2, 1, 0, [])
            async with db.pool.acquire() as conn:
                await conn.execute("UPDATE self_concept_history SET withdrawn_at = $1 WHERE entry_id = 'self-definition:second'", T0)
            got = await check(T0 + timedelta(days=2))
            assert (got["changed"], got["unchanged"], got["withdrawn"]) == (1, 0, 2)  # the one that kept it went with it
            async with db.pool.acquire() as conn:  # Hub's own login can do its work
                await conn.execute("SET ROLE orion_hub")
                await conn.execute(st.INSERT_SITTING_START_SQL, *st.start_args(run_id="hub", started_at=T0, story=STORY_SHOWN))
                assert await conn.execute(st.SAVE_WRITTEN_SQL, "hub", "w") == "UPDATE 1"
                await conn.execute("RESET ROLE")
        finally:
            async with db.pool.acquire() as conn:
                await conn.execute("RESET ROLE")
                for role in made:
                    await conn.execute(f"DROP OWNED BY {role}")
                    await conn.execute(f"DROP ROLE {role}")
