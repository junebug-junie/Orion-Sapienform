"""Somebody Orion opened, on real Postgres: what they say, the day to look again, a corrected camera name and an ended exchange reach Prime's
list as one line each (app/someone_life.py, inside app/want_life.py). Every name here is invented.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_want_life_postgres import H, M, POND, T, World, pytestmark, with_db  # noqa: E402, F401

from app.someone_life import SomeoneLife  # noqa: E402
from app.want_life import WantLifeLoop  # noqa: E402
from orion.prime.hunger import event_horizon_needs  # noqa: E402
from orion.prime.someone import shows_someone  # noqa: E402
from orion.prime.state import PrimeStateV1  # noqa: E402

D = timedelta(days=1)
SAM, VESH, CAM = "person-sam", "person-vesh", "person-cam"
FILES = ["person_record_v1", "person_merge_v1", "vision_visit_belief_v1", "prime_thought_attention_v1", "prime_presence_v1", "prime_thought_attention_reads_v1",
         "prime_thought_attention_wants_v1", "orion_someone_v1"]


class Town(World):
    def __init__(self, pool, **kw):
        self.looked, self.goes_out = [], True
        super().__init__(pool, someone=SomeoneLife(self._publish), **kw)

    async def _publish(self, event):
        if self.goes_out:
            self.looked.append(event)
            await self.act(event.person_id, "looked", event.at, look_on=event.look_on, event_id=event.event_id, turn="")
        return self.goes_out

    async def people(self):
        await self.files(*[f"manual_migration_{f}.sql" for f in FILES])
        for pid, name in ((SAM, "Sam Quill"), (VESH, "Vesh")):
            await self.sql("INSERT INTO person (person_id, display_name, role, status, kind, opened_by, said_name) VALUES (%s, '', 'other', 'met', 'human', 'orion', %s)", pid, name)
        await self.sql("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('l1', %s, 'handle', 'reddit:samq', 'orion')", SAM)

    async def act(self, pid, action, at, *, because="", cites=(), event_id=None, turn="corr-act", **kw):
        self.n += 1
        eid = event_id or f"someoneev_{self.n:012x}"
        row = {"event_id": eid, "person_id": pid, "action": action, "because": because, "cites": json.dumps(list(cites)), "at": at, "turn_corr": turn,
               "stored_at": at, **kw}
        await self.sql(f"INSERT INTO orion_someone_event ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})", *row.values())
        return eid

    async def matters(self, pid=SAM, at=T, ref="chat_history_log:first", kind="exchange", **kw):
        return await self.act(pid, "matters", at, because="they asked what I would keep", cites=[{"kind": kind, "ref": ref, **kw.pop("cite", {})}],
                              look_on=kw.pop("look_on", at + 28 * D), **kw)

    async def ask(self, pid=SAM, at=T + M, owes="them", kind="question", words="did you sleep on the boat"):
        return await self.act(pid, "asked", at, owes=owes, open_kind=kind, words=words)

    async def said(self, cid, at, speaker=SAM, words="yes, the whole night", corr=None):
        await self.sql("INSERT INTO chat_history_log (id, correlation_id, prompt, created_at, speaker) VALUES (%s, %s, %s, %s::timestamptz AT TIME ZONE 'UTC', %s)",
                       cid, corr or f"corr-{cid}", words, at, speaker)

    async def brought(self, cid, at, *parts, own="look at this"):
        """Juniper's line with other people's words, as Hub stores it. A part: (platform, handle, words, text)."""
        from orion.schemas.carried import CARRIED_KEY, carried_from_page

        await self.said(cid, at, speaker="juniper", words=own)
        page = {"parts": [dict(zip(("platform", "handle", "words", "text"), p)) for p in parts]}
        await self.sql("UPDATE chat_history_log SET client_meta = %s::jsonb WHERE id = %s",
                       json.dumps({CARRIED_KEY: carried_from_page(page, own_words=own).model_dump(mode="json")}), cid)

    async def offers(self, reason=None):
        got = await self.sql("SELECT * FROM orion_someone_offer ORDER BY offered_at, offer_id")
        return [o for o in got if reason in (None, o["reason"])]

    async def thought(self, at, *refs):
        """A thought that had its list. ``refs``: the lines on it."""
        self.n += 1
        await self.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, event_refs) VALUES (%s, %s, 'x', %s)", f"th{self.n}", at, list(refs))


def run(fn, *, people=True, **kw):
    async def go(pool):
        w = Town(pool, **kw)
        await w.setup()
        if people:
            await w.people()
        await fn(w)
    with_db(go)


def test_before_the_migration_the_wants_go_on_without_it():
    async def go(w):
        await w.held()
        await w.talk("new", T + H)
        await w.tick(T + 20 * H)
        assert w.loop.someone.state == "waiting_for_tables" and len(await w.sql("SELECT * FROM orion_want_offer")) == 1
        assert w.loop.health()["someone"]["state"] == "waiting_for_tables"
    run(go, people=False)


def test_what_they_say_while_something_is_open_reaches_primes_list_once_and_wakes_prime():
    async def go(w):
        await w.matters()
        await w.said("unasked", T + H)                              # nothing open yet, and it is not news about a question
        await w.ask(at=T + 2 * H)
        await w.tick(T + 3 * H)
        assert await w.offers("answer") == []
        await w.said("reply", T + 5 * H, speaker="reddit:samq")      # a handle at a door, resolved to them by the reader
        await w.tick(T + 6 * H)
        (o,) = await w.offers("answer")
        assert o["cause_ref"] == "chat_history_log:reply" and o["person_id"] == SAM
        assert 'Sam Quill said: "yes, the whole night"' in o["label"] and "did you sleep on the boat" in o["label"]
        ref = f"someone:{SAM}:{o['offer_id']}"
        (line,) = [x for x in await w.menu() if x.event_ref == ref]
        assert line.family == "someone.offer" and line.label == o["label"] and shows_someone([ref])
        (drive,) = event_horizon_needs(PrimeStateV1(), w.now, {"wants": [line.model_dump(mode="json")]})
        assert ref in drive[2]
        await w.tick(T + 7 * H)
        assert len(await w.offers("answer")) == 1
        # stored rows, traced by id: offer -> cause row -> who said it -> the person -> the open question
        got = await w.sql("SELECT c.speaker, l.person_id, e.words FROM orion_someone_offer o JOIN chat_history_log c ON o.cause_ref = 'chat_history_log:' || c.id"
                          " JOIN person_link l ON l.source_ref = c.speaker JOIN orion_someone_event e ON e.person_id = o.person_id AND e.action = 'asked'")
        assert got == [{"speaker": "reddit:samq", "person_id": SAM, "words": "did you sleep on the boat"}]
    run(go)


def test_an_answer_that_juniper_brought_reaches_primes_list_once_under_their_own_name():
    async def go(w):
        await w.matters()
        await w.ask()
        await w.brought("m1", T + 2 * H, ("reddit", "samq", "summary", "Sam more or less said yes"), ("reddit", "other", "own", "no idea"))
        await w.tick(T + 4 * H)
        assert await w.offers("answer") == []                            # a summary of theirs, and somebody else's words
        await w.brought("m2", T + 5 * H, ("reddit", "other", "own", "still no idea"), ("reddit", "samq", "own", "yes, the whole night on deck"))
        await w.tick(T + 6 * H)
        (o,) = await w.offers("answer")
        assert o["cause_ref"] == "carried_part:corr-m2#2" and 'Sam Quill said: "yes, the whole night on deck" (Juniper brought it)' in o["label"]
        await w.thought(T + 6 * H + M, f"someone:{SAM}:{o['offer_id']}")
        for h in (31, 60, 90):                                           # told is told, although the id of a part has a "#" in it
            await w.tick(T + h * H)
        assert len(await w.offers("answer")) == 1 and w.loop.someone.totals["answer"] == 1
    run(go)


def test_a_brought_answer_that_prime_was_never_shown_comes_again():
    async def go(w):
        await w.matters()
        await w.ask()
        await w.brought("m1", T + 2 * H, ("reddit", "samq", "own", "yes, the whole night"))
        await w.tick(T + 4 * H)
        await w.tick(T + 60 * H)
        assert [o["cause_ref"] for o in await w.offers("answer")] == ["carried_part:corr-m1#1", "carried_part:corr-m1#1~2"]
        # An act that cites the part answers the line, whichever time it came.
        await w.act(SAM, "still", T + 61 * H, because="it holds", cites=[{"kind": "carried", "ref": "carried_part:corr-m1#1"}], look_on=T + 40 * D)
        w.now = T + 61 * H + M
        assert not [x for x in await w.menu() if x.family == "someone.offer"]
    run(go)


def test_words_brought_in_the_turn_orion_wrote_about_them_are_no_news():
    async def go(w):
        await w.matters()
        await w.ask()
        await w.brought("m1", T + 2 * H, ("reddit", "samq", "own", "yes, the whole night"))
        await w.act(SAM, "still", T + 2 * H + M, because="they came back to it", look_on=T + 30 * D, turn="corr-m1")
        await w.tick(T + 4 * H)
        assert await w.offers("answer") == []
    run(go)


def test_somebody_nobody_opened_is_offered_when_juniper_brings_their_words():
    async def go(w):
        await w.brought("m1", T, ("reddit", "fenn", "summary", "fenn disagreed"), ("reddit", "Tarn", "own", "what do you keep?"))
        await w.tick(T + 2 * H)
        (o,) = await w.offers("exchange")
        assert (o["person_id"], o["speaker"], o["cause_ref"]) == (None, "reddit:Tarn", "carried_part:corr-m1#2")
        assert o["label"].startswith('Juniper brought words of reddit:Tarn: "what do you keep?" | you can open them')
        await w.tick(T + 5 * H)
        assert len(await w.offers("exchange")) == 1
    run(go)


@pytest.mark.parametrize("end", ["let_go", "did_not_survive"])
def test_after_the_end_their_words_no_longer_win_attention(end):
    async def go(w):
        await w.matters()
        await w.ask()
        await w.act(SAM, end, T + H, because="it was only the boat")
        await w.said("reply", T + 2 * H)
        await w.tick(T + 3 * H)
        assert await w.offers("answer") == []
    run(go)


def test_an_answered_question_and_somebody_who_does_not_matter_bring_nothing():
    async def go(w):
        await w.matters()
        q = await w.ask()
        await w.ask(VESH)                                            # asked, and never marked as mattering
        await w.act(SAM, "answered", T + 2 * H, closes_event_id=q, cites=[{"kind": "exchange", "ref": "chat_history_log:first"}])
        await w.said("a", T + 3 * H)
        await w.said("b", T + 3 * H, speaker=VESH)
        await w.tick(T + 4 * H)
        assert await w.offers("answer") == []
    run(go)


def test_the_day_to_look_again_is_asked_and_silence_is_stored_only_when_prime_saw_it():
    async def go(w):
        await w.matters(look_on=T + 10 * D)
        await w.thought(T - D)                                       # the records begin before the offer
        await w.tick(T + 9 * D)
        assert await w.offers() == []
        await w.tick(T + 10 * D + H)
        (o,) = await w.offers("review")
        assert "they asked what I would keep" in o["label"]
        await w.thought(T + 11 * D, "want:other")                    # a list without the line
        await w.tick(T + 12 * D + 2 * H)
        assert w.looked == [] and len(await w.offers("review")) == 2  # not shown, so it is asked again and nothing is stored
        again = (await w.offers("review"))[-1]
        assert again["cause_ref"].endswith("~2")
        await w.thought(T + 13 * D, f"someone:{SAM}:{again['offer_id']}")
        w.goes_out = False
        await w.tick(T + 15 * D)
        assert w.loop.someone.totals["looked"] == 0                  # not sent, not claimed
        w.goes_out = True
        await w.tick(T + 15 * D + H)
        (e,) = w.looked
        assert e.action == "looked" and e.person_id == SAM and e.look_on == T + 15 * D + H + 28 * D
        await w.tick(T + 16 * D)
        assert len(w.looked) == 1 and len(await w.offers("review")) == 2
        await w.tick(T + 44 * D)
        assert len(await w.offers("review")) == 3                    # and the day comes round
    run(go)


def test_an_act_is_the_answer_to_the_review():
    async def go(w):
        await w.matters(look_on=T + 10 * D)
        await w.tick(T + 10 * D + H)
        (o,) = await w.offers("review")
        await w.thought(T + 10 * D + 2 * H, f"someone:{SAM}:{o['offer_id']}")
        assert [x.event_ref for x in await w.menu()] == [f"someone:{SAM}:{o['offer_id']}"]
        await w.act(SAM, "still", T + 10 * D + 3 * H, look_on=T + 39 * D)
        assert await w.menu() == []                                  # answered, so the line goes
        await w.tick(T + 13 * D)
        assert w.looked == [] and len(await w.offers("review")) == 1
    run(go)


def test_a_wrong_camera_name_is_told_once_and_nobody_is_let_go_by_code():
    async def go(w):
        cite = {"kind": "sighting", "ref": "vision_visit_belief:b1", "camera_said": "Vesh"}
        await w.act(VESH, "matters", T, because="they waved", cites=[cite], look_on=T + 28 * D)
        await fill(w, "vision_visit_belief", belief_id="b1", visit_id="v1", visit_kind="story", stream_id="cam1", started_at=T - H, person_label="Vesh",
                   answer_kind="known", top_clue="face", shadow=False)
        await w.tick(T + H)
        assert await w.offers() == []                                # not confirmed is not wrong
        await fill(w, "vision_name_correction", correction_id="c1", stream_id="cam1", seen_at=T - H, said_label="Vesh", true_label="Rook")
        await w.tick(T + 2 * H)
        (o,) = await w.offers("ruling")
        assert "not Vesh" in o["label"] and "Rook" in o["label"] and o["label"].endswith("You decide")
        await w.tick(T + 30 * H)
        assert len(await w.offers("ruling")) == 1
        await w.thought(T + 31 * H, f"someone:{VESH}:{o['offer_id']}")
        await w.tick(T + 60 * H)
        assert len(await w.offers("ruling")) == 1                    # Prime was shown it: told once
        assert {e["action"] for e in await w.sql("SELECT action FROM orion_someone_event")} == {"matters"}
        await w.act(SAM, "matters", T + 60 * H, because="two things", cites=[cite, {"kind": "exchange", "ref": "chat_history_log:x"}], look_on=T + 60 * D)
        await w.tick(T + 61 * H)
        assert len(await w.offers("ruling")) == 1                    # an exchange still holds that one up
    run(go)


async def fill(w, table, **known):
    """One row, with something in every column that must have a value."""
    row = dict(known)
    for c in await w.sql("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = %s AND table_schema = ANY(current_schemas(false))"
                         " AND is_nullable = 'NO' AND column_default IS NULL", table):
        name, kind = c["column_name"], c["data_type"]
        if name not in row:
            row[name] = T if "time" in kind else 1 if kind in ("integer", "bigint", "double precision", "real", "numeric") else False if kind == "boolean" else "{}" if "json" in kind else "x"
    await w.sql(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})", *row.values())


def test_after_an_exchange_ends_one_line_says_what_can_be_done_and_it_is_not_repeated():
    async def go(w):
        await w.said("j", T, speaker="juniper")
        await w.said("nobody-said", T, speaker=None)
        await w.said("v1", T + M, speaker=VESH, words="I bake at night")
        await w.said("v2", T + 5 * M, speaker=VESH)
        await w.tick(T + 20 * M)
        assert await w.offers() == []                                # it may still go on
        await w.tick(T + 40 * M)
        (o,) = await w.offers()
        assert o["reason"] == "exchange" and o["cause_ref"] == "chat_history_log:v1" and "I bake at night" in o["label"]
        await w.said("s1", T + 2 * H, speaker="discord:77")
        await w.tick(T + 3 * H)
        await w.tick(T + 4 * H)
        got = await w.offers("exchange")
        assert len(got) == 2 and got[-1]["person_id"] is None and got[-1]["speaker"] == "discord:77"
        ref = f"someone:unknown:{got[-1]['offer_id']}"
        assert ref in {x.event_ref for x in await w.menu()}
        await w.act("person-new", "open", T + 4 * H, because="they asked", cites=[{"kind": "exchange", "ref": "chat_history_log:s1"}], person_kind="human")
        assert ref not in {x.event_ref for x in await w.menu()}
        await w.said("s2", T + 5 * H, speaker="discord:78")
        await w.tick(T + 6 * H)
        assert len(await w.offers("exchange")) == 2                  # two of these a day at most
        await w.act(VESH, "matters", T + 26 * H, because="bread", cites=[{"kind": "exchange", "ref": "chat_history_log:v2"}], look_on=T + 60 * D)
        await w.said("v3", T + 27 * H, speaker=VESH)
        await w.tick(T + 30 * H)
        assert [o["speaker"] for o in await w.offers("exchange")][2:] == ["discord:78"]  # who matters already gets no such line
    run(go)


def test_these_lines_share_the_day_with_the_wants_and_a_bid_that_is_not_funded_stores_nothing():
    async def go(w):
        await w.matters()
        await w.ask()
        await w.said("reply", T + H)
        ids = [f"want_{i:012x}" for i in range(1, 9)]
        for i in ids:
            await w.held(want_id=i)
        await w.talk("new", T + 40 * M)
        w.market.outcome = "deferred"
        await w.tick(T + 2 * H)
        assert await w.offers() == [] and await w.sql("SELECT * FROM orion_want_offer") == []
        w.market.outcome = "funded"
        await w.tick(T + 3 * H)
        assert len(await w.offers()) == 1 and len(await w.sql("SELECT * FROM orion_want_offer")) == 5
    run(go)


def test_a_want_that_waits_for_them_comes_when_they_speak_and_a_want_about_them_is_touched_by_it():
    async def go(w):
        await w.matters()
        await w.held(about=(f"someone:{SAM}",))
        await w.want("waiting", T + M, wait_for=f"someone:{SAM}", about=(f"someone:{SAM}",), turn="corr-plan")
        await w.said("same-turn", T + 2 * M, corr="corr-plan")
        await w.tick(T + 26 * H)
        assert await w.sql("SELECT * FROM orion_want_offer") == []
        await w.said("reply", T + 27 * H)
        await w.tick(T + 28 * H)
        (o,) = await w.sql("SELECT * FROM orion_want_offer")
        assert o["reason"] == "plan" and "words from" in o["label"]
        assert "chat_history_log:reply" in await w.touches()
    run(go)


@pytest.mark.parametrize("end,word", [("let_go", "let them go"), ("did_not_survive", "did not survive")])
def test_a_want_that_waited_for_somebody_who_was_let_go_is_brought_once_with_that(end, word):
    async def go(w):
        await w.matters()
        await w.held()
        await w.want("waiting", T + M, wait_for=f"someone:{SAM}", about=("place:garden",), turn="corr-plan")
        await w.tick(T + 2 * D)
        assert await w.sql("SELECT * FROM orion_want_offer") == []
        await w.act(SAM, end, T + 2 * D, because="it was only the boat")
        for h in (1, 30, 60):
            await w.tick(T + 2 * D + h * H)
        (o,) = await w.sql("SELECT * FROM orion_want_offer")
        assert word in o["label"]
    run(go)


def test_people_take_three_of_the_six_at_most_and_who_waited_longest_goes_first():
    """Review of PR #6116, 8."""
    async def go(w):
        everybody = [f"person-{i}" for i in range(6)]
        for i, pid in enumerate(everybody):                          # the first one opened is the last one whose day came
            await w.sql("INSERT INTO person (person_id, display_name, role, status, opened_by, said_name) VALUES (%s, '', 'other', 'met', 'orion', %s)", pid, f"N{i}")
            await w.matters(pid, look_on=T + 10 * D - i * H)
        for i in range(1, 9):
            await w.held(want_id=f"want_{i:012x}")
        await w.talk("new", T + 9 * D)
        await w.tick(T + 10 * D + H)
        assert [o["person_id"] for o in await w.offers()] and {o["person_id"] for o in await w.offers()} == {"person-5", "person-4", "person-3"}
        assert len(await w.sql("SELECT * FROM orion_want_offer")) == 3
        await w.said("late", T + 10 * D + H, speaker=VESH)
        await w.tick(T + 10 * D + 3 * H)
        assert len(await w.offers()) == 3                            # the line after an exchange is one of the three too
        await w.tick(T + 11 * D + 2 * H)
        assert {o["person_id"] for o in (await w.offers())[3:]} == {"person-2", "person-1", "person-0"}
    run(go)


def test_nobody_says_that_28_days_passed_in_silence_when_nobody_looked():
    """Review of PR #6116, 9: the switch is off, or the people could not be read."""
    async def go(w):
        await w.matters()
        await w.held()
        await w.want("waiting", T + M, wait_for=f"someone:{SAM}", about=("place:garden",), turn="corr-plan")
        async def unread(conn):
            return None
        there, w.loop.someone.load = w.loop.someone.load, unread
        await w.tick(T + 29 * D)
        assert await w.sql("SELECT * FROM orion_want_offer") == []   # it goes on waiting
        w.loop.someone.load = there
        await w.tick(T + 29 * D + H)
        (o,) = await w.sql("SELECT * FROM orion_want_offer")
        assert "28 days passed without" in o["label"]                # now somebody looked
    run(go)

    async def off(w):
        await w.matters()
        await w.held()
        await w.want("waiting", T + M, wait_for=f"someone:{SAM}", about=("place:garden",), turn="corr-plan")
        w.loop.someone = None
        await w.tick(T + 34 * D)
        assert await w.sql("SELECT * FROM orion_want_offer") == []
        await w.tick(T + 36 * D)
        (o,) = await w.sql("SELECT * FROM orion_want_offer")
        assert "could not be read" in o["label"] and "28 days" not in o["label"]
    run(off)


def test_an_act_on_a_name_that_is_joined_ends_the_line_too():
    async def go(w):
        await w.matters(look_on=T + 10 * D)
        await w.sql("UPDATE person SET merged_into = %s WHERE person_id = %s", SAM, VESH)
        await w.tick(T + 10 * D + H)
        assert len(await w.menu()) == 1
        await w.act(VESH, "still", T + 10 * D + 2 * H, look_on=T + 39 * D)
        assert await w.menu() == []
    run(go)


def test_the_switch_off_runs_none_of_it():
    async def go(pool):
        w = Town(pool)
        w.loop = WantLifeLoop(pool, lambda: w.market, now=lambda: w.now)
        await w.setup()
        await w.people()
        await w.matters()
        await w.ask()
        await w.said("reply", T + H)
        await w.tick(T + 3 * H)
        assert await w.offers() == [] and w.loop.health()["someone"] == {"state": "off"}
        assert len(await w.sql("SELECT * FROM orion_someone_event")) == 2
    with_db(go)
