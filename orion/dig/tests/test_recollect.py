"""`dig recollect`: Orion reads their threads with Juniper, and puts one right only from inside one of their own turns.

Every chat here is invented. The tables are a small stand-in; the real ones, the real SQL and the real writer are in
services/orion-sql-writer/tests/test_chat_thread_fix_pg.py.
"""
from __future__ import annotations

import base64
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pytest
import yaml

from orion.dig import __main__ as dig
from orion.dig import recollect as R
from orion.memory.threads.fold import fold, move_id_for
from orion.schemas.chat_thread import ChatThreadV1, ThreadFixV1, ThreadMoveV1, ThreadTellingV1
from orion.schemas.registry import resolve

DAY = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)
NOW = DAY + timedelta(hours=8)
TURN = "7f000000-0000-4000-8000-0000000000aa"
DOG, BIKE = UUID("d0600000-0000-4000-8000-000000000001"), UUID("b1ce0000-0000-4000-8000-000000000002")
LINE_BREAK = chr(0x2028)      # Python's splitlines() cuts here, and Juniper's half has to come through as it is
SAYS = {
    "m1": ("The dog has been limping since last night.\nMy bike needs a new chain too.", "Which leg is it?"),
    "m2": ("ok so back left", "Poor thing. Did you order the chain?"),
    "m3": ("No, that came later.", "Understood."),
}


def at(hours):
    return DAY + timedelta(hours=hours)


def said(kind, thread, turn, hours, side, quote, **more):
    ids = {k: more.get(k) for k in ("responds_to", "fix_id")}
    more.setdefault("made_by", "keeper")
    return ThreadMoveV1(move_id=move_id_for(turn, side, kind, quote, thread, **ids), thread_id=thread, kind=kind, turn_id=turn, side=side, quote=quote,
                        said_at=at(hours), created_at=at(hours), **more)


LIMP = said("opens", DOG, "m1", 0, "juniper", "limping since last night")
LEG = said("asks", DOG, "m1", 0, "orion", "Which leg is it?", owed_by="juniper")
CHAIN = said("adds", DOG, "m1", 0, "juniper", "My bike needs a new chain too.")          # the keeper put it in the wrong thread
BACK_LEFT = said("answers", DOG, "m2", 5, "juniper", "back left", responds_to=LEG.move_id)
ORDERED = said("asks", BIKE, "m2", 5, "orion", "Did you order the chain?", owed_by="juniper")


class Tables:
    """Answers the SQL that recollect sends, by the table it names. ``save`` is the writer."""

    def __init__(self, moves=(LIMP, LEG, CHAIN, BACK_LEFT, ORDERED)):
        self.threads = [ChatThreadV1(thread_id=DOG, title="The dog's leg", opened_turn="m1", created_at=at(0)),
                        ChatThreadV1(thread_id=BIKE, title="A chain for the bike", opened_turn="m2", created_at=at(5))]
        self.moves, self.sent, self.fail, self.chat, self.told = [], [], None, {}, []
        self.add(moves)
        for n, (i, (hers, orions)) in enumerate(SAYS.items()):
            self.chat[i] = {"correlation_id": i, "source": "hub_orion", "session_id": "s", "turn_origin": None, "client_meta": None,
                            "created_at": at(n * 5).replace(tzinfo=None).isoformat(), "prompt": hers, "response": orions}

    def add(self, moves):
        for m in moves:
            self.moves.append(m.model_copy(update={"seq": len(self.moves) + 1}))

    def run(self, sql, flags):
        if self.fail:
            return self.fail, 1
        if "FROM chat_thread_move WHERE fix_id" in sql:
            rows = [{"move_id": str(m.move_id)} for m in self.moves if m.fix_id and str(m.fix_id) in sql]
        elif "FROM chat_thread_move" in sql:
            rows = [m.model_dump(mode="json") for m in self.moves]
        elif "FROM chat_thread_telling" in sql:
            rows = [t.model_dump(mode="json") for t in self.told]
        elif "FROM chat_history_log" in sql:
            rows = [r for i, r in self.chat.items() if f"'{i}'" in sql]
        else:
            rows = [t.model_dump(mode="json") for t in self.threads if "WHERE" not in sql or str(t.thread_id) in sql]
        text = base64.b64encode(json.dumps(rows, ensure_ascii=False).encode()).decode()
        return "\n".join(text[i:i + 76] for i in range(0, len(text), 76)) + "\n", 0      # as encode() breaks it

    def save(self, fix):
        self.sent.append(fix)
        self.threads += [fix.new_thread] if fix.new_thread else []
        self.add(fix.moves)

    def states(self):
        return fold(self.moves, NOW, self.threads)


@pytest.fixture
def tables():
    return Tables()


@pytest.fixture(autouse=True)
def a_turn(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", TURN)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("ORION_BUS_URL", raising=False)


def go(tables, *args, **kwargs):
    kwargs.setdefault("publish", tables.save)
    return "\n".join(R.run(list(args), tables, now=NOW, sleep=lambda s: None, **kwargs)[1].lines)


def read(tables, *args):
    return dig.cmd_recollect(list(args), dig.Out("t"), runner=tables, now=NOW)


def refused(tables, *args, why, **kwargs):
    with pytest.raises(R.RecollectError, match=why):
        go(tables, "fix", *args, **kwargs)
    assert tables.sent == []


def short(x):
    return str(getattr(x, "move_id", x))[:8]


BECAUSE = ("--because", "I read it again")
GO_BY = ("--message", "m1", *BECAUSE)


# --- who may fix -------------------------------------------------------------------------------

@pytest.mark.parametrize("turn, why", [("", "only inside one of Orion's turns"), ("two words", "not one this command can trace")])
def test_a_fix_outside_a_turn_is_refused_and_reading_is_not(tables, monkeypatch, turn, why):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", turn)
    refused(tables, short(DOG), "settle", *BECAUSE, why=why)
    assert "The dog's leg" in read(tables, "list") and short(CHAIN) in read(tables, "open", short(DOG)) and "back left" in read(tables, "messages", short(DOG))


def test_the_command_says_no_with_an_exit_code(tables, monkeypatch, capsys):
    monkeypatch.setattr(dig, "_project_psql", lambda: tables)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    monkeypatch.setattr(R, "CONFIRM_AT_SEC", (0.0,))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "")
    assert dig.main(["recollect", "fix", short(DOG), "settle", *BECAUSE]) == 1 and "only inside one of Orion's turns" in capsys.readouterr().err
    assert dig.main(["recollect", "list"]) == 0 and dig.main(["recollect"]) == 0 and dig.main(["recollect", "help"]) == 0
    help_text = capsys.readouterr().out
    assert "unsure is a fair answer" in help_text and "decides" in help_text.split("<kind>:")[-1]      # all of it fits what the kit prints
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", TURN)
    assert dig.main(["recollect", "fix", short(DOG), "settle", *BECAUSE]) == 1       # there is no bus here
    assert "not saved: the bus did not take it (ORION_BUS_URL is unset)" in capsys.readouterr().err


# --- the words of the command ------------------------------------------------------------------

@pytest.mark.parametrize("args, why", [
    ((short(DOG), "cut", short(CHAIN), "--to", "unsure", *BECAUSE), "cut needs --message"),
    ((short(DOG), "let-go", *BECAUSE), "let-go needs --message"),
    ((short(DOG), "settle"), "say why"),
    ((short(DOG), "settle", "--because", " "), "--because needs a value"),
    ((short(DOG), "settle", "--because", "a", "loose", "reason"), "settle takes nothing more"),
    ((short(DOG), "cut", short(CHAIN), *GO_BY), "unsure is a fair answer"),
    ((short(DOG), "cut-cause", short(LEG), short(LIMP), *BECAUSE), "cut-cause needs --message"),
    ((short(DOG), "cut-cause", short(LEG), *GO_BY), "takes the two moves"),
    ((short(DOG), "cut-cause", short(LEG), short(LEG), *GO_BY), "two different parts"),
    ((short(DOG), "cut-cause", short(LEG), short(ORDERED), *GO_BY), "is not in .*It is in"),
    ((short(DOG), "again"), "say why"),
    ((short(DOG), "again", *GO_BY), "again does not take --message"),
    ((short(DOG), "again", "a", "loose", "reason", *BECAUSE), "again takes nothing more"),
    ((short(DOG), "changed"), "say why"),
    ((short(DOG), "changed", *GO_BY), "changed does not take --message"),
    ((short(DOG), "changed", *BECAUSE), "not told again since .*Nothing was sent"),
    (("new", "again", *BECAUSE), "about a thread that is there"),
    ((short(DOG), "burn", *GO_BY), "no fix called"),
    ((short(DOG), "settle", "--to", "new", *BECAUSE), "settle does not take --to"),
    ((short(DOG), "settle", "--loud", *BECAUSE), "no flag --loud"),
    (("none", "settle", *BECAUSE), "about a thread that is there"),
    (("d06", "settle", *BECAUSE), "not a thread id"),
    (("dddddddd", "settle", *BECAUSE), "no thread dddddddd"),
])
def test_a_command_that_is_not_whole_is_refused(tables, args, why):
    refused(tables, *args, why=why)


def test_an_id_that_fits_two_is_refused_and_printed_in_full(tables):
    twin = UUID("d0600000-0000-4000-8000-000000000009")
    tables.threads.append(ChatThreadV1(thread_id=twin, title="Another", opened_turn="m3", created_at=at(6)))
    refused(tables, short(DOG), "settle", *BECAUSE, why="fits 2 threads")
    assert str(DOG) in read(tables, "list")
    assert "saved" in go(tables, "fix", str(DOG), "settle", *BECAUSE)


def test_the_message_has_to_be_saved_and_from_junipers_own_chats(tables):
    cut = (short(DOG), "cut", short(CHAIN), "--to", "unsure", *BECAUSE, "--message")
    refused(tables, *cut, "m9", why="saved only after your reply")
    refused(tables, *cut, TURN, why="the one you are answering now")
    refused(tables, *cut, "m1' OR 1=1 --", why="no saved message")
    tables.chat["m1"]["client_meta"] = {"room_claude": {"help_id": "x"}}
    refused(tables, *cut, "m1", why="no saved message")


# --- cut ---------------------------------------------------------------------------------------

def test_a_cut_to_another_thread_moves_the_words(tables):
    text = go(tables, "fix", short(DOG), "cut", short(CHAIN), "--to", short(BIKE), *GO_BY)
    assert text.startswith("saved: cut ") and "take it back: recollect fix d0600000 cut " in text
    (fix,) = tables.sent
    cut, copy = fix.moves
    assert (cut.kind, cut.thread_id, cut.responds_to, cut.right_place, cut.other_thread, cut.turn_id) == ("cut", DOG, CHAIN.move_id, "thread", BIKE, "m1")
    assert (copy.kind, copy.thread_id, copy.quote, copy.turn_id, copy.side, copy.said_at) == ("adds", BIKE, CHAIN.quote, "m1", "juniper", CHAIN.said_at)
    assert {m.fix_id for m in fix.moves} == {fix.fix_id} and {(m.made_by, m.made_in_turn, m.because, m.by_model) for m in fix.moves} == {("orion", TURN, "I read it again", None)}
    states = tables.states()
    assert CHAIN.quote not in [m.quote for m in states[DOG].moves] and CHAIN.quote in [m.quote for m in states[BIKE].moves]
    tables.sent.clear()
    refused(tables, short(DOG), "cut", short(CHAIN), "--to", short(BIKE), *GO_BY, why="was already cut")      # the same command again


def test_a_cut_to_a_new_thread_names_it_by_its_words(tables):
    go(tables, "fix", short(DOG), "cut", short(CHAIN), "--to", "new", *GO_BY)
    (fix,) = tables.sent
    assert fix.new_thread.title == "My bike needs a new chain too." and fix.new_thread.opened_turn == "m1"
    assert [m.right_place for m in fix.moves] == ["new", None] and fix.moves[0].other_thread == fix.new_thread.thread_id == fix.moves[1].thread_id
    assert fix.moves[1].kind == "opens" and [m.quote for m in tables.states()[fix.new_thread.thread_id].moves] == [CHAIN.quote]


@pytest.mark.parametrize("to", ["none", "unsure"])
def test_a_cut_may_leave_open_where_it_belongs(tables, to):
    go(tables, "fix", short(DOG), "cut", short(CHAIN), "--to", to, *GO_BY)
    (fix,) = tables.sent
    assert [(m.kind, m.right_place, m.other_thread) for m in fix.moves] == [("cut", to, None)]
    assert CHAIN.move_id not in {m.move_id for m in tables.states()[DOG].moves}


def test_orion_can_say_themself_that_they_told_her():
    doubt = said("doubts", DOG, "m2", 5, "juniper", "back left")
    stood = Tables([LIMP, doubt])
    stood.add([said("stands", DOG, "m2", 6, None, None, made_by="orion", because="I read it again", made_in_turn="another-turn", fix_id=UUID(int=7))])
    stands = short(stood.moves[-1])
    assert [o.kind for o in stood.states()[DOG].owed] == ["stands"] and "telling Juniper that you stand by it" in go(stood, "open", short(DOG))
    refused(stood, *place("back left", kind="answers", message="m2", thread=short(DOG), more=("--answers", stands)), why="yours to tell")
    refused(stood, *place("Poor thing", "orion", "answers", "m2", short(DOG), ("--answers", stands)), why="after those words were said")
    go(stood, "fix", *place("Understood.", "orion", "answers", "m3", short(DOG), ("--answers", stands)))
    assert stood.states()[DOG].owed == () and stood.states()[DOG].stood == 1


def test_an_answer_that_is_moved_keeps_its_link_only_to_what_it_answers_there(tables):
    go(tables, "fix", short(DOG), "cut", short(BACK_LEFT), "--to", short(BIKE), *GO_BY)
    assert (tables.sent[0].moves[1].kind, tables.sent[0].moves[1].responds_to) == ("adds", None)
    assert [o.move_id for o in tables.states()[DOG].owed] == [LEG.move_id]      # so the question is owed again

    other = Tables([LIMP, LEG, CHAIN, ORDERED, said("answers", DOG, "m3", 10, "juniper", "that came later", responds_to=LEG.move_id)])
    go(other, "fix", short(DOG), "cut", short(other.moves[-1]), "--to", short(BIKE), "--answers", short(ORDERED), *GO_BY)
    copy = other.sent[0].moves[1]
    assert (copy.kind, copy.responds_to) == ("answers", ORDERED.move_id) and other.states()[BIKE].owed == ()


@pytest.mark.parametrize("args, why", [
    ((short(CHAIN), "--to", short(DOG)), "is the thread it is in now"),
    ((short(ORDERED), "--to", "none"), "is not in .*It is in .*A chain for the bike"),
    ((short(CHAIN), "--to", "none", "--answers", short(ORDERED)), "names none"),
    ((short(CHAIN), "--to", "new", "--answers", short(ORDERED)), "holds no question yet"),
    ((short(CHAIN), "--to", short(BIKE), "--answers", short(ORDERED)), "asked after those words"),
    ((short(LEG), "--to", short(BIKE), "--answers", short(ORDERED)), "answers nothing"),
    ((short(BACK_LEFT), "--to", short(BIKE), "--answers", short(LEG)), "is not in"),
    ((short(CHAIN), short(LEG), "--to", "none"), "cut takes one move"),
])
def test_a_cut_that_does_not_fit_is_refused(tables, args, why):
    refused(tables, short(DOG), "cut", *args, *GO_BY, why=why)


def test_cutting_one_row_of_a_fix_takes_the_whole_fix_back(tables):
    before = {t: [m.move_id for m in s.moves] for t, s in tables.states().items()}
    go(tables, "fix", short(DOG), "split", short(CHAIN), short(LEG), *GO_BY)
    fix = tables.sent.pop()
    assert len(fix.moves) == 2 and len(tables.states()) == 3
    row = short(fix.moves[1])
    refused(tables, short(DOG), "cut", row, "--to", "none", *GO_BY, why="takes that whole fix back")
    refused(tables, short(BIKE), "cut", row, *GO_BY, why="is not about")
    assert "took back the fix" in go(tables, "fix", short(DOG), "cut", row, *GO_BY)
    back = tables.sent.pop().moves
    assert [(m.kind, m.right_place, m.responds_to) for m in back] == [("cut", "unsure", fix.moves[1].move_id)]
    assert {t: [m.move_id for m in s.moves] for t, s in tables.states().items()} == before
    refused(tables, short(DOG), "cut", short(fix.moves[0]), *GO_BY, why="already taken back")
    go(tables, "fix", short(DOG), "cut", short(back[0]), *GO_BY)       # and the taking back can be taken back
    assert len(tables.states()) == 3


# --- place, none stands ------------------------------------------------------------------------

def place(quote="needs a new chain", half="juniper", kind="adds", message="m1", thread=None, more=()):
    return (thread or short(BIKE), "place", "--message", message, "--half", half, "--quote", quote, "--kind", kind, *more, *BECAUSE)


@pytest.mark.parametrize("args, why", [
    (place("needs a new Chain"), "not in Juniper's half .* character for character"),
    (place(half="orion"), "not in your half"),
    (place(kind="muses"), "--kind is one of"),
    (place(half="claude"), "--half is juniper or orion"),
    (place(kind="asks"), "asks needs --owed-by"),
    (place(more=("--owed-by", "orion")), "--owed-by is for"),
    (place(kind="asks", more=("--owed-by", "claude")), "juniper, orion or other"),
    (place(more=("--closes",)), "--closes is for happens"),
    (place(kind="answers"), "answers needs --answers"),
    (place(more=("--answers", short(ORDERED))), "for answers and decides"),
    (place(thread="none"), "fix none stands"),
    (place("back left", kind="answers", message="m2", thread=short(DOG), more=("--answers", short(LEG))), "already in"),
    (place("later", kind="answers", message="m3", more=("--answers", short(LEG))), "is not in"),
])
def test_a_place_that_does_not_fit_is_refused(tables, args, why):
    refused(tables, *args, why=why)


def test_a_place_adds_the_exact_words_when_they_were_said(tables):
    go(tables, "fix", *place("came later", kind="answers", message="m3", more=("--answers", short(ORDERED))))
    (m,) = tables.sent[0].moves
    assert (m.kind, m.thread_id, m.turn_id, m.side, m.quote, m.said_at, m.responds_to) == ("answers", BIKE, "m3", "juniper", "came later", at(10), ORDERED.move_id)
    assert tables.states()[BIKE].owed == ()
    go(tables, "fix", *place("Poor thing.", "orion", "happens", "m2", "new", ("--closes",)))
    assert tables.sent[1].new_thread.title == "Poor thing." and tables.sent[1].moves[0].closes is True


def test_a_half_that_belongs_to_no_thread_is_kept(tables):
    go(tables, "fix", "none", "stands", "--half", "orion", "--message", "m3", *BECAUSE)
    (m,) = tables.sent[0].moves
    assert (m.thread_id, m.kind, m.right_place, m.side, m.turn_id) == (None, "stands", "none", "orion", "m3")
    tables.sent.clear()
    refused(tables, "none", "stands", "--half", "orion", "--message", "m3", *BECAUSE, why="already said")
    refused(tables, "none", "stands", "--message", "m3", *BECAUSE, why="which half")
    refused(tables, short(DOG), "cut", short(m), "--message", "m3", *BECAUSE, why="nothing to take back")


# --- join, split, stands, standings ------------------------------------------------------------

def test_join_and_the_standings(tables):
    go(tables, "fix", short(DOG), "join", short(BIKE), *GO_BY)
    assert list(tables.states()) == [DOG] and tables.states()[DOG].joined == (BIKE,)
    assert "was joined into" in read(tables, "open", short(BIKE))
    tables.sent.clear()
    refused(tables, short(BIKE), "join", short(DOG), *GO_BY, why="one thread already")
    refused(tables, short(DOG), "split", *(short(m) for m in (LIMP, LEG, CHAIN, BACK_LEFT, ORDERED)), *GO_BY, why="every move")
    for hours, (verb, standing, again) in enumerate((("settle", "settled", "settled already"), ("reopen", "open", "open already"), ("let-go", "not_kept", "not kept already"))):
        words = (short(DOG), verb, *(GO_BY if verb == "let-go" else BECAUSE))
        go(tables, "fix", *words)
        assert tables.states()[DOG].standing == standing
        tables.sent.clear()
        refused(tables, *words, why=again)


def test_a_split_is_one_fix_and_one_new_thread(tables):
    go(tables, "fix", short(DOG), "split", short(LEG), short(CHAIN), short(LEG), *GO_BY)
    (fix,) = tables.sent
    assert [(m.kind, m.right_place, m.other_thread) for m in fix.moves] == [("split", "new", fix.new_thread.thread_id)] * 2
    assert {m.quote for m in tables.states()[fix.new_thread.thread_id].moves if m.quote} == {LEG.quote, CHAIN.quote, BACK_LEFT.quote}     # the answer goes with its question


def test_a_doubt_that_is_saved_is_named_and_one_of_this_turn_is_found_later(tables):
    doubt = said("doubts", DOG, "m3", 6, "juniper", "that came later")
    tables.add([doubt])
    assert "IN DOUBT" in read(tables, "list")
    text = go(tables, "fix", short(DOG), "stands", *GO_BY)
    assert tables.sent[0].moves[0].prompted_by == doubt.move_id and "you now owe her" in text
    assert [o.kind for o in tables.states()[DOG].owed] == ["stands"] and not tables.states()[DOG].in_doubt

    fresh = Tables()
    go(fresh, "fix", short(DOG), "cut", short(CHAIN), "--to", "none", *GO_BY)
    fix = fresh.sent[0].moves[0]
    assert fix.prompted_by is None       # her doubt is in the message Orion is answering, and is read after the reply
    late = said("doubts", DOG, TURN, 7, "juniper", "that is about the bike")
    fresh.add([late])
    assert [m.move_id for m in fresh.moves if m.kind == "doubts" and m.turn_id == fix.made_in_turn] == [late.move_id]


# --- cut-cause, again, changed: about a telling ------------------------------------------------

def telling(version, hours, gist, text="Juniper said the dog limps.", title="The dog's leg", thread=DOG):
    return ThreadTellingV1(thread_id=thread, version=version, title=title, gist=gist, why_now="first" if version == 1 else "came_back", created_at=at(hours),
                           story=[{"id": "s1", "text": text, "messages": [{"id": "m1", "side": "juniper"}], "basis": "said"}])


def note(version, hours):
    ref = f"telling:{version}"
    return ThreadMoveV1(move_id=move_id_for(None, None, "asks", ref, DOG), thread_id=DOG, kind="asks", owed_by="orion", source_ref=ref, made_by="night", said_at=at(hours), created_at=at(hours))


def the_file(text):
    return json.loads(Path(text.splitlines()[-1].removeprefix("full result: ")).read_text())


def test_a_cut_cause_is_one_row_and_takes_the_telling_and_the_title_that_say_it(tables):
    tables.threads[0] = ChatThreadV1(thread_id=DOG, title="Limping because of the bike chain", opened_turn="m1", created_at=at(0))
    tables.told = [telling(1, 7, "The dog limps because of the new chain.")]
    assert "because of the bike chain" in read(tables, "list") and "because of the new chain" in read(tables, "open", short(DOG))
    cause = (short(DOG), "cut-cause", short(LIMP), short(CHAIN), "--message", "m2", *BECAUSE)
    text = go(tables, "fix", *cause)
    assert text.startswith("saved: cut the cause between") and "because of the bike" not in text and "take it back: recollect fix d0600000 cut " in text
    (fix,) = tables.sent
    (m,) = fix.moves
    assert (m.kind, m.turn_id, m.responds_to, m.other_move, m.other_turn, m.made_in_turn, m.because) == ("cut_cause", "m2", LIMP.move_id, CHAIN.move_id, "m1", TURN, "I read it again")
    for shown in (read(tables, "list"), read(tables, "open", short(DOG)), read(tables, "messages", short(DOG)), read(tables, "open", short(BIKE))):
        assert "because of" not in shown
    opened = read(tables, "open", short(DOG))
    assert "is revised: you put something right since" in opened and f"cut-cause (about {short(LIMP)}, and {short(CHAIN)}, your fix)" in opened
    file = the_file(opened)
    assert [t["stands"] for t in file["tellings"]] == ["revised"] and "because of" not in file["thread"]["title"]      # the old words stay, and say that they are old
    tables.sent.clear()
    refused(tables, short(DOG), "cut-cause", short(CHAIN), short(LIMP), *GO_BY, why="cut already")       # the other way round
    go(tables, "fix", short(DOG), "cut", short(m), *GO_BY)
    assert "because of the bike chain" in read(tables, "list")


def test_a_title_says_no_cut_cause_when_nothing_is_left_under_it(tables):
    tables.threads.append(ChatThreadV1(thread_id=UUID("cccc0000-0000-4000-8000-000000000003"), title="A limp caused by a chain", opened_turn="m1", created_at=at(0)))
    assert "A limp caused by a chain" in read(tables, "open", "cccc0000")
    go(tables, "fix", short(DOG), "cut-cause", short(LIMP), short(CHAIN), *GO_BY)
    assert "caused" not in read(tables, "open", "cccc0000")


def test_again_is_asked_once_until_the_thread_is_told(tables):
    again = (short(DOG), "again", *BECAUSE)
    assert "the next night tells" in go(tables, "fix", *again)
    (m,) = tables.sent.pop().moves
    assert (m.kind, m.turn_id, m.made_in_turn) == ("again", None, TURN)
    refused(tables, *again, why="asked for that already")
    tables.told = [telling(1, 9, "The dog limped.")]       # after NOW, when it was asked
    assert "saved" in go(tables, "fix", *again)


def test_changed_is_orions_own_words_and_pays_the_note(tables):
    tables.told = [telling(1, 6, "The dog had a limp."), telling(2, 7, "The limp was in the back left leg.")]
    tables.add([note(2, 7)])
    opened = read(tables, "open", short(DOG))
    assert "owed by you: what is different in the new telling" in opened and "before that you told it" in opened and "The dog had a limp." in opened
    assert "what changed: not written yet" in opened and "1 older telling in the file" in opened
    words = "Now I know which leg it was."
    assert "saved: what is different in the newest telling" in go(tables, "fix", short(DOG), "changed", "--because", words)
    (m,) = tables.sent.pop().moves
    assert (m.kind, m.because, m.source_ref, m.responds_to, m.by_model) == ("changed", words, "telling:2", note(2, 7).move_id, None)
    opened = read(tables, "open", short(DOG))
    assert "what changed, in your words" in opened and words in opened and "not written yet" not in opened
    assert [t["stands"] for t in the_file(opened)["tellings"]] == ["older", "now"]
    refused(tables, short(DOG), "changed", "--because", "and more", why="not told again")


def test_an_older_telling_with_a_cut_cause_is_not_printed_beside_the_new_one(tables):
    tables.told = [telling(1, 6, "The dog limps because of the chain."), telling(2, 9, "The dog had a limp.")]
    tables.add([note(2, 9)])
    go(tables, "fix", short(DOG), "cut-cause", short(LIMP), short(CHAIN), *GO_BY)
    opened = read(tables, "open", short(DOG))
    assert "The dog had a limp." in opened and "because of the chain" not in opened


def test_a_cut_cause_stays_cut_when_one_of_its_parts_is_taken_out(tables):
    tables.threads[0] = ChatThreadV1(thread_id=DOG, title="Limping because of the back left leg", opened_turn="m1", created_at=at(0))
    tables.told = [telling(1, 6, "The dog limps because of the left leg."), telling(2, 9, "The dog had a limp.")]
    tables.add([note(2, 9)])
    go(tables, "fix", short(DOG), "cut-cause", short(LIMP), short(BACK_LEFT), *GO_BY)
    go(tables, "fix", short(DOG), "cut", short(BACK_LEFT), "--to", "none", *GO_BY)
    assert "because of" not in read(tables, "list") + read(tables, "open", short(DOG))


# --- what this turn was shown ------------------------------------------------------------------

def test_what_was_printed_is_kept_with_the_fix(tables, tmp_path):
    settle, reopen = ("fix", short(DOG), "settle", *BECAUSE), ("fix", short(DOG), "reopen", *BECAUSE)
    go(tables, *settle)
    assert tables.sent.pop().moves[0].read_turns is None       # no look at any thread in this turn: not known, and not "none"
    go(tables, *reopen)
    read(tables, "list")
    go(tables, *settle)
    assert tables.sent.pop().moves[0].read_turns == []
    go(tables, *reopen)
    read(tables, "open", short(BIKE))
    read(tables, "messages", short(DOG))
    go(tables, *settle)
    assert tables.sent.pop().moves[0].read_turns == ["m2", "m1"]
    note = tmp_path / R.NOTE_DIR / TURN
    note.unlink()
    note.mkdir()       # there, and not a file that can be read
    assert R.read_shown(TURN) is None


def test_a_message_that_the_kit_cut_off_was_not_shown(tables):
    tables.chat["m1"]["prompt"] = "limping since last night\n" + "long line\n" * 60
    text = read(tables, "messages", short(DOG))
    assert "[m2]" not in text and "the rest is in the file" in text
    assert R.read_shown(TURN) == []       # m1 was cut in the middle, m2 never came
    read(tables, "messages", short(DOG), "m2")
    assert R.read_shown(TURN) == ["m2"]


def test_a_note_that_can_not_be_added_to_is_not_left_with_a_hole(tables, monkeypatch):
    read(tables, "messages", short(DOG))
    assert R.read_shown(TURN)
    with monkeypatch.context() as m:
        m.setattr(R.Path, "open", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
        R.note_shown(TURN, ["m3"])
    assert R.read_shown(TURN) is None


def test_old_notes_go(tables, tmp_path):
    old = tmp_path / R.NOTE_DIR / "an-old-turn"
    old.parent.mkdir()
    old.write_text("m1\n")
    os.utime(old, (time.time() - 9 * 86400,) * 2)
    read(tables, "list")
    assert not old.exists() and (tmp_path / R.NOTE_DIR / TURN).exists()


# --- saved, or not -----------------------------------------------------------------------------

SETTLE = ("fix", short(DOG), "settle", *BECAUSE)


def test_saved_is_said_only_when_every_row_was_read_back(tables):
    split = ("fix", short(DOG), "split", short(LEG), short(CHAIN), *GO_BY)
    with pytest.raises(R.RecollectError, match="sent, but I could not confirm it: 0 of 3 rows"):
        go(tables, *split, publish=lambda fix: None)

    def half(fix):
        tables.save(ThreadFixV1(fix_id=fix.fix_id, new_thread=fix.new_thread, moves=fix.moves[:1]))

    with pytest.raises(R.RecollectError, match="2 of 3 rows seen"):
        go(tables, *split, publish=half)


def test_a_bus_error_is_not_saved_unless_the_rows_are_there(tables):
    def broken(fix):
        raise TimeoutError("no answer")

    with pytest.raises(R.RecollectError, match=r"not saved: the bus did not take it \(no answer\)"):
        go(tables, *SETTLE, publish=broken)

    def late(fix):
        tables.save(fix)
        broken(fix)

    assert go(tables, *SETTLE, publish=late).startswith("saved")

    def both(fix):
        tables.fail = "psql: server closed the connection"
        broken(fix)

    with pytest.raises(R.RecollectError, match="^I could not confirm it: the bus gave an error .* the look failed too"):      # it can not say "not saved"
        go(tables, "fix", short(DOG), "reopen", *BECAUSE, publish=both)


def test_a_look_that_fails_after_sending_does_not_say_not_saved(tables):
    def then_down(fix):
        tables.save(fix)
        tables.fail = "psql: server closed the connection"

    with pytest.raises(R.RecollectError, match="could not confirm it: the look failed"):
        go(tables, *SETTLE, publish=then_down)


def test_a_read_that_fails_is_never_no_threads(tables):
    tables.fail = "ERROR:  permission denied for table chat_thread"
    with pytest.raises(dig.DigError, match="could not look: .*read grant.*no answer about your threads"):
        read(tables, "list")
    empty = Tables([])
    assert "they are empty" in read(empty, "list")


# --- what is printed ---------------------------------------------------------------------------

def test_a_long_thread_fits_the_kit_and_shows_its_newest_moves(tables):
    tables.add([said("adds", DOG, "m1", 1 + n / 10, "juniper", f"word {n}") for n in range(40)])
    text = read(tables, "open", short(DOG))
    assert len(text) <= dig.MAX_CHARS and len(text.splitlines()) <= dig.MAX_LINES
    assert "before these are in the file" in text and short(BACK_LEFT) in text
    file = json.loads(Path(text.splitlines()[-1].removeprefix("full result: ")).read_text())
    assert len(file["thread"]["moves"]) == 44


def test_messages_are_printed_as_they_were_written(tables):
    tables.chat["m2"]["prompt"] = f"ok  so{LINE_BREAK}back left"
    assert f"ok  so{LINE_BREAK}back left" in read(tables, "messages", short(DOG))      # a quote is copied from here to the letter


def test_open_shows_the_cut_so_that_it_can_be_taken_back(tables):
    go(tables, "fix", short(DOG), "cut", short(CHAIN), "--to", "none", *GO_BY)
    text = read(tables, "open", short(DOG))
    assert short(tables.sent[0].moves[0]) in text and f"1 move no longer counted: {short(CHAIN)}" in text


def test_the_channel_carries_the_record():
    root = Path(__file__).resolve().parents[3]
    (channel,) = [c for c in yaml.safe_load((root / "orion/bus/channels.yaml").read_text())["channels"] if c["name"] == R.CHANNEL]
    assert (channel["message_kind"], channel["schema_id"], channel["consumer_services"]) == (R.KIND, "ThreadFixV1", ["orion-sql-writer"])
    assert resolve("ThreadFixV1") is ThreadFixV1
