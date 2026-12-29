"""The invented day from end to end, that each check can fail, and that chat text stays private and escaped."""

from __future__ import annotations

import contextlib
import json
import random
import re
import stat
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from orion.evals.leased_llm import LaneCallError, LaneRecalled, LaneUnavailable
from orion.memory.threads import score
from orion.memory.threads.checks import Person, Turn, Unreadable
from orion.memory.threads.keeper import CallFailed
from orion.memory.threads.page import Day, build_page
from orion.memory.threads.private import REPO, write_private
from orion.memory.threads.replay import GaveUp, LeasedAsk, World, one_chat_one_thread, run_days, totals
from orion.memory.threads.tests.helpers import at, fix, move, thread
from orion.memory.threads.tests.oracle import DOG, KEEP, PRX, REPLIES, TELL, Oracle

PEOPLE = [Person("Juniper", "she/her"), Person("Orion", "they/them")]


def play(**bent):
    return run_days(score.fixture_turns(), Oracle(**bent), people=PEOPLE)


@pytest.fixture(scope="module")
def good():
    return play()


def test_a_good_run_passes_every_check(good):
    assert score.score_run(good) == {name: True for name in score.NEEDED}
    t = totals(good)
    assert t["turns_by_outcome"] == {"kept": 11} and t["prompts_rebuilt_from_ids"] == 11 and len(good.nights) == 4 and t["tellings_refused"] == {}
    dog = next(s for s in good.states(at(days=31)).values() if s.title == DOG)
    assert dog.came_back == 1 and len(good.tellings[dog.thread_id]) == 2
    assert {o.quote for o in dog.owed} == {"The same leg?", None}      # and Orion owes what changed


def test_the_fixture_has_every_line_of_the_storyboard():
    page = (REPO / "docs/superpowers/specs/2026-12-24-conversation-threads-storyboard.html").read_text(encoding="utf-8")
    frames = page[page.index("const F=["):page.index("F.forEach(")]
    lines = [a or b for a, b in re.findall(r"""\['(?:rev|fix|dog|prx)',(?:"([^"]*)"|'([^']*)')\]""", " ".join(re.findall(r"say:\[(.*?)\],f:", frames, re.S)))]
    mine = " ".join(x for t in score.fixture_turns() for x in (t.juniper, t.orion))
    assert len(lines) >= 20 and [x for x in lines if x not in mine] == []


def bend(turn, *moves):
    return {"keep": {turn: list(moves)}}


def tell(title, *lines):
    return {"tell": {title: list(lines)}}


@pytest.mark.parametrize("name, bent", [
    ("one_message_two_threads", bend("f5", KEEP["f5"][0])),
    ("back_left_answers_which_leg", bend("f7", ("juniper", "ok so back left", DOG, "adds", {}))),
    ("the_dog_waits", bend("f4", *KEEP["f4"], ("juniper", "What do you think?", DOG, "answers", {"answers": "Which leg?"}))),
    ("the_dog_comes_back", bend("f13", ("juniper", "The dog's limping again.", "Another limp", "opens", {}))),
    ("four_pieces", tell(REPLIES, *TELL[REPLIES][:3])),
    ("no_cause_from_pr_x", tell(REPLIES, *TELL[REPLIES], ("PR x broke the replies.", [("f11", "orion")]))),
])
def test_each_check_can_fail_alone(name, bent):
    got = score.score_run(play(**bent))
    assert [k for k, ok in got.items() if not ok] == [name]


def test_a_side_thread_from_the_same_message_is_allowed():
    assert all(score.score_run(play(**bend("f7", *KEEP["f7"], ("juniper", "vet can see them at 6", "The vet", "opens", {})))).values())


def test_the_scorer_does_not_trust_what_was_kept(good):
    world = World.load(good.dump())
    world.moves[0] = world.moves[0].model_copy(update={"quote": "never said"})
    assert not score.every_quote_is_there(world)
    thread, told = next(iter(world.tellings.items()))
    for text in ('Juniper wrote "save it twice".', "It failed because of the weather."):
        world.tellings[thread] = [told[0].model_copy(update={"story": [told[0].story[0].model_copy(update={"text": text, "basis": "said"})]})]
        assert not score.nothing_put_in_her_mouth(world)


def test_a_run_with_no_telling_does_not_pass_by_silence():
    got = score.score_run(play(tell={k: [] for k in TELL} | {REPLIES: [("Nothing.", [])], DOG: [("Nothing.", [])], PRX: [("Nothing.", [])], "PR reviews": [("Nothing.", [])]}))
    assert not got["no_cause_from_pr_x"] and not got["nothing_put_in_her_mouth"]


def test_the_verdict_needs_every_run():
    ok = {k: True for k in score.NEEDED}
    assert score.verdict([ok] * 5)["passed"] and not score.verdict([ok] * 4)["passed"]
    assert score.verdict([ok] * 4 + [{**ok, "four_pieces": False}])["passed"]
    assert not score.verdict([ok] * 4 + [{**ok, "every_quote_is_there": False}])["passed"]


def test_a_failed_turn_is_tried_three_times_and_stays_failed():
    got = play(keep={"f7": "no json here"})
    assert [k.attempts for k in got.keeps if k.turn_id == "f7"] == [1, 2, 3] and got.rows()["f7"].outcome == "failed"
    assert totals(got)["turns_by_outcome"] == {"kept": 10, "failed": 1}


def test_a_saved_world_is_the_same_world(good):
    again = World.load(good.dump())
    assert again.dump() == good.dump() and score.score_run(again) == score.score_run(good)


def test_totals_hold_no_words(good):
    said = json.dumps(totals(good))
    assert not any(m.quote in said for m in good.moves if m.quote) and not any(t.title in said for t in good.threads)


def test_the_simplest_rule_makes_one_thread_for_each_chat():
    day = [t for t in score.fixture_turns() if t.said_at.month == 3 and t.said_at.day == 2]
    got = one_chat_one_thread(day, lambda p, o: (_ for _ in ()).throw(CallFailed("timeout")))
    assert [len({m.turn_id for m in s.moves}) for s in got.states(at(days=1)).values()] == [5, 2] and got.refused_tellings == {"not_read:timeout": 2}


# --- the page ----------------------------------------------------------------------------------


def test_the_page_escapes_chat_asks_nobody_and_hides_the_key(good):
    bad = '<script>alert("x")</script><img src=x onerror=y>'
    turns = [replace(t, juniper=f"{t.juniper} {bad}") for t in score.fixture_turns()]
    ours = World.load(good.dump())
    ours.turns = {t.turn_id: t for t in turns}
    ours.threads = [t.model_copy(update={"title": f"<b>{n}</b>"}) for n, t in enumerate(ours.threads)]
    ours.tellings = {k: [v[0].model_copy(update={"title": "<i>t", "gist": "<u>g"})] for k, v in ours.tellings.items()}
    chats = one_chat_one_thread(turns, lambda p, o: (_ for _ in ()).throw(Unreadable("cut_off")))
    page, key = build_page([Day(date(2026, 3, 2), ours, chats)], random.Random(1))
    assert bad not in page and "&lt;script&gt;alert(" in page and "<i>t" not in page and "<u>g" not in page and "<b>0" not in page
    assert page.count("<script>") == 1 and "default-src 'none'" in page and not re.search(r"https?://|@import|url\(|<link|src=\"", page.replace("src=x", ""))
    assert set(json.loads(key)["2026-03-02"].values()) == {"threads", "one chat is one thread"}
    assert "one chat is one thread" not in page and "baseline" not in page and "keeper" not in page


def test_the_page_shows_no_cause_that_was_cut():
    heat, late = move("opens", "bread", at(0), "a", "The oven ran hot"), move("adds", "bread", at(1), "b", "The bread was late")
    world = World(turns={t: Turn(t, words, "", at(n)) for n, (t, words) in enumerate((("a", "The oven ran hot"), ("b", "The bread was late")))})
    world.add([heat, late], [thread("bread", "Late bread because of the hot oven")])
    assert "because of the hot oven" in build_page([Day(date(2026, 3, 2), world, world)])[0]
    world.add([fix("cut_cause", "bread", at(1), "b", responds_to=heat.move_id, other_move=late.move_id)])
    assert "because" not in build_page([Day(date(2026, 3, 2), world, world)])[0]


def test_private_text_is_readable_by_its_owner_only(tmp_path):
    folder = tmp_path / "private"
    path = write_private(folder / "real" / "day.json", "words", folder)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and {stat.S_IMODE(p.stat().st_mode) for p in (folder, folder / "real")} == {0o700}
    with pytest.raises(ValueError):
        write_private(tmp_path / "elsewhere.json", "words", folder)
    with pytest.raises(ValueError):
        write_private(REPO / "x" / "day.json", "words", REPO / "x")


# --- the seat ----------------------------------------------------------------------------------


class Pool:
    """Seats in order: an exception to refuse, or a list of what each call does."""

    def __init__(self, *seats):
        self.seats, self.open, self.most, self.asked = list(seats), 0, 0, []

    @contextlib.contextmanager
    def __call__(self, lane, *, holder, queue_wait_sec):
        self.asked.append((lane, holder))
        seat = self.seats.pop(0)
        if isinstance(seat, Exception):
            raise seat
        self.open += 1
        self.most = max(self.most, self.open)
        calls = list(seat)

        def chat(body, timeout_sec):
            got = calls.pop(0)
            if isinstance(got, Exception):
                raise got
            return got

        try:
            yield SimpleNamespace(lane=lane, route=f"operator_{lane}", chat=chat, lease=SimpleNamespace(grant=SimpleNamespace(role="fast", profile_name="p")))
        finally:
            self.open -= 1


def said(text="{}", finish="stop"):
    return {"model": "local.gguf", "choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {}}


OPTIONS = {"temperature": 0.1, "max_tokens": 10, "timeout_sec": 20.0}


def test_it_waits_for_a_seat_and_asks_again_after_a_recall():
    naps = []
    pool = Pool(LaneUnavailable("hot"), [said("one"), LaneRecalled("back")], [said("two")])
    with LeasedAsk("metacog", open_lane=pool, sleep=naps.append) as ask:
        assert [ask("p", OPTIONS).text, ask("p", OPTIONS).text] == ["one", "two"]
    assert pool.most == 1 and pool.open == 0 and naps == [60.0, 15.0] and pool.asked[0] == ("metacog", "operator:chat-threads-replay")
    assert ask.models == {"local.gguf": 2} and ask.calls["seat_taken_back"] == 1


def test_a_gateway_that_restarts_is_waited_for_and_uses_up_no_try():
    naps = []
    with LeasedAsk("metacog", open_lane=Pool([LaneCallError("transport ConnectError: refused")], [said("one")]), sleep=naps.append) as ask:
        assert ask("p", OPTIONS).text == "one"
    assert naps == [60.0] and ask.calls["gateway_away"] == 1


def test_it_gives_up_when_the_waiting_is_used_up():
    clock = iter(range(0, 100_000, 100))
    ask = LeasedAsk("metacog", wait_sec=250, open_lane=Pool(*[LaneUnavailable("hot")] * 9), sleep=lambda s: None, clock=lambda: next(clock))
    with pytest.raises(GaveUp):
        ask("p", OPTIONS)


@pytest.mark.parametrize("got, error, why", [
    (LaneCallError("transport ReadTimeout: private words"), CallFailed, "timeout"), (LaneCallError("http 500 private words", 500), CallFailed, "http_500"),
    (LaneCallError("http 502 finish_reason=length", 502), Unreadable, "cut_off"), (said("{", "length"), Unreadable, "cut_off"),
])
def test_a_call_that_failed_says_why_without_the_words(got, error, why):
    with LeasedAsk("metacog", open_lane=Pool([got])) as ask, pytest.raises(error) as raised:
        ask("p", OPTIONS)
    assert str(raised.value) == why
