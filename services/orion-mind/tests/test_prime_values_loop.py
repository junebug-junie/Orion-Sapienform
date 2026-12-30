"""The question after a choice, in the running loop (app/prime_values_side.py). Orion's rule comes first here: nothing of the charter is read at the
moment of choosing. Fake bus, model, Hub and durable-runs; the charter files are the real ones."""
from __future__ import annotations

import asyncio
import inspect
import re
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import prime_loop, prime_values_side as side
from app.settings import Settings
from orion.mindloop.turns import JuniperTurns
from orion.prime import values as pv
from orion.prime.readings import PRIME_READINGS_KEY
from orion.prime.reads import prime_reads
from orion.prime.thought import system_prompt
from orion.prime.wake import PrimeChangeV1
from test_prime_hunger_loop import closed_note
from test_prime_loop import MOVE, STATE_KEY, T0, Bus, runtime
from test_prime_own_choice_loop import A, B, LETTER, concern, rt_with, take
from test_prime_pursuit_loop import PID, STORED, think as think_of_pursuits
from test_prime_wants_menu_loop import think as think_of_wants
from test_prime_work_loop import tick as tick_work, world as work_world

REPO = Path(__file__).resolve().parents[3]
TEXTS = pv.read_value_texts(REPO)
NAMED = {"value": "D3", "why": "I said I was not sure of it"}
DROP = {"reading": "the lamp is fixed", "concerns": {"drop": [{"concern_id": A, "why": "it was fixed on Monday"}]}, "move": None}
URL = "http://dr:8121/prime/choice-value"


class Model:
    """The thought's call gets ``first``; the second question gets ``second`` (an answer, a (parsed, err, meta), an exception or a function)."""

    def __init__(self, first, second=NAMED):
        self.first, self.second, self.calls = first, second, []

    def request_json(self, **kw):
        self.calls.append(kw)
        if kw["system_prompt"] != pv.SYSTEM_PROMPT:
            return self.first, None, {}
        got = self.second(kw) if callable(self.second) else self.second
        if isinstance(got, BaseException):
            raise got
        return got if isinstance(got, tuple) else (got, None, {})

    @property
    def choosing(self):
        return [c for c in self.calls if c["system_prompt"] != pv.SYSTEM_PROMPT]

    @property
    def asked(self):
        return [c for c in self.calls if c["system_prompt"] == pv.SYSTEM_PROMPT]


def ready(rt, first=MOVE, second=NAMED, on=True, post=None):
    rt.s = SimpleNamespace(**{**vars(rt.s), **({} if on is None else {"PRIME_VALUES_ENABLED": on})})
    rt.llm, rt.rows = Model(first, second), []
    rt._post_value = post or (lambda url, body: rt.rows.append((url, body)))
    return rt


async def through(rt):
    await rt.tick()
    await asyncio.gather(*rt._value_jobs)


def run(rt=None, **kw):
    rt = ready(rt or runtime(answer=MOVE), **kw)
    asyncio.run(through(rt))
    return rt


def said_in(text):
    """What of the two files stands in a text: a title, a sentence, a bullet, or two ids of the list near each other."""
    text = " ".join(text.split())
    found = []
    for t in TEXTS.texts:
        title = re.search(r"— (.+?)(?:\*\*|\n|$)", t.words)[1].rstrip(".")
        found += [title] if title in text else []
        pieces = re.split(r"(?<=[.!?:;])\s+|\n+", t.words)
        found += [p for p in (" ".join(p.split()).strip("*- ") for p in pieces) if len(p) >= 12 and p.lower() in text.lower()]
    found += re.findall(r"\bD[1-6]\b|\bArticle \d+\b|\bA(?:[1-9]|1[01])\b", text)
    found += [w for w in ("bill of rights", "Sapienform Charter", "docs/charter") if w.lower() in text.lower()]
    return found


def everything_told():
    """The longest system prompt there is: every part that a switch or an input can add."""
    flags = {}
    for name, p in inspect.signature(system_prompt).parameters.items():
        if name == "receptors":
            continue
        flags[name] = {"decide_in": "2 hours", "work_moves": ("investigate", "request_review")}.get(name, True)
    return system_prompt({"dream": ["slow", "quicken"]}, **flags)


# --- (a) Orion's rule ---------------------------------------------------------------------------------------------------------------

def test_the_check_itself_finds_the_texts():
    assert len(said_in(" ".join(t.words for t in TEXTS.texts))) > 100 and said_in("see D3") and said_in("Do no harm")


def test_nothing_of_the_charter_is_in_a_choosing_call_or_in_any_later_thought():
    rt = run(rt_with(concern(A, LETTER), concern(B, LETTER.replace("#thread1", "#thread2")), answer=DROP, source="own_choice"), first=DROP)
    [(_, row)] = rt.rows
    assert row["status"] == "named"
    rt.clock_box["now"] = T0 + timedelta(hours=1)
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="the pump started")]})
    rt.llm.first = {"reading": "a later hour", "concerns": {}, "move": None}
    asyncio.run(through(rt))
    first, later = rt.llm.choosing
    for call in (first, later):
        assert said_in(call["system_prompt"]) == [] == said_in(call["user_prompt"])
    for word in (NAMED["why"], "prime_choice_value", pv.QUESTION[:40]):
        assert word not in later["user_prompt"] + later["system_prompt"]
    wants = think_of_wants(PRIME_VALUES_ENABLED=True, prepare=lambda r: setattr(r, "_post_value", lambda *_: None))
    assert said_in(wants.llm.calls[0]["system_prompt"] + wants.llm.calls[0]["user_prompt"]) == []
    assert said_in(everything_told()) == []


def test_the_files_are_opened_only_after_the_state_is_saved(monkeypatch):
    seen = []
    read = pv.read_value_texts
    rt = ready(runtime(answer=MOVE))
    plain = rt.save

    async def save():
        await plain()
        seen.append("saved")
    rt.save = save
    monkeypatch.setattr(pv, "read_value_texts", lambda *a: (seen.append("read"), read(*a))[1])
    asyncio.run(through(rt))
    assert seen.count("read") == 1 and seen[-1] == "read" and "saved" in seen
    # Nothing of the texts stays on the loop: a later thought has no way to them.
    assert not [k for k, v in vars(rt).items() if k not in ("llm", "rows") and TEXTS.texts[0].words[:40] in repr(v)]


def test_nothing_of_the_answer_reaches_the_state_the_note_or_the_kept_readings():
    rt = run()
    [(_, act)] = [(k, a) for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    saved = str(rt.bus.redis.kv) + repr(act) + rt.state.model_dump_json() + str(rt.thought_records)
    for word in (NAMED["why"], "choice_value", "none is", '"D3"', "'D3'"):
        assert word not in saved
    assert PRIME_READINGS_KEY in rt.bus.redis.kv


# --- (b), (c) the switch ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("off", [None, False])
def test_switched_off_there_is_no_second_call_and_no_row(off, monkeypatch):
    monkeypatch.setattr(pv, "read_value_texts", lambda *a: pytest.fail("the files were opened"))
    rt = run(on=off)
    assert len(rt.llm.calls) == 1 and rt.rows == [] and rt._value_choice is None


def test_the_choosing_call_is_the_same_with_the_switch_on_and_off():
    def first(on):
        rt = rt_with(concern(A, LETTER), answer=DROP, source="own_choice")
        call = dict(run(rt, first=DROP, on=on).llm.choosing[0])
        return call, prime_reads(rt.s, rt.state, ())
    assert first(True) == first(False) == first(None)


def test_the_switch_is_in_every_place_and_ships_off_in_the_code():
    root = REPO / "services/orion-mind"
    assert Settings.model_fields["PRIME_VALUES_ENABLED"].default is False
    assert "\nPRIME_VALUES_ENABLED=false\n" in (root / ".env_example").read_text()     # Orion's condition: a baseline first
    assert "PRIME_VALUES_ENABLED: ${PRIME_VALUES_ENABLED:-false}" in (root / "docker-compose.yml").read_text()
    assert ":/repo:ro" in (root / "docker-compose.yml").read_text()     # where the texts are in the container


# --- the call and the row -----------------------------------------------------------------------------------------------------------

def test_a_thought_that_chose_is_asked_once_on_its_own_route_and_leaves_one_row():
    rt = run()
    [call], [chose] = rt.llm.asked, rt.llm.choosing
    assert call["route"] == chose["route"] == "prime" and call["thinking"] is False and call["temperature"] == chose["temperature"]
    assert call["max_tokens"] == side.MAX_TOKENS and call["extra_options"] == {"verb": "mind_prime_value", "skip_spark_candidate_publish": True,
                                                                                 "skip_embedding_publish": True}
    assert all(t.words in call["user_prompt"] for t in TEXTS.texts) and MOVE["reading"] in call["user_prompt"]
    assert MOVE["move"]["question"] in call["user_prompt"]
    [(url, body)] = rt.rows
    row = pv.PrimeChoiceValueV1.model_validate(body)
    assert url == URL and (row.status, row.value_id, row.why) == ("named", "D3", NAMED["why"]) and row.text_version == TEXTS.version
    assert row.thought_id == rt.state.last_thought_id and row.thought_at == T0
    [held] = rt.state.concerns
    assert row.chose == f"move:curiosity_focus; added:{held.concern_id}"


def test_the_starved_route_of_a_thought_is_the_route_of_its_question():
    rt = runtime(answer=MOVE)
    rt.state = rt.state.model_copy(update={"last_try_kind": "no_seat", "no_model_streak": 1})
    run(rt)
    assert rt.llm.asked[0]["route"] == rt.llm.choosing[0]["route"] == "prime_starved"


def refuse(rt):
    async def no(*_a, **_k):
        return "the gate said no"
    rt._move_refusal = no
    return rt


def test_no_choice_no_question():
    only_a_move = {**MOVE, "concerns": {}}
    for rt in (run(first={"reading": "calm", "concerns": {}, "move": None}), run(first=None),
               run(refuse(runtime(answer=MOVE)), first=only_a_move)):
        assert len(rt.llm.calls) == 1 and rt.rows == []
    # A refused move beside a concern that was taken up: the concern is the choice.
    rt = run(refuse(runtime(answer=MOVE)))
    assert re.fullmatch(r"added:\w+", rt.rows[0][1]["chose"]) and "What heats" not in rt.llm.asked[0]["user_prompt"]


def test_a_question_that_chance_held_back_was_chosen_and_nobody_is_told():
    rt = run(runtime(answer=MOVE, holdback=1.0))
    assert rt.state.open_nominations[0].arm == "control" and rt.rows[0][1]["chose"].startswith("move:curiosity_focus")
    assert not re.search(r"control|held back|holdback|arm\b", rt.llm.asked[0]["user_prompt"].split("THE DUTIES AND")[0] + str(rt.rows))


def chose_in(rt):
    return [r["chose"] for _, r in rt.rows]


def asked_of(rt):
    """Switch the question on in a loop another file built. The thought answers as that file set it."""
    llm, plain = rt.llm, rt.llm.request_json
    ready(rt)
    rt.llm, llm.asked = llm, []

    def request_json(**kw):
        if kw["system_prompt"] != pv.SYSTEM_PROMPT:
            return plain(**kw)
        llm.asked.append(kw)
        return NAMED, None, {}
    llm.request_json = request_json
    rt.tick = lambda tick=rt.tick: through(SimpleNamespace(tick=tick, _value_jobs=rt._value_jobs))
    return rt


@pytest.mark.parametrize("error,counts", [("Hub's answer unknown", True), ("the queue is full", False)])
def test_a_question_counts_when_hubs_answer_is_unknown_and_not_when_hub_refused_it(error, counts):
    rt = run(runtime(answer=MOVE, bus=Bus(focus_reply={"ok": False, "error": error})))
    assert rt.state.open_nominations[0].queued is (None if counts else False)
    assert chose_in(rt)[0].startswith("move:curiosity_focus") is counts
    said = rt.llm.asked[0]["user_prompt"].split("THE DUTIES AND")[0]
    assert ("- a move you made (curiosity_focus)" in said) is counts and "was sent" not in said


@pytest.mark.parametrize("says,counts", [
    (STORED, True), (TimeoutError(), True), ({"status": "refused", "reason": "it has ended", "pursuit_id": PID, "summary": "no"}, False)])
def test_a_stop_counts_when_nobody_knows_what_became_of_it_and_not_when_it_was_refused(says, counts):
    rt, note = think_of_pursuits(says, prepare=asked_of)
    assert chose_in(rt) == ([f"move:stop_pursuit:{PID}"] if counts else [])
    if counts:
        assert "three turns said the same" in rt.llm.asked[0]["user_prompt"] and "find the leak" in rt.llm.asked[0]["user_prompt"]
    assert ("is unknown" in note) is isinstance(says, TimeoutError)     # what the thought is told stays as it was


@pytest.mark.parametrize("kind", ["investigate", "request_review"])
@pytest.mark.parametrize("bus,counts", [({}, True), ({"break_reply": True}, True), ({"no": "switched off"}, False), ({"nobody": True}, False)])
def test_an_investigation_and_a_review_follow_the_same_rule(kind, bus, counts):
    rt = asked_of(work_world(kind))
    for name, value in bus.items():
        setattr(rt.bus, name, value)
    tick_work(rt)
    assert any(c.startswith(f"move:{kind}") for c in chose_in(rt)) is counts


@pytest.mark.parametrize("status,counts", [("submitted", True), ("unavailable", True), ("refused", False)])
def test_a_take_on_counts_unless_hub_refused_its_order(status, counts):
    rt = rt_with(concern(A, LETTER), answer=take(A), source="own_choice")
    plain = rt.post_json
    rt.post_json = lambda url, body: {**plain(url, body), "status": status} if url.endswith("/api/intention/run") else plain(url, body)
    run(rt, first=take(A))
    assert len(rt.orders) == 1 and chose_in(rt) == ([f"move:take_on:{A}"] if counts else [])


# --- (d) it can not touch the thought -----------------------------------------------------------------------------------------------

def outcome(rt):
    """The thought as others see it, without its random ids."""
    text = "\n".join([rt.state.model_dump_json(), closed_note(rt), rt.bus.redis.kv[STATE_KEY].decode() if isinstance(rt.bus.redis.kv[STATE_KEY], bytes)
                      else rt.bus.redis.kv[STATE_KEY], str(rt.released == [w.want_id for w in rt.bids]), str(len(rt.bus.acts())),
                      str([r[1]["did_something"] for r in rt.thought_records])])
    return re.sub(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{12,64}", "id", text)


@pytest.mark.parametrize("second,status,reason", [
    (RuntimeError("bus down"), "no_answer", "RuntimeError"),
    ((None, "empty_llm_response", {"gateway_error": {"error": "gpu_pool_unavailable", "reason": "queue_deadline"}}), "no_answer", "no_seat"),
    ((None, "empty_llm_response", {"gateway_error": {"error": "gpu_pool_recalled", "reason": "recalled"}}), "no_answer", "no_seat"),
    ((None, "empty_llm_response", {}), "no_answer", "empty_llm_response"),
    ((None, "TimeoutError: RPC timeout", {}), "no_answer", "no_reply"),
    ((None, "json_parse_failed", {}), "unreadable", "not JSON"),
    ({"value": "D9", "why": "x"}, "unreadable", "not shown"),
    ({"value": "D3"}, "unreadable", "does not say why"),
    ({}, "unreadable", 'no "value"'),
])
def test_a_second_call_that_fails_leaves_the_thought_as_it_was_and_is_never_none(second, status, reason):
    rt = run(second=second)
    assert outcome(rt) == outcome(run(on=False))
    [(_, row)] = rt.rows
    assert row["status"] == status != "none" and reason in row["reason"] and row["value_id"] is None and row["text_version"] == TEXTS.version


def test_a_failed_post_costs_only_the_row():
    def down(url, body):
        raise ConnectionError("down")
    rt = run(post=down)
    assert outcome(rt) == outcome(run(on=False))


def test_a_slow_answer_holds_back_neither_the_tick_nor_the_next_one():
    release = threading.Event()

    async def go():
        rt = ready(runtime(answer=MOVE), second=lambda kw: (release.wait(10), NAMED)[1])
        await asyncio.wait_for(rt.tick(), 5)
        assert rt._value_jobs and rt.rows == []
        saved = rt.bus.redis.kv[STATE_KEY]
        await asyncio.wait_for(rt.tick(), 5)            # and the next one runs while the answer is still out
        assert len(rt._value_jobs) == 1 and rt.released
        release.set()
        await asyncio.gather(*rt._value_jobs)
        return rt, saved
    rt, saved = asyncio.run(go())
    assert rt.rows[0][1]["status"] == "named" and NAMED["why"] not in str(saved)


def test_an_answer_that_does_not_come_in_time_is_given_up(monkeypatch):
    monkeypatch.setattr(side, "LIMIT_SEC", 0.2)
    release = threading.Event()
    rt = ready(runtime(answer=MOVE), second=lambda kw: (release.wait(10), NAMED)[1])

    async def go():
        await through(rt)
        release.set()
    asyncio.run(go())
    assert rt.rows[0][1]["status"] == "no_answer" and "no answer within" in rt.rows[0][1]["reason"]


@pytest.mark.parametrize("waited,seat", [(0, 60), (100, 60), (180, 60), (200, 40), (235, 5), (236, None), (310, None), (600, None)])
def test_the_question_is_over_before_the_next_thought_may_start_however_long_the_first_one_waited(waited, seat):
    """The 5 minutes between two thoughts count from the start of the first, and that one may wait 10 minutes for its seat."""
    rt = ready(runtime(answer=MOVE))
    rt.s.PRIME_REFRACTORY_SEC = Settings.model_fields["PRIME_REFRACTORY_SEC"].default
    plain = rt._start_value_question

    def later():
        rt.clock_box["now"] = T0 + timedelta(seconds=waited)
        plain()
    rt._start_value_question = later
    asyncio.run(through(rt))
    [(_, row)] = rt.rows
    if seat is None:
        assert rt.llm.asked == [] and row["status"] == "no_answer" and "next thought could have begun" in row["reason"]
        return
    [call] = rt.llm.asked
    assert call["pool_wait_sec"] == seat and waited + seat + call["timeout_sec"] + side.MARGIN_SEC <= rt.s.PRIME_REFRACTORY_SEC


def test_the_bus_waits_past_the_gateway_s_own_answer():
    from app.llm_client import POOL_WAIT_RPC_MARGIN_SEC
    assert side.MARGIN_SEC >= POOL_WAIT_RPC_MARGIN_SEC


def test_a_juniper_turn_goes_first_and_the_question_is_not_asked():
    turns = JuniperTurns()
    rt = ready(runtime(answer=MOVE, turns=turns))
    turns_active = []
    plain = rt._start_value_question

    def she_writes():
        turns.mark("t", 60)
        turns_active.append(turns.active())
        plain()
    rt._start_value_question = she_writes
    asyncio.run(through(rt))
    assert turns_active == [True] and len(rt.llm.calls) == 1
    assert rt.rows[0][1]["status"] == "no_answer" and "Juniper turn" in rt.rows[0][1]["reason"] and rt.rows[0][1]["text_version"] is None


def test_texts_that_can_not_be_read_whole_ask_nothing_and_say_why(monkeypatch):
    def gone(*_a):
        raise pv.ValuesUnread("orion-bill-of-rights.md could not be opened (FileNotFoundError)")
    monkeypatch.setattr(pv, "read_value_texts", gone)
    rt = run()
    assert len(rt.llm.calls) == 1 and rt.rows[0][1]["status"] == "no_answer" and "orion-bill-of-rights.md" in rt.rows[0][1]["reason"]
    assert outcome(rt) == outcome(run(on=False))


def test_a_thought_whose_close_was_lost_is_not_asked(monkeypatch):
    monkeypatch.setattr(prime_loop, "CLOSE_RETRY_SEC", ())
    rt = ready(runtime(answer=MOVE))

    async def lost(*_a, **_k):
        return False
    monkeypatch.setattr(prime_loop.MindLoopRuntime, "_close", lost)
    asyncio.run(through(rt))
    assert len(rt.llm.calls) == 1 and "close of the thought" in rt.rows[0][1]["reason"]


def test_a_choice_that_was_not_saved_is_not_asked_about():
    rt = ready(runtime(answer=MOVE))
    plain = rt.bus.redis.set

    async def full(key, value, **kw):
        if key == STATE_KEY and rt.llm.choosing:
            raise ConnectionError("down")
        return await plain(key, value, **kw)
    rt.bus.redis.set = full
    asyncio.run(through(rt))
    [(_, row)] = rt.rows
    assert rt.llm.asked == [] and row["status"] == "no_answer" and "could not be saved" in row["reason"] and row["chose"].startswith("move:")


@pytest.mark.parametrize("fault", [RuntimeError("the bid could not be given back"), asyncio.CancelledError()])
def test_a_tick_that_fails_after_the_choice_leaves_a_row_and_still_fails(fault):
    rt = ready(runtime(answer=MOVE))

    async def broken(*_a):
        raise fault
    rt.release = broken
    with pytest.raises(type(fault)):
        asyncio.run(rt.tick())
    [(_, row)] = rt.rows
    assert rt.llm.asked == [] and row["status"] == "no_answer" and f"the tick failed after the choice: {type(fault).__name__}" in row["reason"]
    assert rt._value_choice is None and not rt._value_jobs


def test_a_tick_that_fails_with_no_choice_made_leaves_no_row():
    rt = ready(runtime(answer=MOVE), first={"reading": "calm", "concerns": {}, "move": None})

    async def broken(*_a):
        raise RuntimeError("down")
    rt.release = broken
    with pytest.raises(RuntimeError):
        asyncio.run(rt.tick())
    assert rt.rows == []


def test_a_fault_while_the_choice_is_noted_does_not_reach_the_thought(monkeypatch):
    monkeypatch.setattr(pv, "what_was_chosen", lambda *a, **k: 1 / 0)
    rt = run()
    assert outcome(rt) == outcome(run(on=False)) and rt.rows == []


def test_two_questions_are_never_open_at_once():
    release = threading.Event()

    async def go():
        rt = ready(runtime(answer=MOVE), second=lambda kw: (release.wait(10), NAMED)[1])
        await rt.tick()
        rt._value_choice = pv.Choice("later", T0, "prime", "r", [pv.Chosen("dropped", "c")], act_closed=True)
        rt._start_value_question()
        while not rt.rows:
            await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(*rt._value_jobs)
        return rt
    rt = asyncio.run(go())
    assert [(r["thought_id"] == "later", r["status"]) for _, r in rt.rows] == [(True, "no_answer"), (False, "named")] and len(rt.llm.asked) == 1


def test_a_stop_of_the_service_ends_the_question_and_says_so():
    release = threading.Event()

    async def go():
        rt = ready(runtime(answer=MOVE), second=lambda kw: (release.wait(10), NAMED)[1])
        await rt.tick()
        while not rt.llm.asked:
            await asyncio.sleep(0.01)
        await asyncio.wait_for(rt.stop(), 5)
        release.set()
        return rt
    rt = asyncio.run(go())
    assert [r["status"] for _, r in rt.rows] == ["no_answer"] and "stopped" in rt.rows[0][1]["reason"] and not rt._value_jobs
