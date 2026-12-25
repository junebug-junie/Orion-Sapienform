"""Prime asks a camera a question: the rules (orion/prime/look.py) and both ends of its cortex verb (orion/prime/look_verb.py).

Every room here is invented."""
from __future__ import annotations

import hashlib
import inspect
import itertools
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.exploration.commission_look import PRIME_TRIGGER
from orion.grammar.promise_acts import is_void_note
from orion.prime import look as lk
from orion.prime import look_verb as lv
from orion.prime.reads import prime_reads
from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, apply_answer, build_frame, parse_answer, summary_note, system_prompt
from orion.schemas.prime_look import CameraAnswerV1, PrimeLookAskV1, PrimeLookResultV1
from orion.schemas.temporal_self import NOW_LABEL_MAX

T0 = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
RAW = {"kind": "look", "camera": "office", "question": "Is there a red box on the shelf?", "why": "I want to know if it was moved"}


def look(thought="t1", at=T0, **kw):
    move = lk.lift({**RAW, **kw})
    return lk.new_look(move, thought_id=thought, thought_act_id="act1", now=at, concern_id=None)


def answered(k, words="A red box stands on the shelf.", status="answered", at=T0 + timedelta(seconds=20)):
    return lk.ended(k, PrimeLookResultV1(look_id=k.look_id, status=status, answer=words, picture_at=T0), at)


def state(*looks):
    return lk.PrimeLooksStateV1(looks=list(looks))


# --- off: byte for byte what Prime got before ------------------------------------------------------------------------------------------

# Made with this same function on main at d2fb50379f and again at f05697fc1c, before the move existed: every prompt there is, two frames, what Prime is told about a move
# it does not have, and what the attention test records that Prime reads. If you changed one of those on purpose, print ``before()`` and put the
# new value here.
BEFORE = "a70da7a3169c19c2e833889d23946ad187ebf2493ad685eba1ea57a1879b6a6f"


def before():
    flags = [n for n, p in inspect.signature(system_prompt).parameters.items() if p.default is False]
    said = [system_prompt(rec, **dict(zip(flags, on)), **({"decide_in": d} if d else {})) for rec in (None, {"curiosity": ("slow", "quicken")})
            for on in itertools.product((False, True), repeat=len(flags)) for d in ((None, "3 days") if on[flags.index("take_on")] else (None,))]
    said.append(build_frame(PrimeStateV1(), FrameInputs(now=T0)))
    said.append(build_frame(PrimeStateV1(), FrameInputs(now=T0, processes=["one look runs"], sitting_line="someone plays")))
    answer, _ = parse_answer({"reading": "r", "move": {"kind": "look", "camera": "office", "question": "q"}})
    said.append(answer.model_dump_json())
    applied = apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=False)
    said += [str(applied.move_refusal), summary_note(applied)]
    said += prime_reads(SimpleNamespace(PRIME_EXPLORER_URL="http://x"), PrimeStateV1(), ())
    return hashlib.sha256("\0".join(said).encode()).hexdigest()


def test_off_every_word_prime_gets_is_what_it_was():
    assert before() == BEFORE


def test_the_switch_and_the_limit_are_in_what_the_attention_test_records():
    off = SimpleNamespace(PRIME_LOOK_ENABLED=False, PRIME_LOOK_DAILY_LIMIT=6)
    on = SimpleNamespace(PRIME_LOOK_ENABLED=True, PRIME_LOOK_DAILY_LIMIT=6)
    more = SimpleNamespace(PRIME_LOOK_ENABLED=True, PRIME_LOOK_DAILY_LIMIT=9)
    reads = [set(prime_reads(s, PrimeStateV1(), ())) for s in (off, on, more)]
    assert reads[1] - reads[0] == {"move: look", "PRIME_LOOK_DAILY_LIMIT=6", lk.HEADER} and reads[2] - reads[1] == {"PRIME_LOOK_DAILY_LIMIT=9"}


@pytest.mark.parametrize("processes", [False, True])
def test_on_the_prompt_names_the_move_once_in_its_list_and_describes_it(processes):
    plain = system_prompt(None, processes=processes)
    prompt = lk.with_look_move(plain, limit=6)
    [step] = [line for line in prompt.splitlines() if line.startswith("3. choose at most one move")]
    assert step.count("look)") == 1 and "), or none;" in step
    assert prompt.count('"kind": "look"') == 1 and "at most 6 in 24 hours" in prompt and "You can not ask the doorbell and the laptop" in prompt
    assert "The one move you have today:" not in prompt     # it has two now


# --- what Prime wrote ------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, said", [
    ({"camera": None}, "no camera was named"), ({"camera": 7}, "no camera was named"), ({"camera": ["office"]}, "no camera was named"),
    ({"camera": "doorbell"}, "there is no camera 'doorbell'"), ({"camera": "office; walkway"}, "there is no camera"),
    ({"question": None}, "no question"), ({"question": " ?! "}, "no question"), ({"question": {"a": 1}}, "no question"),
    ({"question": "x" * 301}, "301 characters"), ({"why": ""}, "does not say why"), ({"why": 3}, "does not say why")])
def test_an_odd_look_is_a_refusal_that_can_be_read(change, said):
    assert said in lk.move_problem(lk.lift({**RAW, **change}))


@pytest.mark.parametrize("change", [{}, {"camera": " Office "}, {"expect": 5}, {"concern_id": 9}, {"extra": "x"}, {"question": "x" * 300}])
def test_a_look_that_can_be_read_is_read(change):
    move = lk.lift({**RAW, **change})
    assert lk.move_problem(move) is None and look(**change).camera == "office"


def test_only_a_look_is_lifted_and_a_bare_word_is_one_with_nothing_in_it():
    assert lk.lift({"kind": "steer"}) is None and lk.lift(None) is None and lk.lift(["look"]) is None
    assert "no camera" in lk.move_problem(lk.lift("look"))


def test_the_concern_it_is_for():
    move = lambda cid: lk.lift({**RAW, "concern_id": cid})  # noqa: E731
    assert lk.concern_of(move("c1"), held={"c1"}, added=()) == "c1" and lk.concern_of(move("gone"), held={"c1"}, added=()) is None
    assert lk.concern_of(move("new"), held=(), added=["c9"]) == "c9" and lk.concern_of(move("new"), held=(), added=()) is None


# --- limits -------------------------------------------------------------------------------------------------------------------------------------


def test_one_at_a_time_and_so_many_a_day():
    first = look("t0", T0 - timedelta(hours=23))
    assert "not come back yet" in lk.refusal(state(first), T0, limit=6)
    done = [answered(look(f"t{i}", T0 - timedelta(hours=23))) for i in range(2)]
    assert "asked for 2 looks" in lk.refusal(state(*done), T0, limit=2) and lk.refusal(state(*done), T0, limit=3) is None
    assert lk.refusal(state(*done), T0 + timedelta(hours=1), limit=2) is None       # any 24 hours, not a calendar day
    assert lk.refusal(state(), T0, limit=0)


@pytest.mark.parametrize("pool, said", [
    (None, "did not say"), ({}, "did not say"), ({"shed": {}, "queue_depth": None}, "did not say"), ("busy", "did not say"),
    ({"shed": {"blocked": {"system": "strain_shed"}}, "queue_depth": {}}, "holding back"),
    ({"shed": {"blocked": {}}, "queue_depth": {"chat": 2}}, "is full now"),
    ({"shed": {"blocked": {}}, "queue_depth": {"chat": 0}}, None), ({"shed": {"blocked": {"background": "x"}}, "queue_depth": {}}, None)])
def test_no_look_without_room_on_the_pool(pool, said):
    why = lk.pool_refusal(pool)
    assert why is None if said is None else said in why


def test_an_open_look_is_never_forgotten_and_an_old_one_is():
    old_open, old_done = look("a", T0 - timedelta(days=5)), answered(look("b", T0 - timedelta(days=5)))
    kept = state(old_open, old_done).put(look("c"), T0)
    assert {k.thought_id for k in kept.looks} == {"a", "c"}


# --- what the model is asked, and what it said ----------------------------------------------------------------------------------------------------


def test_the_model_is_told_not_to_say_who_and_not_to_guess():
    prompt = lk.model_prompt("Who is there?", camera="walkway", picture_at=T0)
    assert "Do not say or guess who a person is, even when the question asks" in prompt and "CANNOT TELL" in prompt
    assert "one still picture from the walkway camera" in prompt and "2026-12-25 12:00:00 UTC" in prompt
    assert prompt.endswith("Question: Who is there?")
    for name in ("Juniper", "Orion"):
        assert name not in prompt


@pytest.mark.parametrize("text, finish, status", [
    ("ANSWER: A red box stands on the shelf.", "stop", "answered"), ("ANSWER: No.", "stop", "answered"), ("answer: None", "stop", "answered"),
    ("ANSWER: 0", None, "answered"), ("**ANSWER:** two", "stop", "answered"), ("<think>hm</think>ANSWER: Two boxes.", "stop", "answered"),
    ("ANSWER: Error: is written on the screen in red.", "stop", "answered"), ("ANSWER: I can not tell the two mugs apart, but there are two.", "stop", "answered"),
    ("ANSWER: I cannot tell from this picture.", "stop", "cannot_tell"), ("ANSWER: Can not tell, it is too dark.", "stop", "cannot_tell"),
    ("ANSWER: Cannot tell", "stop", "cannot_tell"), ("ANSWER: I cannot tell.", "stop", "cannot_tell"),
    ("ANSWER: It is not clear from this picture.", "stop", "answered"),       # the known limit: no list of ways to say it
    ("CANNOT TELL: the shelf is outside the picture.", "stop", "cannot_tell"), ("**Can not tell:** too dark", "stop", "cannot_tell"),
    ("CANNOT TELL", "stop", "cannot_tell"), ("ANSWER: CANNOT TELL: too dark", "stop", "cannot_tell"),
    ("", "stop", "failed"), (None, "stop", "failed"), ("  \n", "stop", "failed"), ("...", "stop", "failed"), ("<think>hm", "stop", "failed"),
    ("ANSWER:", "stop", "failed"), ("ANSWER: ...", "stop", "failed"), ("ANSWER: <answer>", "stop", "failed"), ("ANSWER: [your answer]", "stop", "failed"),
    ("ANSWER: N/A", "stop", "failed"), ("[Error: upstream 502]", "stop", "failed"), ("ANSWER: A red box stands on the", "length", "failed"),
    # It does not say which of the two it is, so nobody guesses.
    ("From this picture I cannot tell.", "stop", "failed"), ("Unable to tell; it is too dark.", "stop", "failed"),
    ("Can not tell apart the two mugs, but there are two.", "stop", "failed"), ("A red box stands on the shelf.", "stop", "failed")])
def test_only_words_about_the_picture_are_an_answer(text, finish, status):
    said = lk.read_reply(text, finish_reason=finish)
    assert said.status == status and said.words.strip()
    assert status != "failed" or "box" not in said.words and "502" not in said.words      # a reason goes to logs


def test_a_long_answer_is_cut_at_a_word_and_says_so():
    said = lk.read_reply("ANSWER: " + "box " * 400)
    assert len(said.words) <= 800 and said.words.endswith("box…")


# --- what comes of it ----------------------------------------------------------------------------------------------------------------------------------


def test_only_a_real_answer_is_an_experience_and_only_a_full_answer_produced_something():
    k = look(expect="yes")
    exp = lk.experience_of(answered(k))
    assert exp.stream_id == "cam0" and exp.expected == "yes" and exp.answered_at == T0 + timedelta(seconds=20)
    assert lk.experience_of(answered(k, "the shelf is not in it", "cannot_tell")).status == "cannot_tell"
    for status in ("no_picture", "failed", "refused", "unknown"):
        bad = lk.ended(k, PrimeLookResultV1(look_id=k.look_id, status=status, reason="why"), T0)
        assert lk.experience_of(bad) is None and lk.close_note(bad).startswith("failed:")
    kept = {"stored": True}
    assert lk.close_note(answered(k).model_copy(update=kept)) == f"answered: see {k.event_id} (expected: yes)"      # what was seen is kept once, in the experience
    assert is_void_note(lk.close_note(answered(k, "too dark", "cannot_tell").model_copy(update=kept)))        # no grade: nobody could see how it was
    for status in ("answered", "cannot_tell"):      # the answer was lost: the ledger says so, without the words
        lost = lk.close_note(answered(k, "too dark", status).model_copy(update={"store_tries": 2}))
        assert lost.startswith("failed: the camera answered") and "not stored after 2 tries" in lost and "too dark" not in lost


@pytest.mark.parametrize("status", ["answered", "cannot_tell"])
def test_the_line_any_reader_gets_holds_the_answer_the_time_and_the_camera_and_fits(status):
    k = look(question="Is there a red box " + "on the shelf " * 20)
    line = lk.label(lk.experience_of(answered(k, "A red box stands on the shelf " * 20, status)))
    assert len(line) + len("walkway") - len("office") <= NOW_LABEL_MAX and line.startswith("office camera, one still picture at 12:00 UTC:") and "(asked: Is there a red box" in line


def test_nothing_takes_a_name_out_of_an_answer_so_a_leak_can_be_found_in_both_places():
    """Only the model is told not to name anyone (model_prompt). This shows what happens when it does: a check that is added later changes it."""
    k = answered(look(question="Is Alex at the desk?"), "Alex sits at the desk.")
    kept = lk.experience_of(k)
    assert "Alex sits" in lk.label(kept) and "Is Alex at" in lk.label(kept)                 # temporal_self_event.label
    assert "Alex" in kept.model_dump(mode="json")["answer"] and "Alex" in kept.question     # payload_json
    assert "Alex sits" in lk.frame_lines(state(k.model_copy(update={"stored": True})), T0, citable=())[0]
    assert "Alex" not in lk.close_note(k.model_copy(update={"stored": True}))               # the ledger keeps no words of the answer


def test_the_act_is_primes_and_names_the_camera():
    act = lk.look_act(look(), horizon_sec=100)
    assert (act.actor, act.verb, act.object_ref, act.parent_act_id) == ("prime", "look", "camera:office", "act1")
    assert lk.look_act(look(), horizon_sec=100).act_id == act.act_id != lk.look_act(look("t2"), horizon_sec=100).act_id


def test_the_frame_shows_what_came_back_first_and_says_when_the_picture_was_taken():
    k = answered(look(expect="yes")).model_copy(update={"stored": True})
    later = T0 + timedelta(minutes=9)
    lines = lk.frame_lines(state(k), later, citable=[k.event_id])
    [line] = lines
    assert f"[experience:{k.event_id}]" in line and "9 min ago" in line and "A red box stands on the shelf." in line and "You expected: 'yes'" in line
    assert "no id you can cite" in lk.frame_lines(state(k), later, citable=[])[0]
    frame = build_frame(PrimeStateV1(), FrameInputs(now=later, looked=lines))
    assert frame.index(lk.HEADER) < frame.index("WHAT CHANGED SINCE YOUR LAST THOUGHT") and "not what is there now" in frame


def test_a_failure_and_an_open_look_are_told_and_a_read_or_old_one_is_not():
    failed = lk.ended(look("f"), lk.unknown(look("f").look_id, "nothing came back in 90 seconds"), T0)
    opened = look("o")
    lines = lk.frame_lines(state(failed, opened), T0, citable=())
    assert "this is unknown: nothing came back in 90 seconds" in lines[0] and "No answer yet." in lines[1]
    assert lk.frame_lines(state(failed.model_copy(update={"read_at": T0})), T0, citable=()) == []
    assert lk.frame_lines(state(failed), T0 + timedelta(hours=13), citable=()) == []
    kept = answered(look("a")).model_copy(update={"stored": True})
    assert lk.pins(state(failed, kept), T0) == [kept.event_id]
    fresh = answered(look("a"))         # not stored yet: one more try before a thought reads it without an id
    assert lk.unread(state(fresh), T0) == [] and lk.unread(state(fresh.model_copy(update={"store_tries": 2})), T0)


def test_an_answer_is_offered_again_a_few_times_with_time_between():
    k = answered(look())
    assert lk.store_due(k, k.ended_at) and not lk.store_due(k.model_copy(update={"stored": True}), k.ended_at)
    once = k.model_copy(update={"store_tries": 1})
    assert not lk.store_due(once, k.ended_at) and lk.store_due(once, k.ended_at + timedelta(seconds=60))
    assert not lk.store_due(k.model_copy(update={"store_tries": 5}), k.ended_at + timedelta(days=1))


# --- the cortex verb -----------------------------------------------------------------------------------------------------------------------------------

ASK = PrimeLookAskV1(look_id=lk.look_id_of("t1"), camera="office", question="Is there a red box?", asked_at=T0, answer_within_sec=85)
PRIME = {"trigger_source": PRIME_TRIGGER}


def fwd(post, args=None, origin=PRIME):
    said = lv.forward(args={"look": ASK.model_dump(mode="json")} if args is None else args, origin=origin, council_url="http://council/", post=post)
    # Back through what orion-mind reads.
    reply = {"result": {"steps": [{"result": {lv.SKILL: {"metadata": {"skill_result": said}}}}]}}
    return said, lv.result_of(reply, look_id=ASK.look_id)


def test_the_question_goes_to_the_council_with_less_time_than_the_verb_has():
    seen = []

    def post(url, body, timeout):
        seen.append((url, body, timeout))
        return {"look_id": ASK.look_id, "status": "answered", "answer": "A red box.", "picture_at": T0.isoformat()}
    said, result = fwd(post)
    [(url, body, timeout)] = seen
    assert url == "http://council/looks/prime" and body["answer_within_sec"] < timeout == 85 and body["question"] == ASK.question
    assert result.answer == "A red box." and "red box" not in said["summary"]


def test_only_primes_own_thought_can_ask():
    calls = []
    for origin in (None, {}, {"trigger_source": "chat"}):
        said, result = fwd(lambda *a: calls.append(a), origin=origin)
        assert said["status"] == "refused" and result.status == "refused"
    assert not calls


@pytest.mark.parametrize("args", [{}, {"look": None}, {"look": {}}, {"look": {**ASK.model_dump(mode="json"), "camera": ""}},
                                  {"look": ASK.model_dump(mode="json"), "url": "http://else"}])
def test_bad_arguments_go_nowhere(args):
    calls = []
    said, result = fwd(lambda *a: calls.append(a), args=args)
    assert said["status"] == "refused" and not result.answer and not calls


@pytest.mark.parametrize("raised, status", [
    (TimeoutError(), "unknown"), (urllib.error.URLError(TimeoutError()), "unknown"), (ConnectionRefusedError(), "failed"),
    (urllib.error.HTTPError("u", 422, "x", {}, None), "refused"), (urllib.error.HTTPError("u", 500, "x", {}, None), "failed")])
def test_no_answer_is_never_an_answer(raised, status):
    def post(*a):
        raise raised
    assert fwd(post)[1].status == status


def test_an_answer_about_another_look_or_a_half_one_is_not_taken():
    other = {"look_id": lk.look_id_of("else"), "status": "answered", "answer": "x", "picture_at": T0.isoformat()}
    assert fwd(lambda *a: other)[1].status == "failed"
    assert fwd(lambda *a: {**other, "look_id": ASK.look_id, "picture_at": None})[1].status == "failed"
    reply = {"result": {"steps": [{"result": {lv.SKILL: {"metadata": {"skill_result": {"look": other}}}}}]}}
    assert lv.result_of(reply, look_id=ASK.look_id).status == "unknown"
    for odd in (None, "x", {}, {"result": None}, {"result": {"steps": [None, {"result": {lv.SKILL: "x"}}]}}):
        assert lv.result_of(odd, look_id=ASK.look_id).status == "unknown"


def test_no_reason_and_no_trace_holds_what_was_asked_or_seen():
    from orion.schemas.cortex.schemas import StepExecutionResult

    seen = {"look_id": ASK.look_id, "status": "answered", "answer": "SECRET WORDS", "picture_at": None}
    said, result = fwd(lambda *a: seen)
    assert result.status == "failed" and "SECRET" not in str(said)
    long = {**ASK.model_dump(mode="json"), "question": "PRIVATE " * 60}
    said, _ = fwd(lambda *a: None, args={"look": long})
    assert "PRIVATE" not in str(said) and "question: string_too_long" in said["reason"]
    said, _ = fwd(lambda *a: {**seen, "picture_at": T0.isoformat()})
    step = StepExecutionResult(status="success", verb_name=lv.SKILL, step_name="s", order=0, latency_ms=1, node="n",
                               result={lv.SKILL: {"ok": True, "metadata": {"skill_name": lv.SKILL, "skill_result": said}}, "other": 1})
    other = step.model_copy(update={"result": {"skills.x.v1": {"metadata": {"skill_result": said}}}})
    [cut, same] = lv.without_words([step, other])
    assert "SECRET" not in cut.model_dump_json() and '"answered"' in cut.model_dump_json() and same is other
    assert "SECRET" in step.model_dump_json()       # the reply to orion-mind still has them
    assert lv.without_words(None) == [] and lv.without_words([step.model_copy(update={"result": {lv.SKILL: "x"}})])


def test_what_orion_mind_sends_runs_the_verb_and_nothing_else():
    req = lv.plan_request(ASK, act_id="a1")
    assert req.plan.verb_name == lv.SKILL and req.args.trigger_source == PRIME_TRIGGER and req.args.extra["recall"]["enabled"] is False
    assert req.context["skill_args"] == {"look": ASK.model_dump(mode="json")}


def test_the_offline_eval_passes_and_can_fail(monkeypatch, capsys):
    pytest.importorskip("loguru")
    from orion.prime.evals import run_look_eval as ev

    # Another service's ``app`` may be loaded; the eval needs orion-vision-council's.
    for name in [n for n in sys.modules if n == "app" or n.startswith("app.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert ev.main([]) == 0
    monkeypatch.setattr(lk, "_NOTHING", frozenset())
    assert ev.main([]) == 1 and "FAIL read_right" in capsys.readouterr().out
    for name in [n for n in sys.modules if n == "app" or n.startswith("app.")]:
        sys.modules.pop(name)


def test_the_live_eval_keeps_what_was_seen_out_of_the_repo_and_off_a_busy_pool():
    from orion.prime.evals import run_look_eval as ev

    assert ev.main(["--live"]) == 2
    assert ev.main(["--live", "--bus", "redis://127.0.0.1:1/0", "--percepts-from-here", "http://x", "--out", str(ev.ROOT / "tmp")]) == 2
    assert ev._not_quiet({"shed": {"blocked": {}}, "queue_depth": {"chat": 0, "agent": 2}}) and ev._not_quiet(None)
    assert len(ev.QUESTIONS) == 8 and not [q for q in ev.QUESTIONS if "who" in q.lower() or "person" in q.lower()]


@pytest.mark.parametrize("lease, says", [
    ({"role": "chat", "status": "granted"}, "the chat model is in use (1)"), ({"role": "chat", "status": "queued"}, None),
    ({"role": "agent", "status": "granted"}, None)])
def test_the_live_eval_sees_who_is_using_the_chat_card(monkeypatch, capsys, tmp_path, lease, says):
    """The real read of the pool's state, on a pool that leaves the leases out unless it is asked for them, as the real one does."""
    pytest.importorskip("loguru")
    from orion.core.bus import async_service
    from orion.prime.evals import run_look_eval as ev
    asked = []

    class Bus:
        codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))

        def __init__(self, **_):
            pass

        async def connect(self):
            pass

        close = connect

        async def rpc_request(self, channel, envelope, **_):
            asked.append(dict(envelope.payload))
            leases = [lease] if envelope.payload.get("include_leases", True) else []
            return {"data": {"shed": {"blocked": {}}, "queue_depth": {"chat": 0}, "leases": leases}}

    class Looker:
        def __init__(self, *_, **__):
            pass

        async def answer(self, _bus, ask):
            return PrimeLookResultV1(look_id=ask.look_id, status="cannot_tell", answer="made up", picture_at=T0)
    monkeypatch.setattr(async_service, "OrionBusAsync", Bus)
    monkeypatch.setattr(ev, "_council", lambda: (SimpleNamespace(upload_frame_bytes=None), SimpleNamespace(PrimeLooker=Looker)))
    code = ev.main(["--live", "--bus", "redis://none", "--percepts-from-here", "http://x", "--out", str(tmp_path), "--questions", "1"])
    out = capsys.readouterr().out
    assert len(asked) == 1 and asked[0].get("include_leases", True) is True
    assert (code, f"stopped before question 1: {says}" in out) == ((3, True) if says else (0, False))


def test_no_camera_is_described_by_a_person():
    assert "Juniper" not in lk.move_prompt(6) and set(lk.ABOUT) == set(lk.CAMERAS)


def test_a_stored_answer_can_not_be_blank():
    good = lk.experience_of(answered(look())).model_dump()
    for change in ({"answer": "  "}, {"status": "failed"}, {"picture": "x"}):
        with pytest.raises(ValueError):
            CameraAnswerV1(**{**good, **change})
