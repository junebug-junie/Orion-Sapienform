"""The gate's rules (orion/prime/gate.py), the words Prime writes to Juniper (orion/prime/thought.py) and a general take-on's turn
(orion/prime/intention.py). Design: docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from orion.physiology.attention_pacing import CAP_EXEMPT_DOOR_POLICIES, CAP_EXEMPT_SOURCES
from orion.prime import gate
from orion.prime import intention as it
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import FrameInputs, apply_answer, build_frame, parse_answer, system_prompt
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, IntentionOrderResultV1, IntentionOrderV1
from orion.schemas.prime_gate import PrimeGateAnswerV1, PrimeGateRequestV1, PrimeGateTodayV1, PrimeGateWordsV1, storable
from orion.schemas.registry import resolve
from orion.sql_migration_drift import auto_apply_refusals

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_prime_gate_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql"
T0 = datetime(2026, 12, 24, 5, 30, tzinfo=timezone.utc)


# --- when an email is tried again ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("detail,after", [
    ("ConnectionRefusedError: [Errno 111] Connection refused", "pending"), ("gaierror: [Errno -2] Name or service not known", "pending"),
    ("OSError: [Errno 101] Network is unreachable", "pending"), ("OSError: [Errno 113] No route to host", "pending"),
    ("SMTPAuthenticationError: (535, b'no')", "pending"), ("SMTPSenderRefused: x", "pending"), ("SMTPRecipientsRefused: {}", "pending"),
    ("SMTPDataError: (554, b'refused')", "pending"), ("SMTPConnectError: (421, b'busy')", "pending"),
    # Any of these can be raised after the mail server took the message.
    ("SMTPServerDisconnected: Connection unexpectedly closed", "unknown"), ("SMTPResponseException: (421, b'bye')", "unknown"),
    ("ConnectionResetError: [Errno 104] reset", "unknown"), ("TimeoutError: timed out", "unknown"), ("OSError: [Errno 5] io", "unknown"),
    ("ValueError: x", "unknown"), (None, "unknown"), ("", "unknown")])
def test_a_failed_email_is_tried_again_only_when_it_surely_did_not_go(detail, after):
    assert gate.status_after("failed", detail) == after


@pytest.mark.parametrize("said,after", [("sent", "sent"), ("skipped", "skipped"), ("deferred", "skipped"), ("no_email", "skipped"),
                                        ("pending", "unknown"), (None, "unknown"), ("something new", "unknown")])
def test_every_other_answer(said, after):
    assert gate.status_after(said, "x") == after


@pytest.mark.parametrize("records,after", [
    ({"b": ("sent", None)}, "sent"), ({"a": ("sent", None)}, "sent"), ({"a": ("sent", None), "b": ("failed", "gaierror: x")}, "sent"),
    ({"b": ("failed", "gaierror: x")}, "pending"), ({"b": ("failed", "TimeoutError: x")}, "unknown"), ({"b": ("no_email", "policy")}, "skipped"),
    ({"b": ("pending", None)}, "unknown"), ({"a": ("failed", "gaierror: x")}, "unknown"), ({}, "unknown")])
def test_a_stuck_row_goes_by_notifys_own_record_of_every_try(records, after):
    assert gate.status_from_record(["a", "b"], records) == after


def test_the_tries_are_one_five_and_then_every_thirty_minutes():
    assert [(gate.next_try(n, T0) - T0).total_seconds() / 60 for n in (1, 2, 3, 4, 40)] == [1, 5, 30, 30, 30]


# --- needs juniper -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,ask", [
    ("did it\nNEEDS_JUNIPER: a deploy of orion-hub, so the fix runs", "a deploy of orion-hub, so the fix runs"),
    ("x\n**NEEDS_JUNIPER:** merge PR #1\n\n", "merge PR #1"), ("NEEDS_JUNIPER: a\nand then I finished", None),
    ("x\nNEEDS_JUNIPER:", None), ("I think this needs Juniper to deploy it", None), ("", None), ("x\nNEEDS_JUNIPER: none", None),
    ("NEEDS_JUNIPER: N/A.", None), ("NEEDS_JUNIPER: nothing.", None), ("NEEDS_JUNIPER: no merge is possible without her", "no merge is possible without her"),
    ("the docs say NEEDS_JUNIPER: means a deploy", None)])
def test_only_the_last_line_says_it(text, ask):
    assert gate.needs_juniper(text) == ask


@pytest.mark.parametrize("source,told", [("own_choice", True), ("turn_promise", True), ("attention_win", True), ("project_step", True),
                                         ("project_choice", True), ("chore", False), ("letter_chore", False), ("letter_verify", False), (None, False)])
def test_a_run_is_told_how_to_say_it_unless_its_reply_already_ends_with_a_line_of_its_own(source, told):
    prompt = it.carry_prompt("a" * 16, "the task", source=source)
    assert (gate.NEEDS_MARK in prompt) == told and prompt.endswith(it.CARRY_SUBAGENT_HINT)


# --- how a run ends -------------------------------------------------------------------------------------------------------

def run(status="completed", text="done", **kw):
    return {"status": status, "harness_steps": {INTENTION_CARRY_STEP_KEY: {"text": text}}, **kw}


@pytest.mark.parametrize("source,the_run,delivered,state", [
    ("own_choice", run("running"), None, None), ("own_choice", None, None, None),
    ("own_choice", run("failed", error="boom"), None, "did_not_work"), ("own_choice", run("abandoned"), None, "did_not_work"),
    ("own_choice", run("cancelled"), None, "stopped"), ("own_choice", run(text="  "), None, "did_not_work"),
    ("own_choice", run(text="x\nNEEDS_JUNIPER: a merge"), None, "needs_juniper"),
    ("own_choice", run(), None, None), ("own_choice", run(), ("already_delivered", ""), "done"), ("turn_promise", run(), ("published", ""), None),
    ("own_choice", run(), ("failed", "empty"), "did_not_work"), ("own_choice", run(), ("refused", "x"), "did_not_work"),
    ("chore", run(text="x\nBLOCKED: a secret"), None, None), ("chore", run(text="x\nBLOCKED: a secret"), ("already_delivered", ""), "did_not_work"), ("chore", run(text="just words"), None, "did_not_work"),
    ("chore", run(text="https://github.com/a/b/pull/7"), ("already_delivered", "pull request x"), "done"),
    ("letter_chore", run(), ("already_delivered", "blocked: x"), "did_not_work"), ("letter_chore", run(), ("already_delivered", "unclear: x"), "did_not_work"),
    ("letter_chore", run(), ("already_delivered", "nothing to fix: x"), "done"),
    # A chore's reply has its own last line, so this one is not read there.
    ("letter_chore", run(text="x\nNEEDS_JUNIPER: a merge"), None, None)])
def test_every_run_gets_the_end_its_own_record_says(source, the_run, delivered, state):
    end = gate.end_of_run(source, the_run, now=T0, deadline_at=T0 + timedelta(hours=1), delivered=delivered)
    assert (end.state if end else None) == state


def test_a_blocked_chore_already_emails_her_so_the_gate_does_not():
    blocked = run(text="x\nBLOCKED: a secret")
    end = gate.end_of_run("chore", blocked, now=T0, deadline_at=None, delivered=("already_delivered", ""))
    assert end.told_by and "a secret" in end.reason
    # Its own email goes out with the delivery. Until then nobody was told, and with no delivery this one goes.
    assert gate.end_of_run("chore", blocked, now=T0, deadline_at=T0) is None
    assert gate.end_of_run("chore", blocked, now=T0 + gate.LOST_AFTER, deadline_at=T0).told_by is None
    assert gate.end_of_run("chore", run(text="just words"), now=T0, deadline_at=None).told_by is None


@pytest.mark.parametrize("the_run,state,after", [(None, "lost", gate.LOST_AFTER), (run("running"), "lost", gate.LIVE_LOST_AFTER), (run(), "done", gate.LOST_AFTER)])
def test_a_run_with_no_recorded_end_past_its_deadline_is_lost_and_never_forgotten(the_run, state, after):
    """Finished with no word of a delivery is no failure: the record of the delivery may be what is missing."""
    late = T0 + after
    assert gate.end_of_run("own_choice", the_run, now=late - timedelta(seconds=1), deadline_at=T0) is None
    assert gate.end_of_run("own_choice", the_run, now=late, deadline_at=T0).state == state


def test_a_reply_that_was_only_sent_stays_open_and_is_told_when_nobody_confirmed_it():
    """``published`` is no proof (IntentionDeliverResultV1): Prime asks again, and closes the act as not carried at its deadline."""
    end = {after: gate.end_of_run("turn_promise", run(), now=T0 + gate.LOST_AFTER - timedelta(seconds=after), deadline_at=T0, delivered=("published", ""))
           for after in (1, 0)}
    assert end[1] is None and end[0].state == "not_confirmed" and "never confirmed" in end[0].reason


HALF, OTHER_HALF, MARK, WHOLE = chr(0xD83D), chr(0xDE00), chr(0xFFFD), chr(0x1F600)


@pytest.mark.parametrize("text,kept", [(f"x {HALF}", f"x {MARK}"), (f"{HALF}A b", f"{MARK}A b"), (f"a {OTHER_HALF} b", f"a {MARK} b"),
                                       (HALF + OTHER_HALF, WHOLE), (f"a{chr(0)}b", "ab"), (f"{chr(0xFEFF)}a {WHOLE}\r\n\td", f"{chr(0xFEFF)}a {WHOLE}\r\n\td")])
def test_half_an_emoji_becomes_a_mark_and_nothing_else_changes(text, kept):
    assert storable(text) == kept and PrimeGateWordsV1(text=text).text == kept and storable(text).encode()


def test_half_an_emoji_anywhere_in_an_answer_can_still_be_saved():
    answer, err = parse_answer({"reading": f"fine {HALF}", "to_juniper": {"subject": f"s {HALF}", "text": f"x {HALF}"},
                                "concerns": [{"text": f"the fan {HALF}", "why": f"it matters {HALF}"}]})
    assert err is None and answer.to_juniper.text == f"x {MARK}" and answer.to_juniper.subject == f"s {MARK}"
    assert MARK in answer.model_dump_json()


def test_the_error_of_a_letter_fix_is_not_passed_on():
    assert "a name" not in gate.end_of_run("letter_chore", run("failed", error="a name"), now=T0, deadline_at=None).reason


# --- the budget, the ids, the outbox -----------------------------------------------------------------------------------------

def test_two_curiosity_runs_now_a_day_and_the_third_waits_in_words():
    assert [gate.curiosity_now_wait(n) is None for n in (0, 1, 2, 3)] == [True, True, False, False]
    assert "2 of 2" in gate.curiosity_now_wait(2)
    assert gate.day_start(T0) == datetime(2026, 12, 23, 7, tzinfo=timezone.utc)  # 22:30 in Denver, the day before


def test_a_refused_move_never_takes_the_id_a_later_take_on_would_get():
    assert gate.refused_id("t1") == gate.refused_id("t1") != gate.tell_id("t1")
    for made in (gate.refused_id("t"), gate.tell_id("t")):
        assert PrimeGateRequestV1(gate_id=made, what="start", kind="tell_juniper", thought_id="t", at=T0)


def req(n, what="refused"):
    return PrimeGateRequestV1(gate_id=f"refused_{n:04d}", what=what, kind="take_on", thought_id="t", at=T0)


def test_a_full_outbox_lets_a_refusal_go_before_a_message():
    st, gone = gate.PrimeGateStateV1(), []
    for r in [req(0, "start"), *(req(n) for n in range(1, gate.MAX_PENDING + 1))]:
        st, out = gate.queue(st, r)
        gone += out
    assert [g.gate_id for g in gone] == ["refused_0001"] and st.pending[0].what == "start" and len(st.pending) == gate.MAX_PENDING
    again, _ = gate.queue(st, req(5))
    assert len(again.pending) == gate.MAX_PENDING    # the same one is not kept twice


# --- the contract --------------------------------------------------------------------------------------------------------------

def test_an_answer_without_the_gate_reads_in_a_prime_from_before_it():
    assert "gate" not in IntentionOrderResultV1(concern_id="x", status="submitted").model_dump(mode="json")
    with_it = IntentionOrderResultV1(concern_id="x", status="submitted", gate=PrimeGateAnswerV1(stored=True, state="starting"))
    assert with_it.model_dump(mode="json")["gate"]["stored"] is True


def test_the_contracts_are_strict_and_registered():
    for name in ("PrimeGateRequestV1", "PrimeGateResultV1", "PrimeGateNoticeV1", "PrimeGateAnswerV1", "PrimeGateTodayV1", "PrimeGateWordsV1"):
        assert resolve(name).model_config["extra"] == "forbid"
    with pytest.raises(ValidationError):
        PrimeGateRequestV1(gate_id="tell_abcdef", what="start", kind="x", thought_id="t", at=T0, to_junper={"text": "lost"})
    assert IntentionOrderV1.model_fields["gate"].default is None


def test_the_pull_can_apply_the_migration_by_itself():
    sql = MIGRATION.read_text()
    assert auto_apply_refusals(sql, existing_tables=set()) == [] and "ORION-MIGRATION-REQUIRED-BY: orion-hub" in sql


def test_the_view_leaves_out_what_the_cap_leaves_out():
    """The view cannot import the list, so this keeps the two equal."""
    sql = GRANT.read_text()
    lists = {key: tuple(re.findall(r"'([^']+)'", body)) for key, body in re.findall(r"result_json->>'(\w+)', ''\) NOT IN \(([^)]*)\)", sql)}
    assert lists == {"source": CAP_EXEMPT_SOURCES, "door_policy": CAP_EXEMPT_DOOR_POLICIES}


# --- what Prime writes to Juniper -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,words,problem", [
    (None, None, False), ("null", None, False), ({"subject": " the fan ", "text": "It is loud."}, ("the fan", "It is loud."), False),
    ({"text": "It is loud."}, (None, "It is loud."), False), ("It is loud.", (None, "It is loud."), False), ({"subject": "x", "text": ""}, ("x", ""), False),
    ({"text": 5}, None, True), ([1], None, True)])
def test_the_words_are_read_and_odd_ones_never_lose_the_thought_or_vanish(raw, words, problem):
    answer, err = parse_answer({"reading": "r", "to_juniper": raw})
    assert err is None and answer.reading == "r"
    assert (None if answer.to_juniper is None else (answer.to_juniper.subject, answer.to_juniper.text)) == words
    assert bool(answer.unread) == problem


def test_a_long_message_is_not_cut():
    text = "a line of words\n" * 2000
    assert parse_answer({"reading": "r", "to_juniper": {"text": text}})[0].to_juniper.text == text


def test_words_alone_are_an_answer():
    answer, err = parse_answer({"to_juniper": {"text": "hello"}, "move": {"kind": "nonsense"}})
    assert err is None and answer.to_juniper.text == "hello" and answer.move is None


@pytest.mark.parametrize("processes", [False, True])
def test_the_prompt_offers_it_in_the_template_only_while_the_gate_is_on(processes):
    on = system_prompt(None, take_on=True, experiences=True, processes=processes, to_juniper=True)
    assert on.count('\n "to_juniper": null | {"subject": "...", "text": "..."},') == 1
    assert on.index('"to_juniper"') < on.index('"move": null | {') and on.index('"refs": [] |') < on.index('"to_juniper"')
    assert "to_juniper" not in system_prompt(None, take_on=True, experiences=True, processes=processes)


CID = "e474869546ec4641"


def concern(cid=CID, ref="orion_day_letter:2026-12-19#thread1", **kw):
    return PrimeConcernV1(concern_id=cid, text=kw.pop("text", "the fan"), event_ref=ref, opened_at=T0, last_evidence_at=T0, **kw)


@pytest.mark.parametrize("move,malformed", [
    ({"kind": "take_on", "concern_id": CID, "why": "w"}, False),            # a real move, and the adapter says no
    ({"kind": "take_on", "concern_id": "0" * 16, "why": "w"}, True),        # an id nobody holds
    ({"kind": "nonsense"}, True), ({"kind": "take_on"}, True),              # unreadable
    ({"kind": "regulate", "family": "x", "direction": "slow", "why": "w"}, False),
    ({"kind": "curiosity_focus", "question": "what is it", "why": "w"}, False)])
def test_a_badly_written_move_is_not_a_refused_one(move, malformed):
    answer, _ = parse_answer({"reading": "r", "move": move})
    got = apply_answer(PrimeStateV1(concerns=[concern()]), answer, now=T0, arc_ids=[], focus_pending=True, take_on_check=lambda m, s: "no")
    assert got.move is None and got.move_refusal and got.move_malformed == malformed


def test_a_move_that_goes_is_not_malformed():
    answer, _ = parse_answer({"reading": "r", "move": {"kind": "take_on", "concern_id": CID, "why": "w"}})
    got = apply_answer(PrimeStateV1(concerns=[concern()]), answer, now=T0, arc_ids=[], focus_pending=True, take_on_check=lambda m, s: None)
    assert got.move is not None and got.move_malformed is False


def test_the_frame_shows_both_counts_and_says_when_it_could_not_read_them():
    told = gate.frame_lines(PrimeGateTodayV1(day="2026-12-23", emails_sent=7, chat_sends_on_the_cap=2), None)
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T0, told_juniper=told))
    assert "WHAT YOU TOLD JUNIPER TODAY (Denver day):" in frame and ": 7 (no limit" in frame and "daily limit: 2" in frame
    assert "can not say arrived" not in frame and "can not say arrived: 2, of which today and yesterday: 1" in " ".join(
        gate.frame_lines(PrimeGateTodayV1(day="2026-12-23", emails_sent=7, emails_unclear=2, emails_unclear_recent=1, chat_sends_on_the_cap=2), None))
    assert gate.frame_lines(None, "Hub is away") == ["(unavailable: Hub is away)"]
    assert "WHAT YOU TOLD JUNIPER" not in build_frame(PrimeStateV1(), FrameInputs(now=T0))


# --- a general take-on waits its turn -------------------------------------------------------------------------------------------

A, B, C = "a" * 16, "b" * 16, "c" * 16


def taken(st, cid, ref, now=T0, not_before=None, **state):
    c = concern(cid, ref)
    act = it.make_act(cid, source=it.adapter_for(ref).SOURCE, horizon_sec=3600)
    st = it.take_on(st, c, why="w", thought_id="t", act=act, horizon_sec=3600, not_before=not_before, now=now)
    return it.update_open(st, st.open[-1].model_copy(update=state))


@pytest.mark.parametrize("first,waits", [
    ({"order_status": "submitted"}, True), ({"order_status": "exists", "run_status": "running"}, True),
    ({"order_status": "submitted", "run_status": "completed"}, False),           # its run is over; only the delivery is left
    ({"order_status": "unavailable", "order_detail": "TimeoutError: x"}, True),  # the run may have started
    ({}, True)])                                                                # taken on first, so it goes first
def test_the_second_waits_while_the_first_may_be_running(first, waits):
    st = taken(taken(it.PrimeIntentionsStateV1(), A, "dream_day:1", **first), B, "dream_day:2")
    said = it.general_wait(st, st.open[1], T0)
    assert (said is not None) == waits
    if waits:
        assert A in said and not re.search(r"\b(I|my)\b", said)


def test_exactly_one_is_next_and_one_put_off_holds_nobody_back():
    st = it.PrimeIntentionsStateV1()
    for cid, ref in ((A, "dream_day:1"), (B, "dream_day:2"), (C, "dream_day:3")):
        st = taken(st, cid, ref)
    assert [it.general_wait(st, o, T0) is None for o in st.open] == [True, False, False]
    held = it.update_open(st, st.open[0].model_copy(update={"not_before": T0 + timedelta(hours=3)}))
    assert it.general_wait(held, held.open[1], T0) is None
    # Told "waiting" by Hub: it holds nobody back for having been sent.
    told = it.update_open(st, st.open[1].model_copy(update={"order_status": "unavailable", "order_detail": it.WAITING_PREFIX + "x"}))
    assert it.general_wait(told, told.open[0], T0) is None and not it.may_have_started(told.open[1])


def test_one_whose_run_may_have_started_is_sent_again_and_never_waits():
    st = taken(taken(it.PrimeIntentionsStateV1(), A, "dream_day:1", order_status="submitted"), B, "dream_day:2", order_status="unavailable", order_detail="x")
    assert it.general_wait(st, st.open[1], T0) is None


@pytest.mark.parametrize("ref", ["turn:11111111-2222-4333-8444-555555555555", "chore:7", "attention_win:10000000-0000-0000-0000-000000000001"])
def test_no_other_kind_waits_here_or_is_waited_for(ref):
    st = taken(taken(it.PrimeIntentionsStateV1(), A, "dream_day:1", order_status="submitted"), B, ref)
    assert it.general_wait(st, st.open[1], T0) is None
    st = taken(taken(it.PrimeIntentionsStateV1(), A, ref, order_status="submitted"), B, "dream_day:1")
    assert it.general_wait(st, st.open[1], T0) is None


def test_the_script_that_applies_the_grant_accepts_it():
    import importlib.util

    spec = importlib.util.spec_from_file_location("apply_grant", REPO / "scripts/apply_orion_readonly_grant.py")
    door = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(door)
    _, why, views, granted = door.plain_read(GRANT.read_text())
    tables = {"public.prime_gate_event": "r", "public.prime_gate_email": "r"}
    assert why == [] and views == {"public.prime_gate_daily"} and door.live_refusals(views, granted, tables) == []
