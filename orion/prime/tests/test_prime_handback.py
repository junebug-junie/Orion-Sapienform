"""Living Prime Part 2, the turn hand-back (orion/prime/handback.py): pure fold, no bus, no model."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.prime import handback as hb
from orion.prime.state import (CONCERN_TTL, MAX_CONCERNS, PROMISE_CONCERN_TTL, PrimeConcernV1, PrimeSnapshotV1,
                               PrimeStateV1, concern_ttl, is_promise_concern, observe)
from orion.prime.thought import FrameInputs, build_frame
from orion.schemas.cockpit_sighting import CockpitHopV1

T0 = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc)
FIXTURE = Path(__file__).parent / "fixtures" / "turn_hops_shaped_like_live.json"


# What the Hub browser client sends (app.js) and the turn orchestrator copies into the ingress raw.
BROWSER = {"surface": "hub_desktop", "input_modality": "typed"}


def _ingress(corr, session, prompt="hello", *, mode=None, at=T0, browser=True):
    raw = {"session_id": session, "user_message": prompt, "attachment_count": 0, "observation_published": True}
    if mode is not None:
        raw["mode"] = mode
        if browser:
            raw["surface_context"] = dict(BROWSER)
    return CockpitHopV1(correlation_id=corr, seq=0, ts=at, stage="ingress", visor_line="ingress", status="ok",
                        summary={"session_id": session}, raw=raw, producer="orion-hub").model_dump(mode="json")


def _finalize(corr, final="Done.", *, verdict="completed", promises=(), kept=(), at=T0 + timedelta(minutes=2)):
    raw = {"correlation_id": corr, "final_text": final, "compliance_verdict": verdict, "finalize_ran": True,
           "step_count": 3, "grounding_status": "ok",
           "reflection": {"promises_made": [dict(p) for p in promises], "promises_kept": list(kept)}}
    return CockpitHopV1(correlation_id=corr, seq=9, ts=at, stage="finalize", visor_line="finalize · completed",
                        status="ok", summary={"compliance_verdict": verdict}, raw=raw,
                        producer="orion-hub").model_dump(mode="json")


def _signals(*hops):
    return [s for s in (hb.signal_from_hop(h) for h in hops) if s is not None]


def _fold(state, turns, *hops, now=T0 + timedelta(minutes=3)):
    return hb.fold_turn_signals(state, turns, _signals(*hops), now)


def _concern(cid, *, text="watching the cabinet heat", event_ref=None):
    return PrimeConcernV1(concern_id=cid, text=text, event_ref=event_ref, opened_at=T0 - timedelta(hours=1),
                          last_evidence_at=T0 - timedelta(hours=1), act_opened_at=T0 - timedelta(hours=1))


# --- who ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("session,raw,who", [
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {"mode": "orion", "surface_context": BROWSER}, "chat_juniper"),
    # Spoken from the browser: still Juniper.
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {"mode": "orion", "surface_context": {"input_modality": "spoken"}},
     "chat_juniper"),
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {}, None),  # Orion speaking first in her session: not her turn
    # #3602: a coding session's note posted to /api/chat lands in her own session with ``mode`` and no
    # surface_context (live 11-15, 9f846e8e); an eval script over /api/chat likewise (live 11-17, d391d241).
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {"mode": "orion"}, None),
    ("memory-scoreboard-eval", {"mode": "orion"}, None),
    ("memory-scoreboard-eval", {"mode": "orion", "surface_context": {}}, None),
    # The Hub skill-runner's deterministic browser send: surface_context, no ``mode``. Juniper starts it: hers.
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {"surface_context": BROWSER}, "chat_juniper"),
    # The operator smoke (scripts/trace_hub_skill_runner_e2e.py) marks itself operator_review: not Juniper.
    ("9c91d646-cbd0-4977-8cdd-d2c82045c7f9", {"surface_context": {"surface": "operator_review"}}, None),
    ("orion_curiosity", {}, "curiosity"),
    ("consult-9f138a849520", {}, "consult"),
    ("orion_day_letter", {}, "letter"),
    ("orion_journal", {"mode": "orion", "surface_context": BROWSER}, None),
    ("orion_world_pulse_read", {}, None),
    ("self-sense-eval", {}, None),
    ("pr-field-notes", {}, None),
    ("", {"mode": "orion", "surface_context": BROWSER}, None),
])
def test_who_is_read_from_the_ingress_session(session, raw, who):
    assert hb.classify_who(session, raw) == who


def test_classify_who_uses_the_ledgers_browser_rule():
    """One rule for "Juniper's turn" across Prime and the promise ledger (#3602): a payload the ledger counts as a
    browser turn is chat_juniper here, and one it does not count is not."""
    from orion.regulation.juniper_turns import is_browser_surface_turn

    for raw in ({"mode": "orion", "surface_context": BROWSER}, {"mode": "orion"},
                {"mode": "orion", "surface_context": {}}, {"mode": "orion", "surface_context": "hub"}):
        assert (hb.classify_who("9c91d646", raw) == "chat_juniper") == is_browser_surface_turn(raw)


def test_an_api_chat_eval_turn_with_a_promise_opens_no_concern():
    """#3602 fixed-when: an /api/chat hop with ``mode`` and no surface_context (the memory-scoreboard-eval shape)
    is not handed back, so its promise opens no Prime concern and no turn is recorded as chat_juniper."""
    promise = {"offer": False, "quote": "I'll re-run the scoreboard and report the deltas."}
    state, turns, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(),
                                 _ingress("d391d241", "memory-scoreboard-eval", mode="orion", browser=False),
                                 _finalize("d391d241", promises=[promise]))
    assert folded == [] and state.concerns == [] and turns.recent == []
    assert hb.signal_from_hop(_ingress("d391d241", "memory-scoreboard-eval", mode="orion", browser=False)) is None


def test_consult_prefix_matches_the_consult_seam():
    from orion.consult.core import ORION_SESSION_PREFIX

    assert hb.CONSULT_SESSION_PREFIX == ORION_SESSION_PREFIX


def test_a_system_session_ingress_never_reaches_the_inbox():
    assert hb.signal_from_hop(_ingress("c1", "orion_world_pulse_read")) is None
    assert hb.signal_from_hop({"stage": "motor_hop", "correlation_id": "c1", "ts": T0.isoformat()}) is None


# --- recorded turns fold deterministically -------------------------------------------------------------


def test_recorded_turn_hops_fold_deterministically():
    hops = json.loads(FIXTURE.read_text())
    now = T0 + timedelta(hours=1)
    a = hb.fold_turn_signals(PrimeStateV1(), hb.PrimeTurnsStateV1(), _signals(*hops), now)
    b = hb.fold_turn_signals(PrimeStateV1(), hb.PrimeTurnsStateV1(), _signals(*hops), now)
    assert a == b
    assert [t.who for t in a[2]] == ["chat_juniper", "curiosity", "consult"]
    chat, cur, consult = a[2]
    assert chat.gist.startswith('Juniper: "can you look at why the walkway camera')
    assert cur.gist.startswith("The walkway gaps are the vision gate skipping")  # first string field of the JSON
    assert consult.promise_refs == []
    assert a[1].turns_total == 3 and a[1].pending == []
    # The world-pulse read in the recording was not handed back; nothing woke Prime (no thread, no answer).
    assert all(t.correlation_id != "wp-1" for t in a[1].recent)
    assert a[0].pending_changes == []


# --- thread opened -> concern citing the turn ------------------------------------------------------------


def test_a_promise_opens_a_concern_citing_the_turn_correlation_id():
    promise = {"quote": "I'll check the walkway logs tonight and tell you what I find", "offer": False}
    state, turns, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(),
                                 _ingress("corr-7", "sess-1", "walkway?", mode="orion"),
                                 _finalize("corr-7", "I'll check the walkway logs tonight and tell you what I find.",
                                           promises=[promise]))
    (concern,) = state.concerns
    assert concern.event_ref == "turn:corr-7"
    assert "harness_turn_trace:corr-7#promises_made[0]" in concern.text
    assert folded[0].opened_concern_id == concern.concern_id
    assert folded[0].promise_refs == ["harness_turn_trace:corr-7#promises_made[0]"]
    assert any("made a promise, now concern" in c.text and "corr-7" in c.text for c in state.pending_changes)
    frame = build_frame(state, FrameInputs(now=T0, turns=hb.turn_lines(turns, T0 + timedelta(minutes=5))))
    assert "from turn corr-7" in frame and "TURNS THAT HANDED BACK TO YOU" in frame


def test_an_offer_is_not_a_thread():
    state, _, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _ingress("c", "s", mode="orion"),
                             _finalize("c", "If you want, I'll dig into it.",
                                       promises=[{"quote": "If you want, I'll dig into it.", "offer": True}]))
    assert state.concerns == [] and folded[0].promise_refs == [] and state.pending_changes == []


def test_a_handed_back_turn_without_thread_or_answer_does_not_wake_prime():
    state, turns, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _ingress("c", "orion_curiosity"),
                                 _finalize("c", "Found the gap."))
    assert state.pending_changes == [] and len(turns.recent) == 1 and folded[0].gist == "Found the gap."


# --- answered concern settles --------------------------------------------------------------------------


def test_a_turn_whose_prompt_cites_an_open_concern_and_replies_settles_it():
    cid = "a1b2c3d4e5f60718"
    state = PrimeStateV1(concerns=[_concern(cid)])
    state, _, folded = _fold(state, hb.PrimeTurnsStateV1(),
                             _ingress("c9", "consult-abc", f"Prime holds prime_concern:{cid}; what is the heat doing?"),
                             _finalize("c9", "The cabinet is at 27 C and falling."))
    assert state.concerns[0].graded == "settled"
    (rec,) = state.concern_record
    assert rec.end == "settled" and rec.produced and "c9" in rec.note
    assert folded[0].settled_concern_ids == [cid]
    assert any("answered my concern" in c.text for c in state.pending_changes)


def test_a_reply_that_only_mentions_a_concern_settles_nothing():
    cid = "a1b2c3d4e5f60718"
    state = PrimeStateV1(concerns=[_concern(cid)])
    state, _, _ = _fold(state, hb.PrimeTurnsStateV1(), _ingress("c9", "s", "what are you holding?", mode="orion"),
                        _finalize("c9", f"I am holding prime_concern:{cid} about the heat."))
    assert state.concerns[0].graded is None and state.concern_record == []


def test_a_day_letter_quoting_a_held_promise_ref_settles_nothing():
    """#3644, the live 11-17 shape: the day letter's prompt (turn ce06758c) is the day's record, and it quoted
    Orion's own earlier sentence with the promise's ref in it. The letter did not keep the promise."""
    cid = "438e69ed6bb3d798"
    promise = _concern(cid, text="a promise I made in a chat with Juniper", event_ref="turn:9f846e8e")
    prompt = ("Write your letter about one of your own days: 2026-11-16 (America/Denver).\n\n"
              "THE RECORD OF THE DAY\n=====================\n"
              "That is the job behind the concept I coined yesterday, *the starved instrument*, and my slow loop has "
              f"been holding a promise I made to you for 26 h 31 m [prime_concern:{cid}]. So: does the thing ...")
    state = PrimeStateV1(concerns=[promise])
    state, turns, folded = _fold(state, hb.PrimeTurnsStateV1(),
                                 _ingress("ce06758c", "orion_day_letter", prompt),
                                 _finalize("ce06758c", "## My day\n\nA long letter."))
    assert state.concerns[0].graded is None and state.concern_record == []
    assert folded[0].who == "letter" and folded[0].settled_concern_ids == []
    assert "letter" in hb.NO_PROMPT_SETTLE_WHO


@pytest.mark.parametrize("verdict,final", [("failed", "partial text"), ("partial", "cut short"), ("completed", "   ")])
def test_a_turn_that_did_not_reply_settles_nothing(verdict, final):
    cid = "a1b2c3d4e5f60718"
    state = PrimeStateV1(concerns=[_concern(cid)])
    state, _, _ = _fold(state, hb.PrimeTurnsStateV1(), _ingress("c9", "consult-x", f"prime_concern:{cid}"),
                        _finalize("c9", final, verdict=verdict))
    assert state.concerns[0].graded is None


# --- loop guard ---------------------------------------------------------------------------------------------


def _promise_turn(corr):
    return (_ingress(corr, "s", "hi", mode="orion"),
            _finalize(corr, "I'll come back to this tomorrow morning.",
                      promises=[{"quote": "I'll come back to this tomorrow morning.", "offer": False}]))


def test_only_one_turn_concern_is_held_at_once_and_the_refusal_is_recorded():
    state, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), *_promise_turn("t1"))
    state, turns, folded = _fold(state, turns, *_promise_turn("t2"))
    assert len(state.concerns) == 1 and folded[0].opened_concern_id is None
    # #3656: held back by the loop guard, the promise waits (never lost), and the turn record says so.
    assert folded[0].thread_refused == "waiting: already holding 1 concern opened by a turn"
    assert [w.concern_id for w in state.waiting] == [hb.turn_concern_id("t2")]
    assert hb.turn_concern_id("t2") in turns.no_bet_concern_ids
    assert "made 1 promise(s), waiting: already holding 1" in "\n".join(hb.turn_lines(turns, T0))
    assert any("waits for a slot" in c.text for c in state.pending_changes)


def test_a_new_promise_with_every_slot_full_pushes_out_the_weakest_non_promise():
    # #3656 (live 11-17 21:55Z, corr d391d241): it was refused "already holding 3 concerns" and lost.
    held = [_concern(f"{i:016x}") for i in range(MAX_CONCERNS)]
    held[1] = held[1].model_copy(update={"last_evidence_at": T0 - timedelta(hours=5)})  # the oldest evidence
    state = PrimeStateV1(concerns=held)
    state, turns, folded = _fold(state, hb.PrimeTurnsStateV1(), *_promise_turn("t1"))
    cid = hb.turn_concern_id("t1")
    assert folded[0].opened_concern_id == cid and folded[0].thread_refused is None
    assert len(state.concerns) == MAX_CONCERNS and cid in {c.concern_id for c in state.concerns}
    rec = state.concern_record[-1]
    assert rec.concern_id == held[1].concern_id and rec.end == "displaced" and not rec.produced
    assert rec.note.startswith(f"displaced: by {cid}; score unscored held vs unscored new;")
    assert turns.turn_concerns_opened_at  # counts toward 4 a day


def test_a_new_promise_never_pushes_out_a_promise_or_a_taken_on_concern_it_waits():
    held = [_concern(f"{i:016x}", event_ref=f"turn:old{i}") for i in range(MAX_CONCERNS - 1)]
    held.append(_concern("feedfeedfeedfeed"))
    long_ago = T0 - timedelta(hours=30)  # past the 24 h turn-slot hold, so the loop guard lets a new one through
    held = [c.model_copy(update={"last_evidence_at": long_ago}) for c in held]
    state, _, folded = hb.fold_turn_signals(PrimeStateV1(concerns=held), hb.PrimeTurnsStateV1(),
                                            _signals(*_promise_turn("t1")), T0 + timedelta(minutes=3),
                                            taken_on=frozenset({"feedfeedfeedfeed"}))
    assert [c.concern_id for c in state.concerns] == [c.concern_id for c in held] and not state.concern_record
    assert folded[0].thread_refused == f"waiting: all {MAX_CONCERNS} concerns I hold are promises or taken on"
    assert [w.concern_id for w in state.waiting] == [hb.turn_concern_id("t1")]


def test_with_the_contest_off_a_promise_without_room_waits():
    state = PrimeStateV1(concerns=[_concern(f"{i:016x}") for i in range(MAX_CONCERNS)])
    state, _, folded = hb.fold_turn_signals(state, hb.PrimeTurnsStateV1(), _signals(*_promise_turn("t1")),
                                            T0 + timedelta(minutes=3), contest=False)
    assert len(state.concerns) == MAX_CONCERNS and not state.concern_record
    assert f"already holding {MAX_CONCERNS} concerns" in folded[0].thread_refused and state.waiting


def test_at_most_four_turn_concerns_a_day():
    state, turns = PrimeStateV1(), hb.PrimeTurnsStateV1()
    opened = 0
    for i in range(6):
        state, turns, folded = _fold(state, turns, *_promise_turn(f"t{i}"), now=T0 + timedelta(minutes=10 * i + 3))
        opened += folded[0].opened_concern_id is not None
        # Prime drops the turn concern before the next turn (so only the per-day bound can refuse).
        state = state.model_copy(update={"concerns": []})
    assert opened == hb.TURN_CONCERNS_PER_DAY
    # A day later the window has moved on.
    state, turns, folded = _fold(state, turns, *_promise_turn("t9"), now=T0 + timedelta(hours=25))
    assert folded[0].opened_concern_id is not None


def test_a_turn_concern_is_a_promise_and_fades_after_72h_not_24h():
    state, _, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), *_promise_turn("t1"))
    assert is_promise_concern(state.concerns[0]) and concern_ttl(state.concerns[0]) == PROMISE_CONCERN_TTL
    snap = PrimeSnapshotV1(binding=[], body_ok=True)
    assert observe(state, snap, T0 + CONCERN_TTL + timedelta(minutes=10)).concerns == state.concerns
    assert observe(state, snap, T0 + timedelta(hours=48)).concerns == state.concerns
    later = observe(state, snap, T0 + PROMISE_CONCERN_TTL + timedelta(minutes=10))
    assert later.concerns == [] and later.concern_record[-1].end == "faded"
    assert later.concern_record[-1].note == "faded: nothing renewed it for 3 days"


# --- dedupe / replay safety -------------------------------------------------------------------------------


def test_replaying_the_same_hops_changes_nothing():
    hops = _promise_turn("t1")
    state, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), *hops)
    again, turns2, folded = _fold(state, turns, *hops)
    assert folded == [] and again == state and turns2.recent == turns.recent and turns2.pending == []


def test_a_duplicate_finalize_in_one_batch_folds_once():
    ing, fin = _promise_turn("t1")
    state, turns, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), ing, fin, fin)
    assert len(folded) == 1 and len(state.concerns) == 1


def test_a_finalize_without_ingress_is_ignored_and_stale_pending_expires():
    state, turns, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _finalize("orphan"))
    assert folded == [] and turns.recent == []
    _, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _ingress("slow", "orion_curiosity"))
    assert [p.correlation_id for p in turns.pending] == ["slow"]
    _, turns, _ = hb.fold_turn_signals(PrimeStateV1(), turns, [], T0 + hb.PENDING_TTL + timedelta(minutes=1))
    assert turns.pending == []


def test_link_started_turn_marks_the_act():
    _, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _ingress("c", "orion_curiosity"), _finalize("c"))
    linked = hb.link_started_turn(turns, "c", "act_123")
    assert linked.recent[0].started_by_act == "act_123"
    assert hb.link_started_turn(turns, None, "act_123") == turns


def test_turn_state_round_trips_through_json():
    _, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), *_promise_turn("t1"))
    assert hb.PrimeTurnsStateV1.model_validate_json(turns.model_dump_json()) == turns


def test_frame_without_handback_is_unchanged():
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T0))
    assert "TURNS THAT HANDED BACK" not in frame


def test_a_take_on_hands_back_what_it_found_and_not_how_its_reply_opened():
    final = "Verified the promise turn first, then did the work. Here's the record.\n" + "detail " * 400 + "\nFOUND: The folder is scratch, so nothing was lost."
    [sig] = _signals(_finalize("c9", final))
    assert hb.turn_gist("intention", "", sig.final_excerpt) == "The folder is scratch, so nothing was lost."


def test_gist_drops_markdown_bold_and_reads_json_replies():
    assert hb.turn_gist("curiosity", "", "**Answer recorded** for run 09b7") == "Answer recorded for run 09b7"
    assert hb.turn_gist("curiosity", "", '```json\n{"what_i_learned": "gaps are the gate"}\n```') == "gaps are the gate"
    assert hb.turn_gist("consult", "", "") == "(no reply text)"


def test_replay_eval_checks_pass_on_the_recorded_hops():
    from orion.prime.evals import run_turn_handback_replay as ev

    hops = json.loads(FIXTURE.read_text())
    result, report = ev.checks(hops)
    assert all(result.values()), result
    assert report["turns_by_who"] == {"chat_juniper": 1, "curiosity": 1, "consult": 1} and report["missing"] == []


def test_a_promise_after_an_offer_links_its_own_index():
    offer = {"quote": "If you want, I'll pull the logs.", "offer": True}
    promise = {"quote": "I'll check the gate thresholds tonight.", "offer": False}
    _, _, folded = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), _ingress("c", "s", mode="orion"),
                         _finalize("c", "x", promises=[offer, promise]))
    assert folded[0].promise_refs == ["harness_turn_trace:c#promises_made[1]"]


def test_a_turn_concern_id_is_derived_from_the_turn_and_marked_no_bet():
    state, turns, _ = _fold(PrimeStateV1(), hb.PrimeTurnsStateV1(), *_promise_turn("t1"))
    assert state.concerns[0].concern_id == hb.turn_concern_id("t1")
    assert turns.no_bet_concern_ids == [hb.turn_concern_id("t1")]


def test_a_run_that_settles_before_its_turn_hands_back_is_linked_when_it_does():
    turns = hb.link_started_turn(hb.PrimeTurnsStateV1(), "late", "act_9")
    assert turns.pending_links == {"late": "act_9"}
    _, turns, folded = _fold(PrimeStateV1(), turns, _ingress("late", "orion_curiosity"), _finalize("late"))
    assert folded[0].started_by_act == "act_9" and turns.pending_links == {}


# --- intentions Prime takes on (choice-as-EFE Step -1) --------------------------------------------------------------


def test_the_carry_session_is_handed_back_as_intention_and_pinned_to_the_contract():
    from orion.schemas.intention import INTENTION_SESSION_ID

    assert hb.INTENTION_SESSION_ID == INTENTION_SESSION_ID
    assert hb.classify_who(INTENTION_SESSION_ID, {}) == "intention"


def test_a_carry_turn_settles_its_concern_but_its_own_promises_open_no_concern():
    # S-1.5: the carry turn's prompt cites prime_concern:<id> -> settled on completion.
    # S-1.7 (loop guard): a promise made inside the carry turn opens no new concern.
    state = PrimeStateV1(concerns=[_concern("d8db9d7b1bba4cf7", event_ref="turn:a129b72f")])
    corr = "intention-carry-turn-1"
    state, turns, [turn] = _fold(
        state, hb.PrimeTurnsStateV1(),
        _ingress(corr, "orion_intention", "prime_concern:d8db9d7b1bba4cf7\n\nI am carrying out something I told Juniper"),
        _finalize(corr, "I browsed the last day's PRs. Next I'll write up the two that matter.",
                  promises=[{"offer": False, "quote": "Next I'll write up the two that matter"}]))
    assert turn.who == "intention" and turn.settled_concern_ids == ["d8db9d7b1bba4cf7"]
    assert turn.opened_concern_id is None and "loop guard" in turn.thread_refused
    assert [c.concern_id for c in state.concerns] == ["d8db9d7b1bba4cf7"] and state.concerns[0].graded == "settled"
    assert turns.turn_concerns_opened_at == [] and turns.no_bet_concern_ids == []


def test_a_turn_of_a_pursuit_is_heard_and_its_promise_opens_no_concern_and_its_trail_settles_none():
    """docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, Prime: the work would go on outside the pursuit's own limits."""
    held = "d8db9d7b1bba4cf7"
    state, turns, [turn] = _fold(
        PrimeStateV1(concerns=[_concern(held, event_ref="turn:a1")]), hb.PrimeTurnsStateV1(),
        _ingress("s1", "orion_pursuit", f"This turn started by itself.\n> I said so in prime_concern:{held}"),
        _finalize("s1", "I read the pond log. I'll look at the pump next.", promises=[{"offer": False, "quote": "I'll look at the pump next"}]))
    assert turn.who == "pursuit" and turn.promise_refs and turn.opened_concern_id is None and "belongs to that pursuit" in turn.thread_refused
    assert turn.settled_concern_ids == [] and [(c.concern_id, c.graded) for c in state.concerns] == [(held, None)] and not state.waiting
    assert turns.turn_concerns_opened_at == []


def test_a_carry_turn_settles_only_the_concern_its_prompt_starts_with():
    """A carry prompt starts with the concern it carries; another held concern's ref quoted further down (in the
    originating exchange) is a quote and settles nothing (#3644 review)."""
    carried, other = "d8db9d7b1bba4cf7", "438e69ed6bb3d798"
    state = PrimeStateV1(concerns=[_concern(carried, event_ref="turn:a1"), _concern(other, event_ref="turn:b2")])
    corr = "intention-carry-turn-2"
    prompt = (f"prime_concern:{carried}\n\nI am carrying out something I told Juniper.\n"
              f"Me: my slow loop has been holding a promise [prime_concern:{other}]")
    state, _, [turn] = _fold(state, hb.PrimeTurnsStateV1(), _ingress(corr, "orion_intention", prompt),
                             _finalize(corr, "Done: I read the three proposals."))
    assert turn.settled_concern_ids == [carried]
    assert {c.concern_id: c.graded for c in state.concerns} == {carried: "settled", other: None}


def test_a_carry_prompt_without_a_leading_ref_settles_nothing():
    cid = "d8db9d7b1bba4cf7"
    state = PrimeStateV1(concerns=[_concern(cid, event_ref="turn:a1")])
    state, _, [turn] = _fold(state, hb.PrimeTurnsStateV1(),
                             _ingress("carry-3", "orion_intention", f"Carrying on. [prime_concern:{cid}]"),
                             _finalize("carry-3", "Done."))
    assert turn.settled_concern_ids == [] and state.concerns[0].graded is None


# --- issue #3777: a promise that can never be carried does not hold back a chat promise ----------------------------


def _dead_promise(cid, corr, *, who="curiosity", evidence_h=1.0):
    at = T0 - timedelta(hours=evidence_h)
    return PrimeConcernV1(concern_id=cid, text=f"a promise I made in a curiosity run ({corr})", event_ref=f"turn:{corr}",
                          opened_at=at, last_evidence_at=at, turn_who=who)


@pytest.mark.parametrize("who", [*hb.WHO_WORDS, "some_new_kind", None])
@pytest.mark.parametrize("typed", [True, False])
def test_not_to_juniper_reads_who_exactly_like_the_take_on(who, typed):
    # Orion's review, PR #4770 Q8: the slot rule and the take-on must agree for every kind of turn, an unknown kind,
    # no kind, and a concern saved before turn_who (its kind is read from the text).
    from orion.prime.intention_sources import turn_promise
    from orion.prime.state import promise_not_to_juniper
    words = hb.WHO_WORDS.get(who or "", "")
    text = f"{hb.PROMISE_CONCERN_LEAD}{words} (1 promise)" if words else "a promise (no kind in its text)"
    c = PrimeConcernV1(concern_id="aaaaaaaaaaaaaaaa", text=text, event_ref="turn:x", opened_at=T0, last_evidence_at=T0,
                       turn_who=who if typed else None)
    assert promise_not_to_juniper(c) == (hb.concern_turn_who(c) not in (turn_promise.THREAD_WHO, None))
    # Since 2026-12-23 yielding a slot is not the same as "cannot be taken on".
    assert (turn_promise.take_on_refusal(c) is None) == (who in (turn_promise.THREAD_WHO, *turn_promise.LETTER_WHO, None)
                                                         or (not typed and who == "some_new_kind"))
    assert not promise_not_to_juniper(c.model_copy(update={"event_ref": "project:p"}))


def test_the_carried_kind_is_the_take_on_adapters_thread_kind():
    from orion.prime.intention_sources import turn_promise
    from orion.prime.state import CARRIED_PROMISE_WHO
    assert CARRIED_PROMISE_WHO == turn_promise.THREAD_WHO


def test_a_curiosity_promise_holding_the_turn_slot_does_not_hold_back_a_chat_promise():
    state = PrimeStateV1(concerns=[_dead_promise("3859e80b792dd7af", "c1")])
    turns = hb.PrimeTurnsStateV1()
    assert hb.thread_refusal(state, turns, T0, room=False, for_who="chat_juniper") is None
    # Every other kind still waits behind it (the loop guard is unchanged for them).
    for who in (None, "curiosity", "consult", "letter", "play"):
        assert hb.thread_refusal(state, turns, T0, room=False, for_who=who) == \
            "already holding 1 concern opened by a turn"
    # A chat promise still waits behind another chat promise.
    chat = _dead_promise("aaaaaaaaaaaaaaaa", "c2", who="chat_juniper")
    assert hb.thread_refusal(PrimeStateV1(concerns=[chat]), turns, T0, room=False, for_who="chat_juniper") == \
        "already holding 1 concern opened by a turn"


@pytest.mark.usefixtures("three_slots")
def test_live_12_08_the_chat_promise_takes_a_dead_promises_slot_in_the_hand_back():
    # Live 2026-12-08 15:37Z, turn 74e983da: Orion said "I'm going to build it." and it waited 9th of 9, behind
    # two curiosity-run promises holding the slot and a project Prime took on.
    # Live, nothing was taken on: the project is a plain concern, and it must not be the one pushed out.
    held = [_dead_promise("3859e80b792dd7af", "79db52f3", evidence_h=7),
            _dead_promise("56c63b5affb9fd6b", "68d9ce56", evidence_h=6),
            _concern("4ae6ca29d94aff9c", event_ref="project:proj_cd9565849021")]
    state, turns, folded = hb.fold_turn_signals(PrimeStateV1(concerns=held), hb.PrimeTurnsStateV1(),
                                                _signals(*_promise_turn("74e983da")), T0 + timedelta(minutes=3))
    cid = hb.turn_concern_id("74e983da")
    assert folded[0].opened_concern_id == cid and folded[0].thread_refused is None
    ids = {c.concern_id for c in state.concerns}
    assert cid in ids and "4ae6ca29d94aff9c" in ids and len(ids) == MAX_CONCERNS
    # The never-carried promise with the oldest evidence went back to waiting. It is not closed: Orion's next run
    # may still keep it (Orion's review, PR #4770 Q1).
    assert "3859e80b792dd7af" not in ids and [w.concern_id for w in state.waiting] == ["3859e80b792dd7af"]
    assert not state.concern_record
    assert any("took the slot of a promise I made outside a chat with Juniper (3859e80b792dd7af" in c.text and "not closed" in c.text
               for c in state.pending_changes)


def test_a_dead_promise_never_pushes_out_a_promise_it_waits():
    held = [_dead_promise(f"{i:016x}", f"old{i}", evidence_h=30) for i in range(MAX_CONCERNS)]
    from orion.prime import slots
    new = _dead_promise("bbbbbbbbbbbbbbbb", "new")
    state, seated, why = slots.seat_promise(PrimeStateV1(concerns=held), new, T0)
    assert not seated and why == f"waiting: all {MAX_CONCERNS} concerns I hold are promises or taken on"
    assert not state.concern_record


def test_the_waiting_list_opens_a_chat_promise_before_older_dead_promises():
    from orion.prime import slots
    chat = _dead_promise("308dee41f68ce2b6", "74e983da", who="chat_juniper", evidence_h=8)
    waiting = [_dead_promise("ac8b14a6513c30a6", "d514cce7", evidence_h=20),
               _dead_promise("360ddfc7a1440350", "18d2e2fd", who="consult", evidence_h=18), chat]
    state = PrimeStateV1(concerns=[_concern("4ae6ca29d94aff9c", event_ref="project:proj_cd9565849021")],
                         waiting=waiting)
    turns = hb.PrimeTurnsStateV1()

    def bound(st, p):
        return hb.thread_refusal(st, turns, T0, room=False, for_who=p.turn_who)

    state, rep = slots.run_contest(state, T0, promise_bound=bound)
    # The chat promise opens first. Once seated it holds the one turn slot, so the dead promises keep waiting.
    assert rep.seated == ["308dee41f68ce2b6"]
    assert {w.concern_id for w in state.waiting} == {"ac8b14a6513c30a6", "360ddfc7a1440350"}


@pytest.mark.usefixtures("three_slots")
def test_a_chat_promise_spares_a_dead_promise_with_a_question_in_flight():
    from orion.prime import slots
    from orion.prime.state import PrimeNominationV1
    asked = _dead_promise("aaaaaaaaaaaaaaaa", "asked", evidence_h=9)  # the weaker one, but Prime asked about it
    quiet = _dead_promise("bbbbbbbbbbbbbbbb", "quiet", evidence_h=2)
    nom = PrimeNominationV1(act_id="act_1", thought_id="th_1", focus_id="f_1", question="what did it find?",
                            why="test", arm="treated", opened_at=T0 - timedelta(hours=1),
                            concern_id="aaaaaaaaaaaaaaaa")
    state = PrimeStateV1(concerns=[asked, quiet, _concern("cccccccccccccccc")]).model_copy(
        update={"open_nominations": [nom]})
    chat = _dead_promise("dddddddddddddddd", "chat", who="chat_juniper", evidence_h=0)
    state, seated, _ = slots.seat_promise(state, chat, T0)
    # The promise with a question in flight is never moved (its answer would land on nothing).
    assert seated and [w.concern_id for w in state.waiting] == ["bbbbbbbbbbbbbbbb"]
    assert "aaaaaaaaaaaaaaaa" in {c.concern_id for c in state.concerns}


@pytest.mark.usefixtures("three_slots")
@pytest.mark.parametrize("kind", ["promises", "mixed"])
@pytest.mark.parametrize("chat_waits", [False, True])
def test_a_chat_promise_never_moves_a_promise_onto_a_full_waiting_list(kind, chat_waits):
    """Orion's review, PR #4770 rounds 2 and 3: a move must never push anything off a full waiting list, a promise or
    a non-promise (queue drops a non-promise with only an outcome line, which does not wake Prime)."""
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _concern("4ae6ca29d94aff9c", event_ref="project:proj_cd9565849021")]
    full = [_dead_promise(f"{i:016x}", f"w{i}", evidence_h=1) for i in range(slots.WAITING_MAX)]
    if kind == "mixed":
        full[-1] = _concern("eeeeeeeeeeeeeeee", event_ref="orion_day_letter:2026-12-07#thread1")
    chat = _dead_promise("dddddddddddddddd", "chat", who="chat_juniper", evidence_h=0)
    waiting = [*full, chat] if chat_waits else full
    state, seated, _ = slots.seat_promise(PrimeStateV1(concerns=held, waiting=waiting), chat, T0)
    # No move: the old intake rule runs (the project is the weakest non-promise; closing it writes a record and a
    # note that wakes Prime), and every waiter stays.
    assert seated and {w.concern_id for w in state.waiting} == {w.concern_id for w in full}
    assert state.concern_record[-1].concern_id == "4ae6ca29d94aff9c"
    assert "3859e80b792dd7af" in {c.concern_id for c in state.concerns}


@pytest.mark.usefixtures("three_slots")
def test_a_chat_promise_moves_when_the_waiting_list_has_one_free_place():
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _concern("4ae6ca29d94aff9c", event_ref="project:proj_cd9565849021")]
    nine = [_dead_promise(f"{i:016x}", f"w{i}", evidence_h=1) for i in range(slots.WAITING_MAX - 1)]
    nine[-1] = _concern("eeeeeeeeeeeeeeee", event_ref="orion_day_letter:2026-12-07#thread1")
    chat = _dead_promise("dddddddddddddddd", "chat", who="chat_juniper", evidence_h=0)
    for waiting in (nine, [*nine, chat]):
        state, seated, _ = slots.seat_promise(PrimeStateV1(concerns=held, waiting=waiting), chat, T0)
        ids = [w.concern_id for w in state.waiting]
        assert seated and "3859e80b792dd7af" in ids and len(ids) == slots.WAITING_MAX
        assert {w.concern_id for w in nine} <= set(ids)  # nothing dropped
        assert not state.concern_record  # nothing closed


@pytest.mark.usefixtures("three_slots")
def test_a_chat_promise_saved_before_the_turn_who_field_still_moves_and_goes_first():
    """Orion's review, PR #4770 round 3: the move and the waiting-list order read the kind of turn the same way the
    take-on does (concern_turn_who: the field, else the text), not the raw field."""
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _concern("4ae6ca29d94aff9c", event_ref="project:proj_cd9565849021")]
    at = T0 - timedelta(hours=0.5)
    old_chat = PrimeConcernV1(concern_id="dddddddddddddddd", text="a promise I made in a chat with Juniper (chat)",
                              event_ref="turn:chat", opened_at=at, last_evidence_at=at)  # no turn_who: saved before it
    assert old_chat.turn_who is None and hb.concern_turn_who(old_chat) == "chat_juniper"
    older_dead = _dead_promise("cccccccccccccccc", "c3", evidence_h=2)
    # The bound holds the curiosity promise back (as the 24 h turn-slot hold does live), so only the order is tested.
    state, rep = slots.run_contest(PrimeStateV1(concerns=held, waiting=[older_dead, old_chat]), T0,
                                   promise_bound=lambda st, p: None if p.concern_id == "dddddddddddddddd" else "held")
    assert rep.seated == ["dddddddddddddddd"]
    assert rep.moved == [("3859e80b792dd7af", "dddddddddddddddd")] and not rep.displaced


# --- issue #4777: a promise I made outside a chat with Juniper never pushes out Orion's live project ---------------------------------


def _project(cid="4ae6ca29d94aff9c", *, evidence_h=10.0):
    at = T0 - timedelta(hours=evidence_h)
    return PrimeConcernV1(concern_id=cid, text="What Did Orion See?", event_ref="project:proj_cd9565849021",
                          opened_at=at, last_evidence_at=at, act_opened_at=at)


def test_the_project_prefix_has_one_home():
    from orion.prime import project_concerns, slots, state
    from orion.prime.intention_sources import project_step
    assert slots.PROJECT_EVENT_PREFIX is state.PROJECT_EVENT_PREFIX
    assert project_concerns.PREFIX is state.PROJECT_EVENT_PREFIX
    assert project_step.PREFIX is state.PROJECT_EVENT_PREFIX


@pytest.mark.usefixtures("three_slots")
def test_a_never_carried_promise_waits_rather_than_push_out_a_live_project():
    # Issue #4777's check: 3 full slots, an active project concern, a curiosity-run promise. The project stays.
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _project()]
    new = _dead_promise("652567aaaaaaaaaa", "new", evidence_h=0)
    state, seated, why = slots.seat_promise(PrimeStateV1(concerns=held), new, T0)
    assert not seated and "my live project" in why
    assert "4ae6ca29d94aff9c" in {c.concern_id for c in state.concerns} and not state.concern_record
    assert [w.concern_id for w in state.waiting] == ["652567aaaaaaaaaa"]
    lines = [o for o in state.recent_outcomes if "did not push my project out" in o]
    assert len(lines) == 1 and "652567aaaaaaaaaa" in lines[0] and "it waits for a slot" in lines[0]
    # The waiting list retries every tick; the line is written once, not every tick.
    again, rep = slots.run_contest(state, T0 + timedelta(minutes=1))
    assert not rep.seated and not rep.displaced
    assert len([o for o in again.recent_outcomes if "did not push my project out" in o]) == 1


@pytest.mark.usefixtures("three_slots")
@pytest.mark.parametrize("who", ["curiosity", "consult", "letter", "play"])
def test_a_never_carried_promise_takes_the_next_weakest_slot_not_the_project(who):
    from orion.prime import slots
    plain = _concern("cccccccccccccccc").model_copy(update={"last_evidence_at": T0, "opened_at": T0})
    held = [_project(evidence_h=10), plain, _dead_promise("3859e80b792dd7af", "c1", evidence_h=7)]
    new = _dead_promise("652567aaaaaaaaaa", "new", who=who, evidence_h=0)
    state, seated, why = slots.seat_promise(PrimeStateV1(concerns=held), new, T0)
    ids = {c.concern_id for c in state.concerns}
    assert seated and why is None and "4ae6ca29d94aff9c" in ids and "652567aaaaaaaaaa" in ids
    assert [r.concern_id for r in state.concern_record] == ["cccccccccccccccc"]
    assert any("did not push my project out" in o and "next weakest" in o for o in state.recent_outcomes)
    # The close note (it reaches grammar_acts) also names the spared project (Orion's review, PR #4851 round 2).
    assert "my live project (4ae6ca29d94aff9c) was spared" in (state.concern_record[-1].note or "")


@pytest.mark.usefixtures("three_slots")
def test_a_graded_project_is_not_protected():
    # Its act already closed: it is not live work, and it goes first as before.
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _project().model_copy(update={"graded": "settled"})]
    new = _dead_promise("652567aaaaaaaaaa", "new", evidence_h=0)
    state, seated, _ = slots.seat_promise(PrimeStateV1(concerns=held), new, T0)
    assert seated and "4ae6ca29d94aff9c" not in {c.concern_id for c in state.concerns}
    assert not any("did not push my project out" in o for o in state.recent_outcomes)


@pytest.mark.usefixtures("three_slots")
@pytest.mark.parametrize("who", ["chat_juniper", None])
def test_a_chat_promise_still_pushes_out_the_project_as_before(who):
    # The converse (Juniper 2026-12-09): a promise from a chat with Juniper keeps today's rule. With nothing it may
    # move (the held promises are chat promises too), the project is the weakest non-promise and is displaced.
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", who="chat_juniper", evidence_h=7),
            _dead_promise("56c63b5affb9fd6b", "c2", who="chat_juniper", evidence_h=6), _project()]
    # who=None: an unreadable kind is not judged never-carried (as the take-on lets it through), so it keeps the rule.
    chat = PrimeConcernV1(concern_id="dddddddddddddddd", text="a promise I made in a chat with Juniper (chat)" if who
                          else "a promise (no kind in its text)", event_ref="turn:chat", opened_at=T0,
                          last_evidence_at=T0, turn_who=who)
    state, seated, why = slots.seat_promise(PrimeStateV1(concerns=held), chat, T0)
    assert seated and why is None
    assert [r.concern_id for r in state.concern_record] == ["4ae6ca29d94aff9c"]
    assert state.concern_record[-1].end == "displaced"
    assert not any("did not push my project out" in o for o in state.recent_outcomes)


@pytest.mark.usefixtures("three_slots")
def test_a_never_carried_promise_the_loop_guard_queued_still_gets_its_line_once():
    # Review finding: the hand-back queues a promise its loop guard holds back without seat_promise; the line comes on
    # the first retry, and only once.
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _project()]
    new = _dead_promise("652567aaaaaaaaaa", "new", evidence_h=0)
    state = slots.queue(PrimeStateV1(concerns=held), new, now=T0)
    for i in range(3):
        state, rep = slots.run_contest(state, T0 + timedelta(minutes=i))
        assert not rep.seated and not rep.displaced
    assert len([o for o in state.recent_outcomes if "did not push my project out" in o]) == 1
    assert "4ae6ca29d94aff9c" in {c.concern_id for c in state.concerns}


# --- issue #4864: a waiting concern never pushes out Orion's live project in the contest -------------------------------


def _letter_thread(cid="4ca6bdc59af63e66", *, evidence_h=1.0):
    at = T0 - timedelta(hours=evidence_h)
    return PrimeConcernV1(concern_id=cid, text="a thread from my day letter", event_ref="orion_day_letter:2026-12-09#1",
                          opened_at=at, last_evidence_at=at)


def _fresh(cid, *, evidence_h=2.0):
    at = T0 - timedelta(hours=evidence_h)
    return _concern(cid).model_copy(update={"opened_at": at, "last_evidence_at": at, "act_opened_at": at})


@pytest.mark.usefixtures("three_slots")
def test_a_waiting_letter_thread_does_not_displace_a_quiet_live_project():
    # Live 2026-12-09 08:15:49Z: project 4ae6ca29 (quiet 16.2 h, unscored) lost its slot to letter thread 4ca6bdc5
    # ("both unscored, newer evidence"); act act_14f631499c5b65e88b8a92be closed. Now the project stays.
    from orion.prime import slots
    held = [_project(evidence_h=16.2), _fresh("aaaaaaaaaaaaaaaa"), _fresh("bbbbbbbbbbbbbbbb", evidence_h=3)]
    state = PrimeStateV1(concerns=held, waiting=[_letter_thread()], last_thought_at=T0)
    for i in range(3):
        state, rep = slots.run_contest(state, T0 + timedelta(minutes=i))
        assert not rep.displaced and not rep.seated
        assert rep.kept == [("4ae6ca29d94aff9c", "4ca6bdc59af63e66")]  # structured, every tick (Orion's review)
    assert "4ae6ca29d94aff9c" in {c.concern_id for c in state.concerns} and not state.concern_record
    assert [w.concern_id for w in state.waiting] == ["4ca6bdc59af63e66"]
    lines = [o for o in state.recent_outcomes if "my project kept its slot" in o]
    assert len(lines) == 1 and "4ca6bdc59af63e66" in lines[0] and "4ae6ca29d94aff9c" in lines[0]
    assert "at 12:00 UTC" in lines[0] and "stays on my waiting list until a slot frees" in lines[0]
    # Prime's frame says so too, without also calling it displaceable (review finding).
    line = slots.standing_lines(state, T0)["4ae6ca29d94aff9c"]
    assert "never displaced: my live project" in line and "can be displaced" not in line


@pytest.mark.usefixtures("three_slots")
def test_a_new_top_waiting_concern_does_not_repeat_the_project_line():
    # Review finding: the line is keyed on the project, so a different waiting concern on the next tick adds none.
    from orion.prime import slots
    held = [_project(evidence_h=16.2), _fresh("aaaaaaaaaaaaaaaa"), _fresh("bbbbbbbbbbbbbbbb", evidence_h=3)]
    state = PrimeStateV1(concerns=held, waiting=[_letter_thread(evidence_h=2)], last_thought_at=T0)
    state, _ = slots.run_contest(state, T0)
    state = slots.queue(state, _letter_thread("5555555555555555", evidence_h=0), now=T0)
    state, rep = slots.run_contest(state, T0 + timedelta(minutes=1))
    assert not rep.displaced
    assert len([o for o in state.recent_outcomes if "my project kept its slot" in o]) == 1


@pytest.mark.usefixtures("three_slots")
def test_one_tick_can_take_another_slot_and_still_keep_the_project():
    # Review finding: with 2 displacements per tick, the first takes a quiet plain concern, the second is blocked.
    from orion.prime import slots
    held = [_project(evidence_h=16.2), _fresh("cccccccccccccccc", evidence_h=14), _fresh("aaaaaaaaaaaaaaaa")]
    waiting = [_letter_thread(evidence_h=1), _concern("6666666666666666").model_copy(
        update={"last_evidence_at": T0 - timedelta(hours=2), "opened_at": T0 - timedelta(hours=2)})]
    state = PrimeStateV1(concerns=held, waiting=waiting, last_thought_at=T0)
    state, rep = slots.run_contest(state, T0, max_displacements=2)
    assert rep.displaced == [("cccccccccccccccc", "4ca6bdc59af63e66")]
    assert "4ae6ca29d94aff9c" in {c.concern_id for c in state.concerns}
    assert len([o for o in state.recent_outcomes if "my project kept its slot" in o]) == 1


@pytest.mark.parametrize("case", ["settled", "lapsed", "taken_on", "not_a_project"])
def test_the_standing_line_marks_only_a_live_project(case):
    from orion.prime import slots
    p = _project(evidence_h=16.2)
    p = p.model_copy(update={"graded": case}) if case in ("settled", "lapsed") else p
    p = p.model_copy(update={"event_ref": None}) if case == "not_a_project" else p
    taken = frozenset({p.concern_id}) if case == "taken_on" else frozenset()
    line = slots.standing_lines(PrimeStateV1(concerns=[p], last_thought_at=T0), T0, taken_on=taken)[p.concern_id]
    assert "my live project" not in line


@pytest.mark.usefixtures("three_slots")
def test_the_contest_takes_the_next_weakest_displaceable_slot_not_the_project():
    from orion.prime import slots
    held = [_project(evidence_h=16.2), _fresh("cccccccccccccccc", evidence_h=14), _fresh("aaaaaaaaaaaaaaaa")]
    state = PrimeStateV1(concerns=held, waiting=[_letter_thread()], last_thought_at=T0)
    state, rep = slots.run_contest(state, T0)
    assert rep.displaced == [("cccccccccccccccc", "4ca6bdc59af63e66")]
    assert {c.concern_id for c in state.concerns} == {"4ae6ca29d94aff9c", "aaaaaaaaaaaaaaaa", "4ca6bdc59af63e66"}
    assert not any("my project kept its slot" in o for o in state.recent_outcomes)


@pytest.mark.usefixtures("three_slots")
@pytest.mark.parametrize("graded", ["settled", "lapsed"])
def test_a_closed_project_is_displaceable_in_the_contest(graded):
    # The converse: once the project's own act closed or lapsed, it is not live work and goes as before.
    from orion.prime import slots
    held = [_project(evidence_h=16.2).model_copy(update={"graded": graded}), _fresh("aaaaaaaaaaaaaaaa"),
            _fresh("bbbbbbbbbbbbbbbb", evidence_h=3)]
    state = PrimeStateV1(concerns=held, waiting=[_letter_thread()], last_thought_at=T0)
    state, rep = slots.run_contest(state, T0)
    assert rep.displaced == [("4ae6ca29d94aff9c", "4ca6bdc59af63e66")]
    assert not any("my project kept its slot" in o for o in state.recent_outcomes)


@pytest.mark.usefixtures("three_slots")
def test_a_waiting_chat_promise_still_displaces_the_project_through_seat_promise():
    # Juniper 2026-12-09: a promise from a chat with Juniper still can end the project (seat_promise rule).
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", who="chat_juniper", evidence_h=7),
            _dead_promise("56c63b5affb9fd6b", "c2", who="chat_juniper", evidence_h=6), _project(evidence_h=16.2)]
    chat = PrimeConcernV1(concern_id="dddddddddddddddd", text="a promise I made in a chat with Juniper (chat)",
                          event_ref="turn:chat", opened_at=T0, last_evidence_at=T0, turn_who="chat_juniper")
    state = slots.queue(PrimeStateV1(concerns=held, last_thought_at=T0), chat, now=T0)
    state, rep = slots.run_contest(state, T0)
    assert rep.displaced == [("4ae6ca29d94aff9c", "dddddddddddddddd")]
    assert state.concern_record[-1].end == "displaced"


@pytest.mark.usefixtures("three_slots")
def test_a_protected_project_still_fades_and_the_waiting_concern_then_gets_its_slot():
    # Orion's review of PR #4904: protection holds only until the project's own life (24 h) runs out.
    from orion.prime import slots
    from orion.prime.state import observe
    held = [_project(evidence_h=16.2), _fresh("aaaaaaaaaaaaaaaa"), _fresh("bbbbbbbbbbbbbbbb", evidence_h=3)]
    state = PrimeStateV1(concerns=held, waiting=[_letter_thread(evidence_h=0)], last_thought_at=T0)
    state, rep = slots.run_contest(state, T0)
    assert rep.kept and not rep.displaced
    later = T0 + timedelta(hours=8)  # the project's evidence is now 24.2 h old
    state = observe(state.model_copy(update={"last_thought_at": later}), PrimeSnapshotV1(binding=[], body_ok=True),
                    later)
    assert [r.end for r in state.concern_record if r.concern_id == "4ae6ca29d94aff9c"] == ["faded"]
    state, rep = slots.run_contest(state, later)
    assert rep.seated == ["4ca6bdc59af63e66"] and not rep.kept


@pytest.mark.usefixtures("three_slots")
def test_many_waiting_never_carried_promises_write_one_project_line():
    # Orion's review of PR #4904: PR #4851's line was once per promise, so 8 waiting promises took 8 of 10 lines.
    from orion.prime import slots
    held = [_dead_promise("3859e80b792dd7af", "c1", evidence_h=7), _dead_promise("56c63b5affb9fd6b", "c2", evidence_h=6),
            _project()]
    state = PrimeStateV1(concerns=held)
    for i in range(4):
        state = slots.queue(state, _dead_promise(f"65256{i}aaaaaaaaaa", f"n{i}", evidence_h=0), now=T0)
    state, rep = slots.run_contest(state, T0)
    assert not rep.seated
    assert len([o for o in state.recent_outcomes if "did not push my project out" in o]) == 1
