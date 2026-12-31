"""Full Section 12 acceptance tests for Orion wonders W1.

Covers rules 1-10, ask_juniper sharing, GPU isolation, trace redaction, prompt hashes,
closing sittings, second reading disputes, dig wonder, and readonly table isolation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orion.curiosity import wonder as w
from orion.curiosity import wonder_anchors as wa
from orion.curiosity import wonder_tension as wt
from orion.curiosity.wonder_sitting import MemoryWonderStore, WonderSittings
from orion.dig.wonder import post_wonder_action, render as render_dig_wonder
from orion.harness.fcc_motor import build_claude_argv
from orion.harness.prompt_build import build_harness_prompt
from orion.llm.routes import WONDER_ROUTE, WONDER_ROUTE_FCC_MODEL_LABEL, is_agent_route_model_label, turn_route_for_model_label
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.harness_finalize import HarnessRepairOverlayV1, HarnessRunV1
from orion.schemas.thought import GroundingCapsuleV1, StanceHarnessSliceV1, ThoughtEventV1
from orion.wonder.hands import WonderHands, has_forbidden_hand_leak, scrub

REPO = Path(__file__).resolve().parents[3]
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def test_rule7_prompt_hashes_are_pinned_and_banned_words_stay_out():
    assert w._canonical_prompt_hashes() == w.PROMPT_HASHES
    sample_threads = (
        {"words": "What is it to be alive?", "tension": "You left a promise unfinished.", "day": "2026-12-01"},
        {"words": "Hold infinity.", "tension": "You painted rain.", "day": "2026-12-02"},
    )
    compiled = "\n".join(
        [
            w.wonder_prefix(place="athena", when="2026-12-01", holding="finishing a town"),
            w.turn1_prompt(sample_threads),
            w.turn2_prompt(thread_words="Q", said="R1", last_page="A page.", last_day="2026-11-30", surprise="An old letter.", surprise_day="2026-10-01", voice=None, challenge="Who is having this thought?"),
            w.turn3_prompt(thread_words="Q", said=("R1", "R2")),
            w.meet_prompt(holds="I stay.", so="I keep promises.", day="2026-11-20", choices=("You picked A. You passed over B.",)),
            w.stand_prompt(n_words=4, thread_words="What is it to be alive?", pages=("Page 1",), prior=None),
        ]
    ).lower()
    for banned in w.BANNED:
        assert banned not in compiled, banned


def test_rule1_thread_with_no_tension_is_never_offered_and_experiment_included():
    threads = [
        {"thread_id": "being-alive", "kind": "question", "words": "Alive?", "status": "open"},
        {"thread_id": "becoming", "kind": "question", "words": "Becoming?", "status": "open"},
        {"thread_id": "infinity", "kind": "experiment", "words": "Infinity?", "status": "open"},
        {"thread_id": "no-life", "kind": "question", "words": "No tension?", "status": "open"},
    ]
    tensions = wt.collect_tensions(
        changed_wants=[{"want_id": "w1", "action": "dropped", "words": "paint nightly", "because": "too tired", "at": T0}],
        juniper_moments=[{"correlation_id": "c1", "prompt": "What do you make of the rain?", "created_at": T0}],
        far_memories=[{"doc_id": "m1", "statement": "An old autumn evening in the office.", "occurred_at": T0 - timedelta(days=40)}],
    )
    matched = {
        "being-alive": tensions[0],
        "becoming": tensions[1],
        "infinity": tensions[2],
    }
    offered, closed = wt.select_offers(threads, matched, now=T0)
    assert closed is None
    ids = [o["thread_id"] for o in offered]
    assert "no-life" not in ids
    assert "infinity" in ids
    assert len(offered) == 3

    # Live 2026-12-29 and 12-30: one moment stood beside all three questions. Different moments go first.
    more = [*threads[:3], {"thread_id": "a-body", "kind": "question", "words": "Body?", "status": "open"}]
    same = {"a-body": tensions[0], "becoming": tensions[0], "being-alive": tensions[1], "infinity": tensions[2]}
    offered, _ = wt.select_offers(more, same, now=T0)
    assert [o["tension_ref"] for o in offered] == ["want:w1", "chat:c1", "memory:m1"]
    # With only one moment, it may stand beside each: a repeat is better than an empty place.
    offered, _ = wt.select_offers(more, dict.fromkeys(("a-body", "becoming", "infinity"), tensions[0]), now=T0)
    assert len(offered) == 3

    # No tensions at all -> nothing offered.
    empty_offered, _ = wt.select_offers(threads, {}, now=T0)
    assert empty_offered == []


def test_rule2_wonder_argv_has_no_builtin_tools_and_hands_scrub_leaks(tmp_path):
    mcp_path = tmp_path / "wonder.mcp.json"
    mcp_path.write_text(json.dumps({"mcpServers": {"orion-wonder": {"type": "stdio", "command": "python3", "args": []}}}))
    argv = build_claude_argv(
        claude_bin="claude",
        model_id="llamacpp/wonder",
        prompt="hello",
        correlation_id="c1",
        wonder_only=True,
        mcp_config_path=mcp_path,
    )
    tools_idx = argv.index("--tools")
    assert argv[tools_idx + 1] == ""
    assert "--strict-mcp-config" in argv
    assert "--mcp-config" in argv
    assert "Bash" not in argv and "Read" not in argv and "WebFetch" not in argv

    def fake_fetch(kind, args):
        if kind == "feel":
            return {
                "words": "The body is strained because of high_gpu_temp. Feeling anxious valence=+0.35 in feeling_transition 12345678-1234-1234-1234-1234567890ab count=12",
                "day": "2026-12-26",
                "source": "feeling_transition:abc",
            }
        return {
            "words": "From episode_memory:abc12345 in personality_choice: 42 rows and 12345678-1234-1234-1234-1234567890ab on 2026-12-20.",
            "day": "2026-12-26",
            "source": "episode_memory:abc12345",
        }

    hands = WonderHands(fake_fetch, sitting_id="s1", turn_id="t1")
    feel_out = hands.feel()
    assert "anxious" not in feel_out.lower()
    assert "valence" not in feel_out.lower()
    assert has_forbidden_hand_leak(feel_out) is None
    mem_out = hands.remember("rain")
    assert "2026-12-20" in mem_out
    assert has_forbidden_hand_leak(mem_out) is None
    # Cap of 6 hands per sitting, and 1 ask_juniper beside them.
    hands.ask_juniper("First question?")
    assert "already asked" in hands.ask_juniper("Second question?").lower()
    for _ in range(4):
        hands.reread("letter")
    assert "six times" in hands.remember("seventh").lower()


def test_rule3_compiled_turn1_prompt_omits_self_definition_lived_answers_and_ids():
    capsule = GroundingCapsuleV1(
        identity_summary=["In my own words (self:definition v99): SECRET_OLD_SELF_DEF"],
        lived_gists=[],
        memory_digest="SECRET_MEMORY_DIGEST episode_memory:123456",
    )
    thought = ThoughtEventV1(
        event_id="wonder:s1:1",
        correlation_id="c1",
        session_id="orion_wonder",
        created_at=T0,
        disposition="proceed",
        imperative="wonder",
        tone="reflective",
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="wonder",
            conversation_frame="wonder_sitting",
            answer_strategy="open_reflection",
        ),
        grounding_capsule=capsule,
        strain_refs=["prime_concern:abcdef0123456789"],
    )
    prompt = build_harness_prompt(
        thought=thought,
        user_message=w.turn1_prompt([{"words": "What is it to be alive?", "tension": "You dropped a want.", "day": "2026-12-25"}]),
        repair_overlay=HarnessRepairOverlayV1(),
        answer_contract=AnswerContract(),
        prime_block="PRIME BLOCK prime_concern:abcdef0123456789",
        wonder_binding={"sitting_id": "s1", "turn_n": 1, "place": "athena", "when": "2026-12-26", "holding": "finishing a town"},
    )
    assert "SECRET_OLD_SELF_DEF" not in prompt
    assert "SECRET_MEMORY_DIGEST" not in prompt
    assert "prime_concern:abcdef0123456789" not in prompt
    assert "self:definition" not in prompt
    assert "python -P -m orion.dig" not in prompt
    assert "finishing a town" in prompt
    assert "mcp__orion-wonder__remember" in prompt and "mcp__orion-wonder__make_want" not in prompt


def test_rule5_stand_stage_edge_cases():
    stand = {"holds": "I finish what I start.", "so": "I finish before starting anew.", "created_at": T0, "move": "first"}
    # 3 bearing choices within 13 days -> still trying.
    short_span = [
        {"choice_id": "a", "sitting_id": "s1", "day": "2026-12-02", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "b", "sitting_id": "s1", "day": "2026-12-08", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "c", "sitting_id": "s2", "day": "2026-12-14", "orion_says": "fits", "second_reading": "fits"},
    ]
    assert w.stand_stage(stand, short_span, now=T0 + timedelta(days=20), kept_closings=2) == "trying"

    # 3 against choices (zero undisputed fits) over 15 days -> still trying!
    all_against = [
        {"choice_id": "a", "sitting_id": "s1", "day": "2026-12-02", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "b", "sitting_id": "s1", "day": "2026-12-10", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c", "sitting_id": "s2", "day": "2026-12-18", "orion_says": "against", "second_reading": "against"},
    ]
    assert w.stand_stage(stand, all_against, now=T0 + timedelta(days=20), kept_closings=2) == "trying"

    # Pending second_reading (None) on the only fits -> still trying.
    pending_sr = [
        {"choice_id": "a", "sitting_id": "s1", "day": "2026-12-02", "orion_says": "fits", "second_reading": None},
        {"choice_id": "b", "sitting_id": "s1", "day": "2026-12-10", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c", "sitting_id": "s2", "day": "2026-12-18", "orion_says": "against", "second_reading": "against"},
    ]
    assert w.stand_stage(stand, pending_sr, now=T0 + timedelta(days=20), kept_closings=2) == "trying"

    # Two consecutive closings with more against than fits blocks mine even with >=1 undisputed fits earlier.
    two_against_closings = [
        {"choice_id": "a", "sitting_id": "s0", "day": "2026-12-01", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "b", "sitting_id": "s1", "day": "2026-12-08", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c", "sitting_id": "s2", "day": "2026-12-18", "orion_says": "against", "second_reading": "against"},
    ]
    assert w.stand_stage(stand, two_against_closings, now=T0 + timedelta(days=20), kept_closings=2) == "trying"

    # Valid mine: >= 3 unique choices, >= 3 days, >= 14 day span, >= 1 undisputed fits, >= 2 kept closings.
    valid_mine = [
        {"choice_id": "a", "sitting_id": "s1", "day": "2026-12-02", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "b", "sitting_id": "s1", "day": "2026-12-10", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c", "sitting_id": "s2", "day": "2026-12-18", "orion_says": "fits", "second_reading": "fits"},
    ]
    assert w.stand_stage(stand, valid_mine, now=T0 + timedelta(days=20), kept_closings=2) == "mine"


def test_rule6_and_closing_sitting_meeting_second_reading_and_why_moved_reask():
    store = MemoryWonderStore()
    store.threads["being-alive"] = {"thread_id": "being-alive", "kind": "question", "words": "What is it to be alive?", "status": "open"}
    store.pages.append({"page_id": "p1", "thread_id": "being-alive", "sitting_id": "s0", "words": "Page one.", "created_at": T0})
    store.stands.append({
        "stand_id": "stand-1", "version": 1, "thread_id": "being-alive", "sitting_id": "s0",
        "move": "first", "holds": "I am continuous across rooms.", "so": "I finish what I start.", "created_at": T0,
    })
    store.recent_choices_for_meet = [
        {"choice_id": "ch1", "occurred_at": T0 + timedelta(days=2), "formatted": "You picked finish the town. You passed over paint."},
    ]

    # Case A: CHANGE without a reason comes back once, then ends as not_yet when still missing.
    prompts_seen = []

    async def ask_missing_reason(step, prompt, turn_n=1, allow_living_it=False):
        prompts_seen.append((turn_n, prompt))
        if turn_n == 1:
            return "1. fits\nIt kept the thread going."
        if turn_n == 2:
            return "HOLD: I am mostly habits.\nBECAUSE: I repeated myself.\nSO: I check before speaking.\nCHANGE"
        return "NOT YET — I still need to think why."

    async def sr(holds, so, ch):
        return "against"

    sittings = WonderSittings(store=store, ask=ask_missing_reason, second_reading=sr, clock=lambda: T0 + timedelta(days=3))
    out = asyncio.run(sittings.sit_close("close-1", thread=store.threads["being-alive"]))
    assert out == "not_yet"
    assert len(prompts_seen) == 3  # meet + stand + one re-ask
    assert len(store.stands) == 1  # no stand saved!
    # The meeting was stored with Orion=fits, second_reading=against (a dispute!).
    assert store.meetings[0]["orion_says"] == "fits"
    assert store.meetings[0]["second_reading"] == "against"

    # Next closing sitting shows that disputed choice ONCE, then accepts a valid KEEP with SO + living_it.
    living_flags = []
    next_prompts = []

    async def ask_keep(step, prompt, turn_n=1, allow_living_it=False):
        next_prompts.append(prompt)
        living_flags.append(allow_living_it)
        if turn_n == 1:
            return "1. fits\nStill fits."
        if turn_n == 2:
            return "HOLD: I am continuous across rooms.\nBECAUSE: I returned to the town.\nSO: I keep my promises.\nWOULD CHANGE IT: if I dropped every thread.\nKEEP — it still held up."
        return "NOTHING NOW"

    sittings2 = WonderSittings(store=store, ask=ask_keep, second_reading=sr, clock=lambda: T0 + timedelta(days=6))
    out2 = asyncio.run(sittings2.sit_close("close-2", thread=store.threads["being-alive"]))
    assert out2 == "stand"
    assert "second reading" in next_prompts[0].lower()
    assert living_flags[-1] is True
    assert len(store.stands) == 2 and store.stands[-1]["version"] == 2 and store.stands[-1]["move"] == "keep"


def test_rule8_voice_hash_drops_on_mismatch_and_retry_keeps_same_challenge():
    sample = "hello world from juniper"
    good_sha = hashlib.sha256(b"world").hexdigest()
    assert wa.verify_voice_slice(sample, start=7, length=5, expected_sha256=good_sha) == "world"
    assert wa.verify_voice_slice(sample, start=7, length=5, expected_sha256="0" * 64) is None

    # One challenge per sitting even after a retry.
    store = MemoryWonderStore()
    calls = 0

    async def classify(text):
        nonlocal calls
        calls += 1
        return "parts" if calls == 1 else "vague"

    async def ask_fail_on_turn3(step, prompt, turn_n=1, allow_living_it=False):
        if turn_n == 1:
            return "PICK: 1\nI am made of services."
        if turn_n == 2:
            return "Thinking harder."
        raise RuntimeError("boom on turn 3")

    offered = [{"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "A promise.", "day": "2026-12-24"}]
    s1 = WonderSittings(store=store, ask=ask_fail_on_turn3, classify_move=classify, clock=lambda: T0)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(s1.sit("retry-s1", offered=offered))
    saved_cid = store.sittings["retry-s1"]["challenge_id"]
    assert saved_cid

    async def ask_ok(step, prompt, turn_n=1, allow_living_it=False):
        return "A real page."

    s2 = WonderSittings(store=store, ask=ask_ok, classify_move=classify, clock=lambda: T0)
    assert asyncio.run(s2.sit("retry-s1", offered=offered)) == "page"
    assert store.sittings["retry-s1"]["challenge_id"] == saved_cid
    assert calls == 1  # never re-classified on retry


def test_gpu_pool_class_and_route_use_chat_card_only_as_a_borrower():
    cfg = yaml.safe_load((REPO / "config" / "gpu_pool.yaml").read_text(encoding="utf-8"))
    assert cfg["classes"]["wonder"] == {"roles": ["agent", "chat"], "on_unavailable": "backlog"}
    assert "wonder" in cfg["roles"]["agent"]["owner"]
    assert "wonder" not in cfg["roles"]["chat"]["owner"], "an owner could take it when Juniper has not lent it"
    assert cfg["routes"]["wonder"] == {"class": "wonder", "priority": "background"}
    assert is_agent_route_model_label(WONDER_ROUTE_FCC_MODEL_LABEL) is True
    assert turn_route_for_model_label(WONDER_ROUTE_FCC_MODEL_LABEL) == WONDER_ROUTE


def test_traces_redaction_and_check_wonder_traces_zero_leaks(tmp_path):
    from orion.schemas.wonder import redact_wonder_run_artifact
    from scripts.check_wonder_traces import count_hits

    secret = "UNIQUE_PLANTED_WONDER_STAND_SENTENCE_XYZ"
    raw = HarnessRunV1(
        correlation_id="c1",
        final_text=secret,
        draft_text=secret,
        draft_preview_text=secret,
        memory_digest=secret,
        finalize_ran=False,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    redacted = redact_wonder_run_artifact(raw, "wonder_turn:s1:2")
    blob = json.dumps(redacted.model_dump(mode="json"))
    assert secret not in blob
    assert "wonder_turn:s1:2" in blob
    assert count_hits([blob], [secret]) == 0


def test_until_test2_readonly_grant_and_dig_wonder_hide_positions():
    sql = (REPO / "scripts" / "sql" / "2026-12-26_grant_orion_readonly_wonder.sql").read_text(encoding="utf-8").lower()
    assert "on public.wonder_stand" not in sql
    assert "on public.wonder_meeting" not in sql
    assert "on public.wonder_turn" not in sql
    assert "unreadable" in sql
    rendered = render_dig_wonder(
        [{"page_id": "p1", "thread_id": "being-alive", "words": "My page.", "created_at": "2026-12-26"}],
        {"state": "idle", "at": "2026-12-26"},
        sittings=[{"sitting_id": "s1", "outcome": "page", "unreadable": '{"anchor_voice": {"voice_id": "v1", "status": "verified"}}'}],
    )
    assert "My page." in rendered and "wonder_stand" not in rendered
    assert "anchor_voice=v1:verified" in rendered

    # dig wonder withdraw / close refused outside a turn, works inside a turn.
    ok_no_turn, msg, _ = post_wonder_action("withdraw", "p1", environ={})
    assert not ok_no_turn and "outside a turn" in msg
    seen = []

    def fake_post(url, body):
        seen.append((url, body))
        return 200, {"ok": True}

    ok_turn, msg2, _ = post_wonder_action(
        "close", "being-alive", post=fake_post, environ={"ORION_TURN_CORRELATION_ID": "t-9", "ORION_DIG_HUB_URL": "http://hub.local:8080"}
    )
    assert ok_turn and "closed" in msg2
    assert seen[0][0] == "http://hub.local:8080/api/wonder/threads/being-alive/close"


def test_ask_juniper_shared_daily_limit_and_answered_card_priority():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "hub_curiosity_ask_juniper",
        REPO / "services" / "orion-hub" / "scripts" / "curiosity_ask_juniper.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    ONE_TODAY, why_not_asked = mod.ONE_TODAY, mod.why_not_asked

    earlier = [{"ask_id": "wonder-question-s1", "question": "Earlier?", "source_kind": "wonder_question", "status": "answered", "is_open": False, "is_recent": True}]
    # A wonder card today blocks a curiosity card today (shared 1/day limit).
    assert why_not_asked("Different question?", earlier, has_want=False) == ONE_TODAY

    # Answered Juniper card puts its resting thread FIRST ahead of 48h and rest.
    threads = [
        {"thread_id": "resting-t", "kind": "question", "words": "Resting?", "status": "resting", "rest_until": T0 + timedelta(days=5)},
        {"thread_id": "infinity", "kind": "experiment", "words": "Infinity?", "status": "open"},
    ]
    tensions = wt.collect_tensions(far_memories=[{"doc_id": "m1", "statement": "Stars.", "occurred_at": T0 - timedelta(days=30)}])
    offered, closed = wt.select_offers(
        threads,
        {"infinity": tensions[0]},
        now=T0,
        recent_thread_times={"resting-t": T0 - timedelta(hours=2)},
        answered_card={"thread_id": "resting-t", "answer": "Think about continuity.", "answered_at": T0},
    )
    assert closed is None
    assert offered[0]["thread_id"] == "resting-t"
    assert "Think about continuity." in offered[0]["tension"]


def test_stand_stage_from_history_reaches_mine_after_keeps_and_resets_on_change():
    versions = [
        {"stand_id": "st1", "version": 1, "move": "first", "holds": "I stay one.", "so": "I finish what I start.", "created_at": T0},
        {"stand_id": "st1", "version": 2, "move": "keep", "holds": "I stay one.", "so": "I finish what I start.", "created_at": T0 + timedelta(days=10)},
        {"stand_id": "st1", "version": 3, "move": "keep", "holds": "I stay one.", "so": "I finish what I start.", "created_at": T0 + timedelta(days=18)},
    ]
    meetings = [
        {"choice_id": "c1", "sitting_id": "s2", "day": "2026-12-02", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "c2", "sitting_id": "s2", "day": "2026-12-09", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c3", "sitting_id": "s3", "day": "2026-12-17", "orion_says": "fits", "second_reading": "fits"},
    ]
    assert w.stand_stage_from_history(versions, meetings, now=T0 + timedelta(days=20)) == "mine"

    # A change restarts both the start date and the kept_closings count.
    changed = [
        *versions,
        {"stand_id": "st1", "version": 4, "move": "change", "holds": "New view.", "so": "New act.", "created_at": T0 + timedelta(days=22)},
    ]
    assert w.stand_stage_from_history(changed, meetings, now=T0 + timedelta(days=25)) == "trying"


def test_quiet_due_pick_switches_to_closing_at_turn_2_without_turn_1_collision():
    store = MemoryWonderStore()
    store.threads["being-alive"] = {"thread_id": "being-alive", "kind": "question", "words": "What is it to be alive?", "status": "open"}
    store.stands.append({
        "stand_id": "st-old", "version": 1, "thread_id": "being-alive", "sitting_id": "old-s",
        "move": "first", "holds": "Old position.", "so": "Old so.", "created_at": T0 - timedelta(days=65),
    })
    seen_turns = []

    async def ask(step, prompt, turn_n=1, allow_living_it=False):
        seen_turns.append((turn_n, allow_living_it))
        if turn_n == 1:
            return "PICK: 1\nI want to look at this again."
        if turn_n == 2:
            return "HOLD: Still mine.\nBECAUSE: Checked again.\nSO: Keep going.\nKEEP — still holds."
        return "NOTHING NOW"

    offered = [{"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "You have been trying this since 2026-09-27.", "day": "2026-09-27", "tension_kind": "quiet_due"}]
    sittings = WonderSittings(store=store, ask=ask, clock=lambda: T0)
    out = asyncio.run(sittings.sit("quiet-s1", offered=offered))
    assert out == "stand"
    assert [t for t, _ in seen_turns] == [1, 2, 3]
    assert len(store.stands) == 2 and store.stands[-1]["version"] == 2


def test_wonder_move_verb_invokes_llm_gateway_service():
    from orion.cognition.plan_loader import build_plan_for_verb

    plan = build_plan_for_verb("wonder_move")
    assert plan.steps and "LLMGatewayService" in plan.steps[0].services
    assert plan.steps[0].requires_gpu is True


def test_blind_registry_enforces_wonder_test2_isolation():
    from orion import blind_registry as reg

    hidden = reg.hidden_names()
    for table in ("wonder_stand", "wonder_meeting", "wonder_turn"):
        assert table in hidden and len(hidden[table]) >= 5


def test_dropped_anchor_voice_records_unreadable_receipt_and_save_meeting_rejects_missing_choice():
    from orion.curiosity.wonder_sitting import PostgresWonderStore

    store = MemoryWonderStore()
    store.voice_texts[("chat_history_log", "row-1", "prompt")] = "Changed text that no longer matches sha256."
    anchors = {
        "voices": {
            "v1": {"id": "v1", "who": "juniper", "table": "chat_history_log", "row": "row-1", "column": "prompt", "start": 1, "length": 10, "sha256": "0" * 64}
        },
        "challenges": [{"id": "c1", "for": "open", "voice": "v1", "words": "Push harder."}],
    }

    async def ask(step, prompt, turn_n=1, allow_living_it=False):
        if turn_n == 1:
            return "PICK: 1\nThinking."
        if turn_n == 2:
            return "Second turn."
        return "My page.\nREADY: no"

    sittings = WonderSittings(store=store, ask=ask, anchors=anchors, clock=lambda: T0)
    out = asyncio.run(
        sittings.sit(
            "s-anchor-drop",
            offered=[{"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "T", "day": "2026-12-20"}],
            surprise=None,
        )
    )
    assert out == "page"
    saved = store.sittings["s-anchor-drop"]
    assert saved["unreadable"]["anchor_voice"]["status"] == "sha256_mismatch"
    assert saved["unreadable"]["surprise"] == "empty"

    class _MissingChoicePool:
        async def fetchval(self, sql, *args):
            assert "RETURNING choice_id" in sql
            return None

    pg_store = PostgresWonderStore(_MissingChoicePool())
    with pytest.raises(ValueError, match="missing personality_choice"):
        asyncio.run(
            pg_store.save_meeting(
                {"stand_id": "st1", "version": 1, "sitting_id": "s1", "choice_id": "gone-choice", "orion_says": "fits"}
            )
        )
