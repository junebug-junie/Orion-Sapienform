"""No behavior change across the loop-library extraction (docs/superpowers/specs/2026-11-04-curiosity-replica-design.md
section 10): recorded tick sequences give the same publishes, bids, model calls, saved state and log lines, and the
live persisted state captured from Redis on 2026-11-04 still loads and saves back byte for byte."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from app.prime_loop import STATE_KEY
from orion.prime.state import PRIME_CONCERNS_KEY, PrimeStateV1
from test_prime_loop import Bus, runtime

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "prime_replay_golden.json"
LIVE_STATE = HERE / "fixtures" / "prime_state_live_2026-11-04.json"


def test_recorded_tick_sequences_replay_identically():
    """The scenarios run in a fresh interpreter (ids come from a counter there, see the script).

    Re-recorded once since the extraction (2026-11-04, curiosity replica patch 3): Prime now publishes its
    concerns view after every state save. The ONLY difference from the pre-extraction golden was one
    ``save orion:prime:concerns`` timeline line after each ``save orion:prime:state`` (59 in all); every act,
    bid, model call, saved state and log line was unchanged (checked by diffing the two recordings).
    Re-recorded again 2026-11-04 (energy money section): the ONLY change is the new "ENERGY MONEY:" section in
    each model call's user prompt (an unavailable gap here, since the fake has no /physiology/report); with that
    section stripped, all 12 changed parts were identical to the previous golden.

    Re-recorded again for curiosity replica patch 4 (organs answer Prime): the recording made on the pre-patch
    tree equalled the golden; the new recording differs from it ONLY by two added scenarios recorded last
    (``organ_challenge_in_frame``, ``organ_refusal_settles_question``). Every older scenario is byte-identical:
    with the replica's answering switch absent (as in all of them) Prime reads no view section and shows none.
    Re-recorded after merging main's energy money section: against main's golden every part of every older
    scenario is identical; the only difference is the two organ scenarios (which show both sections).
    Re-recorded 2026-11-12 (living Prime Part 2, turn hand-back): with the new CONCERN_BASIS text mapped back
    to the old one and ``last_thought_id`` removed from saved states, every part of every scenario equals the
    previous golden (checked by script; 9 basis and 10 last_thought_id occurrences were the whole diff).
    Re-recorded 2026-11-13 (personality rev 4, Prime's choice point): with the system prompt's new step 4 and
    "pick" key mapped back to the old text and the new ``choice=<outcome>`` field removed from prime_thought log
    lines, every part of every scenario equals the previous golden (checked by script). No scenario holds two
    concerns with a pick, so none publishes a choice (11 no_concerns, 4 no_pick).
    Re-recorded 2026-11-13 (promise concerns: quote in the frame, 72 h TTL, how a promise gets kept): with the
    CONCERN_BASIS fade words, the system prompt's fade sentence and new promise line, and the track record's fade
    words mapped back to the old text, every part of every scenario equals the previous golden (checked by script;
    22 parts changed, 0 after mapping). No scenario holds a promise concern.
    Re-recorded 2026-11-16 (integration patch 3, Prime reads Orion's now): with each frame's CURIOSITY section masked
    (the dashboard's runs left the frame; only whether a focus waits is shown), the new ``prime_now_unread
    reason=off`` log lines removed (the fake has no /temporal-self/now: a 404, so no section) and ``now_use=none``
    removed from prime_thought log lines, every part of every scenario equals the previous golden (checked by
    script; 29 parts changed, 0 after mapping). No id moved: the now's shown_id is drawn by durable-runs. Then one
    scenario was added, recorded last (``now_section_and_one_cite``: a now page, one shown cite and one not shown,
    and the use POST); every older scenario is byte-identical to the recording before it.
    Re-recorded 2026-11-16 (integration patch 5, Prime hunger; the quiet floor deleted): with every "quiet: nothing
    has woken me for N hours" change removed from the old golden's frames and close notes, the ``woke:`` prefix
    re-cut at its 160-character cap, and ``need=-`` removed from prime_thought log lines, every part of every
    scenario equals the previous golden (checked by script; 13 parts changed, 0 after mapping). No scenario turns
    hunger on (the flag is absent from the fake settings), and none woke on the floor alone.
    Re-recorded 2026-11-17 (#3609, a concern's event is reached by concern_id): with the system prompt's new
    two-line rule about a concern's own event removed, every part of every scenario equals the previous golden
    (checked by script; 15 parts changed, 0 after mapping).
    Then re-recorded 2026-11-17 (concern evidence clock, #3574): with the track record's and CONCERN_BASIS's fade words
    ("nothing renewed it for ...") mapped back to "not kept for ...", every part of every scenario equals the
    previous golden (checked by script; 8 parts changed, 0 after mapping). No scenario turns the clock on (the flag
    is absent from the fake settings), so a keep still renews in every scenario.
    Re-recorded 2026-11-24 (#3425, Prime's experience cites in the reply template): with the template's new top-level
    "refs" line and the reworded cite paragraph mapped back, every part of every scenario equals the previous golden
    (checked by script; 1 part changed, 0 after mapping: now_section_and_one_cite.llm_calls, the only scenario that
    shows a now).
    Re-recorded again 2026-11-24 (#3425 follow-up: the experience refs line moved before "move", so the template keeps
    its own closing): same check, same result (1 part changed, 0 after mapping).
    Re-recorded 2026-11-24 (reveries that ask, #3814): the now section's example list says "questions your reveries
    left" instead of "reveries"; with that mapped back, every part of every scenario equals the previous golden
    (checked by script; 1 part changed, 0 after mapping: now_section_and_one_cite.llm_calls).
    Re-recorded 2026-11-24 (#3425: a dropped cite's id is named early in the act note): with " | 1 cite(s) not shown:
    gpu_wait:not-shown" removed, every part equals the previous golden (checked by script; 2 parts changed,
    now_section_and_one_cite.logs and .published, 0 after mapping).
    Re-recorded 2026-11-24 (game company patch 4: hub.retro_watch and hub.retro_commentary declare slow and quicken):
    with the two new "ORGANS YOU CAN SIGNAL" lines removed, every part of every scenario equals the previous golden
    (checked by script; 1 part changed, 0 after mapping: regulate_and_settle.llm_calls, the only scenario that shows
    the receptors). No scenario turns the sitting wake on (the flag is absent from the fake settings).
    Re-recorded 2026-11-24 (#3783, Prime sends what it holds to the now): with the ``&held=...`` query keys removed
    from the now URLs in log lines, and the now section's header and the experience prompt's order words ("what is
    about your concerns first ...") mapped back to "highest salience first", every part of every scenario equals
    the previous golden (checked by script; 5 parts changed, 0 after mapping). No scenario's now item carries
    held_refs, so no line is marked.
    Re-recorded 2026-11-25 (choice-as-EFE Step 2a, the attention schema line): one scenario added, recorded last
    (``attention_schema_fresh_then_stale``: a fresh row shows YOUR ATTENTION SCHEMA's line, a row past 10 min shows
    absent). Every older scenario is byte-identical to the previous golden (checked by script: 0 parts changed). No
    older scenario turns the line on (the flag is absent from the fake settings).
    Re-recorded 2026-12-15 (#5155, one read of the now in ten comes in random order): with ", then one per organ before
    any organ's second" removed from the now section's header, every part of every scenario equals the previous golden
    (checked by script; 1 part changed, 0 after mapping: now_section_and_one_cite.llm_calls).
    Re-recorded 2026-12-16 (#5156, why a thought woke is stored as data): with the close notes' last part
    (``wake_data:``) removed and each waiting change record mapped back to its sentence, every part of every scenario
    equals the previous golden (checked by script; only notes and 9 saved states changed).
    Re-recorded 2026-12-18 (issue #5273, the choosing clock): the only change is a
    ``save orion:prime:project_choice`` timeline line each time a tick opens project concerns
    (44 lines across the 21 scenarios). Acts, bids, model calls, saved state and log lines
    are unchanged.
    Re-recorded 2026-12-20 (issue #5158, Stage D agenda wake visibility and prompt contract):
    with step 3's active move list and "One kind of move you have:" mapped back to the old text,
    every part of every scenario equals the previous golden (checked by script; 1 part changed,
    0 after mapping: regulate_and_settle.llm_calls).
    Re-recorded 2026-12-23 (Prime has 7 slots): with "at most 7 concerns" mapped back to 3 and the close notes'
    "held=<n> waiting=<m>" part removed, every part of every scenario equals the previous golden (checked by script;
    40 parts changed, 0 after mapping).
    Re-recorded 2026-12-29 (Prime hears that an organ stopped): with the new log line "prime_organ_outage_unread err=HTTPError: HTTP Error 404"
    removed (the fake has no /chat-threads/outage), every part of every scenario equals the previous golden (checked by script; 21 log lists
    changed, 0 after mapping). Acts, bids, model calls and saved states are unchanged."""
    proc = subprocess.run([sys.executable, "-W", "ignore", str(HERE / "prime_replay_scenarios.py")],
                          capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got, want = json.loads(proc.stdout), json.loads(GOLDEN.read_text())
    assert sorted(got) == sorted(want)
    for name in want:
        for part in want[name]:
            assert got[name][part] == want[name][part], f"{name}.{part} changed"


def test_golden_replay_system_prompts_match_exact_prompt_contract():
    """Enforce the prompt back-mapping check as a test (PR #5548 Q8), not just a docstring comment:
    every recorded system_prompt in the golden fixture must come from system_prompt(...) with the
    scenario's exact flags, and mapping the extra-moves header back on regulate_and_settle yields
    SYSTEM_PROMPT + REGULATE_PROMPT with zero other differences."""
    from orion.prime.thought import REGULATE_PROMPT, SYSTEM_PROMPT, system_prompt

    want = json.loads(GOLDEN.read_text())
    expected_prompts = {
        "regulate_and_settle": system_prompt({"curiosity": ("slow", "quicken")}),
        "now_section_and_one_cite": system_prompt(None, experiences=True),
        "organ_challenge_in_frame": system_prompt(None, organ_replies=True),
        "organ_refusal_settles_question": system_prompt(None, organ_replies=True),
    }
    for name, scenario in want.items():
        expected = expected_prompts.get(name, SYSTEM_PROMPT)
        for idx, call in enumerate(scenario.get("llm_calls") or []):
            sp = call["system_prompt"]
            assert sp == expected, f"{name}.llm_calls[{idx}].system_prompt drifted from prompt contract"
            if name == "regulate_and_settle":
                mapped_back = (
                    sp.replace("3. choose at most one move (curiosity_focus, regulate), or none;",
                               "3. choose at most one move, or none;", 1)
                      .replace("One kind of move you have:", "The one move you have today:", 1)
                )
                assert mapped_back == SYSTEM_PROMPT + REGULATE_PROMPT
            else:
                assert "One kind of move you have:" not in sp
                assert "The one move you have today:" in sp


def test_the_live_persisted_state_loads_and_saves_back_unchanged():
    raw = LIVE_STATE.read_text().strip()
    bus = Bus()
    bus.redis.kv[STATE_KEY] = raw.encode()
    rt = runtime(answer=None, bus=bus)
    asyncio.run(rt.load())
    assert rt.state.thoughts_total == 200 and len(rt.state.concern_record) == 20
    assert rt.state.open_nominations and rt.state.concerns
    asyncio.run(rt.save())
    assert bus.redis.kv[STATE_KEY] == raw
    assert STATE_KEY == "orion:prime:state"
    assert PrimeStateV1.model_validate_json(raw).model_dump_json() == raw


def test_a_second_instance_beside_prime_keeps_its_own_key_family_and_actor():
    """Two instances on one bus and one Redis (as they will run in orion-mind): neither touches the other."""
    from orion.mindloop.tests.echo_instance import ECHO_KEY, EchoStateV1, echo_runtime
    from orion.prime.readings import PRIME_READINGS_KEY
    from test_prime_loop import MOVE

    bus = Bus()
    prime = runtime(answer=MOVE, bus=bus)
    echo = echo_runtime([({"echo": "hi"}, None, {})], bus=bus, turns=prime.turns)
    asyncio.run(prime.tick())
    prime_saved = bus.redis.kv[STATE_KEY]
    asyncio.run(echo.tick())
    # Prime's other keys: the published concerns view, each thought's words for the daily letter,
    # and the choosing clock (its own key, not a field of the saved state). Echo does not write it.
    from orion.prime.project_choice import CHOICE_KEY
    assert set(bus.redis.kv) == {STATE_KEY, ECHO_KEY, PRIME_CONCERNS_KEY, PRIME_READINGS_KEY, CHOICE_KEY}
    assert bus.redis.kv[STATE_KEY] == prime_saved
    assert EchoStateV1.model_validate_json(bus.redis.kv[ECHO_KEY]).answers == ["hi"]
    assert [w.family for w in prime.bids] == ["prime"] and [w.family for w in echo.bids] == ["test.echo"]
    actors = [a["actor"] for _, a in bus.acts()]
    assert set(actors) == {"prime", "echo"} and actors[-2:] == ["echo", "echo"]
    assert prime.state is not echo.state and prime.gate is not echo.gate
