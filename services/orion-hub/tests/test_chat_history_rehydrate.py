"""Conversation-history rehydration on websocket connect.

Regression cover for 2026-08-14: a Hub rebuild mid-conversation wiped the
in-memory per-connection ``history``, and because
``build_continuity_messages`` has no fallback, the next turns went out with
nothing but the current prompt. Orion answered a direct follow-up with "What's
on your mind?" and then surfaced an unrelated old conversation.
"""

from __future__ import annotations

import asyncio

import pytest

import inspect

import scripts.chat_history_rehydrate as rehydrate_mod
from scripts.chat_history_rehydrate import (
    blend_history_with_other_chats,
    blend_other_chats,
    fetch_other_chat_rows,
    fetch_recent_rows,
    history_is_empty,
    is_browser_session_id,
    rehydrate_history,
    rows_to_history_messages,
)


def _system() -> list[dict]:
    return [{"role": "system", "content": "you are orion"}]


def _sql_where_clause(source: str) -> str:
    """The literal SQL text inside fetch_recent_rows's ``text(...)`` call --
    isolated from the surrounding docstring/comments so a check against it
    can't be satisfied by prose alone."""
    start = source.index('SELECT prompt, response')
    end = source.index('"""', start)
    return source[start:end]


def test_fetch_recent_rows_excludes_room_claude_turns() -> None:
    """Claude's room replies are persisted with client_meta.room_claude set
    (see room_claude_relay.py's _publish_history) and role="assistant", same
    shape as a genuine Orion turn. Without this exclusion they come back
    through rehydration labeled plain "assistant" and get fed into Orion's own
    continuity context as if Orion had said them.

    No live Postgres in this test env, so this asserts the actual SQL clause
    text -- not the surrounding docstring, which would pass even with the
    clause deleted -- same level the existing 'unsolicited' exclusion would
    need if it were tested at all.
    """
    where = _sql_where_clause(inspect.getsource(fetch_recent_rows))
    assert "client_meta->>'room_claude'" in where, "the SQL must exclude room_claude-tagged rows"
    assert "= ''" in where
    assert "client_meta->>'unsolicited'" in where, "the existing outreach exclusion must still be present"


# --------------------------------------------------------------------------
# Row -> message conversion
# --------------------------------------------------------------------------


def test_prompt_and_response_become_two_messages() -> None:
    rows = [{"prompt": "hi", "response": "hey there"}]
    assert rows_to_history_messages(rows, max_turns=10) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey there"},
    ]


def test_row_created_at_becomes_ts_on_both_halves() -> None:
    """chat_history_log.created_at is naive UTC (server_default now(), DB in
    Etc/UTC). It rides along as an ISO UTC "ts" so the harness can render
    when each message was said; a row with no created_at gets no "ts"."""
    from datetime import datetime

    rows = [
        {"prompt": "night night", "response": "Night night", "created_at": datetime(2026, 10, 16, 7, 47, 38)},
        {"prompt": "untimed", "response": None},
    ]
    assert rows_to_history_messages(rows, max_turns=10) == [
        {"role": "user", "content": "night night", "ts": "2026-10-16T07:47:38+00:00"},
        {"role": "assistant", "content": "Night night", "ts": "2026-10-16T07:47:38+00:00"},
        {"role": "user", "content": "untimed"},
    ]
    sql = inspect.getsource(fetch_recent_rows)
    assert "SELECT prompt, response, created_at, correlation_id, client_meta->'carried' AS carried FROM chat_history_log" in sql
    # Which turn a line is of, for a connection that still holds the same line (merge_live_lines).
    assert [m["turn_id"] for m in rows_to_history_messages([{**rows[0], "correlation_id": "c1"}], max_turns=10)] == ["c1", "c1"]


def test_half_rows_contribute_one_message_each() -> None:
    """Hub writes prompt-only and response-only rows separately."""
    rows = [
        {"prompt": "well, that was Muse Glimmer.", "response": ""},
        {"prompt": "", "response": "It's good to hear from you."},
    ]
    assert rows_to_history_messages(rows, max_turns=10) == [
        {"role": "user", "content": "well, that was Muse Glimmer."},
        {"role": "assistant", "content": "It's good to hear from you."},
    ]


def test_order_is_preserved_oldest_first() -> None:
    rows = [
        {"prompt": "first", "response": "1"},
        {"prompt": "second", "response": "2"},
    ]
    got = [m["content"] for m in rows_to_history_messages(rows, max_turns=10)]
    assert got == ["first", "1", "second", "2"]


def test_cap_keeps_the_newest_messages() -> None:
    rows = [{"prompt": f"q{i}", "response": f"a{i}"} for i in range(10)]
    # max_turns=2 -> 4 messages -> the last two pairs.
    got = [m["content"] for m in rows_to_history_messages(rows, max_turns=2)]
    assert got == ["q8", "a8", "q9", "a9"]


def test_persisted_llm_error_is_not_replayed_as_speech() -> None:
    """A llamacpp 400 reached chat_history_log as an assistant row (2026-08-14).

    Replaying it would teach Orion it once said an HTTP error out loud.
    """
    rows = [
        {"prompt": "you there?", "response": "[Error: llamacpp failed: Client error '400 Bad Request']"},
        {"prompt": "hello", "response": "I'm here."},
    ]
    got = rows_to_history_messages(rows, max_turns=10)
    assert got == [
        {"role": "user", "content": "you there?"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "I'm here."},
    ]


def test_prose_mentioning_errors_survives() -> None:
    rows = [{"prompt": "how goes it", "response": "The codebase is throwing errors I can't map yet."}]
    got = rows_to_history_messages(rows, max_turns=10)
    assert got[-1]["content"] == "The codebase is throwing errors I can't map yet."


def test_blank_rows_contribute_nothing() -> None:
    assert rows_to_history_messages([{"prompt": "  ", "response": None}], max_turns=10) == []


def test_clock_instruction_is_not_replayed_as_her_words() -> None:
    rows = [{
        "prompt": "Quiet at the car. Say one short thing.",
        "response": "What do you want to look at next?",
        "turn_origin": "car_clock",
    }]
    got = rows_to_history_messages(rows, max_turns=10)
    assert [m["role"] for m in got] == ["assistant"]
    assert "Quiet at the car" not in got[0]["content"]


# --------------------------------------------------------------------------
# Emptiness detection
# --------------------------------------------------------------------------


def test_system_only_history_counts_as_empty() -> None:
    assert history_is_empty(_system()) is True


def test_history_with_a_real_turn_is_not_empty() -> None:
    assert history_is_empty(_system() + [{"role": "user", "content": "hi"}]) is False


def test_completely_empty_list_is_empty() -> None:
    assert history_is_empty([]) is True


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _patch_rows(monkeypatch, rows) -> dict:
    seen: dict = {}

    def fake_fetch(session_id, *, max_turns, max_age_hours):
        seen.update(session_id=session_id, max_turns=max_turns, max_age_hours=max_age_hours)
        return rows

    # Patch the module OBJECT, not a dotted string. tests/conftest.py drops
    # every `scripts.*` entry from sys.modules before each test, so a string
    # target re-imports a fresh module and patches a copy that the already-bound
    # rehydrate_history never looks at.
    monkeypatch.setattr(rehydrate_mod, "fetch_recent_rows", fake_fetch)
    return seen


def test_restores_conversation_after_a_restart(monkeypatch) -> None:
    """The actual failure: reconnect with a system-only history."""
    history = _system()
    _patch_rows(monkeypatch, [{"prompt": "tell me about Muse", "response": "It's a 30B distill."}])

    restored = asyncio.run(
        rehydrate_history(history, session_id="orion_journal", max_turns=12, max_age_hours=48.0)
    )

    assert restored == 2
    assert history[0]["role"] == "system"  # priming preserved at index 0
    assert history[1] == {"role": "user", "content": "tell me about Muse"}
    assert history[2] == {"role": "assistant", "content": "It's a 30B distill."}


def test_mutates_in_place_not_by_rebinding(monkeypatch) -> None:
    """The ws loop holds this exact list for the connection's lifetime."""
    history = _system()
    original_id = id(history)
    _patch_rows(monkeypatch, [{"prompt": "q", "response": "a"}])

    asyncio.run(rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0))

    assert id(history) == original_id
    assert len(history) == 3


def test_never_stomps_a_live_conversation(monkeypatch) -> None:
    history = _system() + [{"role": "user", "content": "already talking"}]
    _patch_rows(monkeypatch, [{"prompt": "old", "response": "older"}])

    restored = asyncio.run(
        rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0)
    )

    assert restored == 0
    assert history == _system() + [{"role": "user", "content": "already talking"}]


def test_disabled_flag_restores_nothing(monkeypatch) -> None:
    history = _system()
    _patch_rows(monkeypatch, [{"prompt": "q", "response": "a"}])

    restored = asyncio.run(
        rehydrate_history(
            history, session_id="s", max_turns=12, max_age_hours=48.0, enabled=False
        )
    )

    assert restored == 0
    assert history == _system()


@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_missing_session_id_restores_nothing(monkeypatch, session_id) -> None:
    history = _system()
    _patch_rows(monkeypatch, [{"prompt": "q", "response": "a"}])

    restored = asyncio.run(
        rehydrate_history(history, session_id=session_id, max_turns=12, max_age_hours=48.0)
    )

    assert restored == 0
    assert history == _system()


def test_db_failure_degrades_to_cold_start(monkeypatch) -> None:
    """A rehydrate failure must never break the connection."""
    history = _system()

    def boom(session_id, *, max_turns, max_age_hours):
        raise RuntimeError("postgres down")

    monkeypatch.setattr(rehydrate_mod, "fetch_recent_rows", boom)

    restored = asyncio.run(
        rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0)
    )

    assert restored == 0
    assert history == _system()


def test_no_rows_leaves_history_untouched(monkeypatch) -> None:
    history = _system()
    _patch_rows(monkeypatch, [])

    assert asyncio.run(
        rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0)
    ) == 0
    assert history == _system()


def test_settings_are_passed_through_to_the_query(monkeypatch) -> None:
    history = _system()
    seen = _patch_rows(monkeypatch, [{"prompt": "q", "response": "a"}])

    asyncio.run(
        rehydrate_history(history, session_id="orion_journal", max_turns=7, max_age_hours=6.0)
    )

    assert seen == {"session_id": "orion_journal", "max_turns": 7, "max_age_hours": 6.0}


def test_history_without_system_message_still_restores(monkeypatch) -> None:
    history: list[dict] = []
    _patch_rows(monkeypatch, [{"prompt": "q", "response": "a"}])

    asyncio.run(rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0))

    assert history == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]


def test_restored_history_feeds_continuity_messages(monkeypatch) -> None:
    """End-to-end with the real consumer -- the thing that was actually broken.

    Note what the cold path really does: a system-only history is NOT empty as
    far as build_continuity_messages is concerned (it accepts role="system"),
    so it never reaches its latest_user_prompt fallback and the turn goes out
    carrying the priming message and nothing else -- not even the user's own
    words. That is worse than the docstring-level reading of the code suggests,
    and it is why history_is_empty() ignores system rows.
    """
    from scripts.cortex_request_builder import build_continuity_messages

    history = _system()
    cold = build_continuity_messages(
        history=history, latest_user_prompt="just checking in after our deep convo", turns=12
    )
    assert [m["role"] for m in cold] == ["system"]
    assert not any("Muse" in m["content"] for m in cold)

    _patch_rows(
        monkeypatch,
        [{"prompt": "tell me about Muse Glimmer", "response": "A 30B distill of Muse Spark."}],
    )
    asyncio.run(rehydrate_history(history, session_id="s", max_turns=12, max_age_hours=48.0))

    warm = build_continuity_messages(
        history=history, latest_user_prompt="just checking in after our deep convo", turns=12
    )
    contents = [m["content"] for m in warm]
    assert "tell me about Muse Glimmer" in contents
    assert "A 30B distill of Muse Spark." in contents


def test_unified_turn_call_sites_keep_message_times() -> None:
    """Source pins for the two Hub wiring points the unit tests cannot drive:
    the websocket handler and the HTTP orion-mode route must ask
    build_continuity_messages to keep "ts", and the websocket user append must
    stamp one. Without these the RECENT CONVERSATION block silently loses its
    times (live 2026-10-16 incident) while every other test stays green."""
    import re
    from pathlib import Path

    scripts_dir = Path(rehydrate_mod.__file__).resolve().parent
    ws = (scripts_dir / "websocket_handler.py").read_text()
    lane = ws[ws.index("async def _run_lane(") :]
    unified = lane[: lane.index("with_biometrics=_with_biometrics", lane.index("run_unified_turn("))]
    assert "keep_timestamps=True" in unified
    assert re.search(r'"role": "user",\s*"content": transcript,\s*"ts": datetime\.now\(timezone\.utc\)', ws)

    api = (scripts_dir / "api_routes.py").read_text()
    route = api[api.index("continuity_messages = build_continuity_messages(") : api.index("frames = await execute_unified_turn(")]
    assert "keep_timestamps=True" in route


# --------------------------------------------------------------------------
# Cross-chat blend (docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md)
# Fixture rows only: no live database, no model.
# --------------------------------------------------------------------------

LAPTOP = "9c91d646-cbd0-4977-8cdd-d2c82045c7f9"
PHONE = "79d91d83-935f-4c50-a2d4-28c0cf5e3ce6"
THIRD = "11111111-2222-3333-4444-555555555555"


def _row(session_id, prompt, response, created_at):
    return {
        "session_id": session_id,
        "prompt": prompt,
        "response": response,
        "created_at": created_at,
    }


def _patch_other_rows(monkeypatch, rows, *, apply_limit: bool = False) -> dict:
    """Stub the other-session read.

    ``apply_limit`` makes the stub honour ``row_limit`` the way the statement's
    ``ORDER BY created_at DESC LIMIT :lim`` does — newest N of everything it was
    asked for — so a cap test fails if the limit stops being passed through.
    """
    seen: dict = {}

    def fake_fetch(session_id, *, row_limit, max_age_hours, statement_timeout_ms=3000):
        seen.update(
            session_id=session_id,
            row_limit=row_limit,
            max_age_hours=max_age_hours,
            statement_timeout_ms=statement_timeout_ms,
        )
        if apply_limit:
            newest = sorted(rows, key=lambda r: str(r.get("created_at") or ""), reverse=True)
            kept_rows = newest[: int(row_limit)]
            seen["returned_rows"] = kept_rows
            return kept_rows
        return rows

    monkeypatch.setattr(rehydrate_mod, "fetch_other_chat_rows", fake_fetch)
    return seen


def test_blend_flag_off_keeps_the_one_browser_window(monkeypatch) -> None:
    """Acceptance 1. Off means today's behavior exactly: the other browser's
    thread never enters this tab's turn, and nothing is read at all."""
    calls = _patch_other_rows(
        monkeypatch,
        [_row(PHONE, "the new router is up", "good, faster mesh", "2026-12-13T10:10:00+00:00")],
    )
    history = [
        {"role": "system", "content": "you are orion"},
        {"role": "user", "content": "the comma thread", "ts": "2026-12-12T01:00:00+00:00"},
    ]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=False
        )
    )
    assert out == history
    assert not calls, "flag off must skip the other-session read entirely"


def test_blend_flag_on_merges_both_threads_in_time_order(monkeypatch) -> None:
    """Acceptance 2. Both threads fit: order is time order, the other chat's
    line comes after the comma, its lines (her line AND Orion's reply on that
    row) say other chat, this tab's lines do not."""
    _patch_other_rows(
        monkeypatch,
        [_row(PHONE, "the new router is up", "good, faster mesh", "2026-12-12T10:10:00+00:00")],
    )
    history = [
        {"role": "user", "content": "the comma is a tell", "ts": "2026-12-12T01:00:00+00:00"},
        {"role": "assistant", "content": "noted", "ts": "2026-12-12T01:00:30+00:00"},
        {"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"},
    ]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert [m["content"] for m in out] == [
        "the comma is a tell",
        "noted",
        "the new router is up",
        "good, faster mesh",
        "hia",
    ]
    marked = {m["content"]: bool(m.get("other_chat")) for m in out}
    assert marked["the new router is up"] and marked["good, faster mesh"]
    assert not marked["the comma is a tell"] and not marked["hia"]


def test_blend_read_cap_is_newest_across_sessions_not_per_session(monkeypatch) -> None:
    """Acceptance 15. One query returns the newest 2 * max_turns rows across
    the other uuids; a phone line older than 24 newer rows from another uuid
    never reaches the blend. That is the read cap, not the stance cap of 8.

    The fake applies ``row_limit`` the way the statement's LIMIT does (newest
    N of everything it was asked for), so a patch that stops passing the cap
    or passes it per-session fails here: the old phone line would survive.
    """
    seen = _patch_other_rows(
        monkeypatch,
        # 25 rows total: one old phone line plus 24 newer ones from a third
        # uuid. A LIMIT of 24 drops the oldest, which is the phone line.
        [
            _row(PHONE, "old phone line", "", "2026-12-12T11:59:00+00:00"),
            *[
                _row(THIRD, f"newer line {i}", "", f"2026-12-12T12:{i:02d}:00+00:00")
                for i in range(24)
            ],
        ],
        apply_limit=True,
    )
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert seen["row_limit"] == 24, "the read must be capped at 2 * HUB_CONTEXT_TURNS rows"
    # The read half: one bounded statement, and the row older than the cap is
    # gone before the blend ever sees it.
    returned = seen["returned_rows"]
    assert len(returned) == 24, "one query returns at most 2 * HUB_CONTEXT_TURNS rows"
    assert "old phone line" not in [r["prompt"] for r in returned], (
        "a row older than the cap must be dropped by the read, not by the blend"
    )
    # The blend half: it never reintroduces the dropped row.
    contents = [m["content"] for m in out]
    assert "old phone line" not in contents
    assert contents[-1] == "hia", "her current message stays last"


def test_blend_keeps_own_history_object_untouched(monkeypatch) -> None:
    """Acceptance 7. The blend is a copy for that turn. The connection's
    history list must survive byte-identical: it is what trim shortens, what
    append_live_assistant_reply extends, and what publish_chat_turn writes
    under this session id."""
    _patch_other_rows(
        monkeypatch, [_row(PHONE, "orchard", "resting", "2026-12-13T10:10:00+00:00")]
    )
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    before = [dict(m) for m in history]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert history == before, "the tab's list must not gain the phone lines"
    assert out is not history
    assert any(m.get("other_chat") for m in out)


def test_blend_on_a_full_tab_list_still_adds_the_phone(monkeypatch) -> None:
    """Acceptance 4. The open-tab case: the list is already restored and has
    live turns in it. A blend wired only into empty-list restore or only into
    thin HTTP history fails here."""
    _patch_other_rows(
        monkeypatch, [_row(PHONE, "the new router is up", "I'm here", "2026-12-13T10:10:00+00:00")]
    )
    history = [
        {"role": "system", "content": "you are orion"},
        *[
            {"role": "user", "content": f"laptop {i}", "ts": f"2026-12-12T14:{i:02d}:00+00:00"}
            for i in range(5)
        ],
    ]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert any(m.get("other_chat") for m in out)


def test_blend_pins_the_system_line_first_and_her_message_last(monkeypatch) -> None:
    """The websocket list starts with the untimed system priming line, and her
    just-sent message is timed. Sorting on timestamps alone moves the system
    line to the end, and turn_orchestrator only strips her message out of the
    recent-conversation block when it is the LAST item — so a sorted-away
    system line makes her message render twice and ends the block on the
    personality summary. Pinned head, current message still last."""
    _patch_other_rows(
        monkeypatch,
        [_row(PHONE, "the new router is up", "good, faster mesh", "2026-12-13T09:00:00+00:00")]
    )
    history = [
        {"role": "system", "content": "you are orion"},
        {"role": "user", "content": "the comma thread", "ts": "2026-12-12T01:00:00+00:00"},
        {"role": "assistant", "content": "noted", "ts": "2026-12-12T01:00:30+00:00"},
        # Hub stamps her message with the time it received it, so it is the
        # newest line in the window.
        {"role": "user", "content": "hia", "ts": "2026-12-13T10:30:00+00:00"},
    ]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert out[0] == {"role": "system", "content": "you are orion"}, (
        "the priming line must stay at index 0, as trim_history_window keeps it"
    )
    assert out[-1]["content"] == "hia", (
        "her current message must stay last: turn_orchestrator drops it from "
        "the recent-conversation block only when it is the last item"
    )
    assert [m["content"] for m in out[1:]] == [
        "the comma thread",
        "noted",
        "the new router is up",
        "good, faster mesh",
        "hia",
    ], "chat lines stay in time order under the pinned head"


def test_blend_keeps_an_untimed_current_line_last_under_a_pinned_head(monkeypatch) -> None:
    """The HTTP fallback posts her message with no ts. It still has to land
    last, after the timed lines, while the system line stays first."""
    _patch_other_rows(
        monkeypatch, [_row(PHONE, "the new router is up", "good, faster mesh", "2026-12-13T10:10:00+00:00")]
    )
    history = [
        {"role": "system", "content": "you are orion"},
        {"role": "user", "content": "the comma thread", "ts": "2026-12-12T01:00:00+00:00"},
        {"role": "user", "content": "hia"},
    ]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "hia"
    assert not out[-1].get("other_chat")


def test_blend_read_failure_keeps_the_tab_lines(monkeypatch) -> None:
    """Acceptance 5. A raising read (or a statement timeout surfacing as an
    exception) leaves the tab's own lines and never raises into the turn."""

    def boom(session_id, *, row_limit, max_age_hours, statement_timeout_ms=3000):
        raise RuntimeError("statement timeout")

    monkeypatch.setattr(rehydrate_mod, "fetch_other_chat_rows", boom)
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert out == history


def test_blend_malformed_row_costs_the_blend_not_the_turn(monkeypatch) -> None:
    """Acceptance 5, the other half. The fetch succeeded and a row is corrupt,
    so the failure lands in the merge (str(), the sort, the cap), not in the
    read. The docstring promises the turn never pays for a blend failure, so
    the merge has to be wrapped too — this leaves the tab's own lines."""

    class BadPrompt(str):
        def __str__(self) -> str:  # a column value that cannot be stringified
            raise ValueError("corrupt prompt")

    _patch_other_rows(
        monkeypatch, [_row(PHONE, BadPrompt("x"), "fine", "2026-12-13T10:10:00+00:00")]
    )
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert out == history, "a corrupt row must cost the blend, not the turn"


def test_blend_enabled_but_empty_logs_that_the_read_ran(monkeypatch, caplog) -> None:
    """Once the flag is on, "read ran, found nothing" has to be tellable apart
    from "never ran": POSTGRES_URI unset and an empty result both return []
    with no rows, so that case logs one line with the correlation id."""
    _patch_other_rows(monkeypatch, [])
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    with caplog.at_level("INFO", logger="orion-hub.history_rehydrate"):
        out = asyncio.run(
            blend_history_with_other_chats(
                history,
                session_id=LAPTOP,
                max_turns=12,
                max_age_hours=48.0,
                enabled=True,
                correlation_id="corr-empty-1",
            )
        )
    assert out == history
    logged = [r.getMessage() for r in caplog.records]
    assert any("history_blend_no_rows" in m and "corr-empty-1" in m for m in logged), logged


def test_blend_skips_a_non_uuid_session_even_if_the_read_returns_it(monkeypatch) -> None:
    """The shape allowlist is the contract, not a name list. The SQL filters on
    it and the blend re-checks it, so a named session (orion_outreach, a
    consult id) cannot ride in if the query filter changes."""
    _patch_other_rows(
        monkeypatch,
        [
            _row("orion_outreach", "endogenous outreach line", "", "2026-12-13T10:10:00+00:00"),
            _row("consult-42", "a consult line", "", "2026-12-13T10:11:00+00:00"),
            _row(PHONE, "the new router is up", "", "2026-12-13T10:12:00+00:00"),
        ],
    )
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    contents = [m["content"] for m in out if m.get("other_chat")]
    assert contents == ["the new router is up"], (
        "only uuid-shaped sessions blend; named sessions stay out"
    )


def test_blend_does_not_run_when_the_asker_is_not_a_browser(monkeypatch, caplog) -> None:
    """A turn under a named session must not read her browser lines. The
    allowlist filters rows and also who may ask: orion_journal, outreach,
    consult, and a guest page would otherwise receive the laptop and phone."""
    seen = _patch_other_rows(
        monkeypatch, [_row(PHONE, "the new router is up", "", "2026-12-13T10:12:00+00:00")]
    )
    history = [{"role": "user", "content": "journal line", "ts": "2026-12-13T11:00:00+00:00"}]
    with caplog.at_level("INFO", logger="orion-hub.history_rehydrate"):
        out = asyncio.run(
            blend_history_with_other_chats(
                history,
                session_id="orion_journal",
                max_turns=12,
                max_age_hours=48.0,
                enabled=True,
                correlation_id="corr-named-1",
            )
        )
    assert out == history
    assert not seen, "a named session must not open the other-chat read"
    logged = [r.getMessage() for r in caplog.records]
    assert any(
        "history_blend_skipped" in m and "not_browser_uuid" in m and "corr-named-1" in m
        for m in logged
    ), logged


def test_blend_never_re_adds_this_session_rows(monkeypatch) -> None:
    """Acceptance 8. A stored row for THIS session id with the same text and a
    different created_at is not added. The read excludes this session rather
    than matching time plus text, because the tab's clocks and created_at do
    not share a clock."""
    _patch_other_rows(
        monkeypatch, [_row(LAPTOP, "hia", "", "2026-12-13T01:24:55+00:00")]
    )
    history = [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}]
    out = asyncio.run(
        blend_history_with_other_chats(
            history, session_id=LAPTOP, max_turns=12, max_age_hours=48.0, enabled=True
        )
    )
    assert [m["content"] for m in out] == ["hia"]


def test_blend_sorts_by_instant_and_keeps_untimed_last() -> None:
    """Acceptance 10. Z and +00:00 of one instant sort together, not as
    strings; an untimed line stays after every timed line (the Hub page's HTTP
    fallback posts the current message with no timestamp)."""
    rows = [
        _row(PHONE, "timed zulu", "", "2026-12-13T10:00:00Z"),
        _row(PHONE, "timed offset", "", "2026-12-13T09:00:00+00:00"),
    ]
    history = [{"role": "user", "content": "current line"}]
    out = blend_other_chats(history, rows, session_id=LAPTOP, max_turns=12)
    assert [m["content"] for m in out] == ["timed offset", "timed zulu", "current line"]


def test_blend_hub_cap_keeps_the_newest() -> None:
    """Acceptance 3's blend-side half: after the unpack the merged list keeps
    the newest 2 * max_turns messages; the harness cap of 8 cuts further."""
    rows = [_row(PHONE, f"phone {i}", "", f"2026-12-13T10:{i:02d}:00+00:00") for i in range(6)]
    history = [{"role": "user", "content": "old laptop line", "ts": "2026-12-12T01:00:00+00:00"}]
    out = blend_other_chats(history, rows, session_id=LAPTOP, max_turns=3)
    assert len(out) == 6, "the Hub cap of 2 * max_turns messages holds on the blended list"
    assert "old laptop line" not in [m["content"] for m in out]
    assert out[0]["content"] == "phone 0", "the oldest line is what the cap drops"
    assert all(m.get("other_chat") for m in out)


def test_is_browser_session_id_allowlists_shape_not_names() -> None:
    """Acceptance 6, the allowlist half. A denylist of names misses the next
    named session; a uuid shape cannot. orion_journal is inside only when it
    is the tab she is typing in, which the read handles by excluding this
    session id rather than by name."""
    assert is_browser_session_id(PHONE)
    assert is_browser_session_id("0F9E1D2B-3C4D-5E6F-7A8B-9C0D1E2F3A4B")
    for named in (
        "orion_outreach",
        "consult-7",
        "retro-guest-page-abc",
        "orion_journal",
        "",
        None,
        "not-a-uuid",
    ):
        assert not is_browser_session_id(named), f"{named} must stay out of the blend"


def test_fetch_other_chat_rows_sql_shape() -> None:
    """Acceptance 6 and 13, at the SQL level (no live Postgres here, same
    level as the existing room_claude check): one statement, the uuid-shape
    allowlist, this session excluded, the existing row exclusions kept, no
    source filter, a row limit, and a timeout on the connection."""
    where = _sql_where_clause(inspect.getsource(fetch_other_chat_rows))
    assert "session_id <> :sid", "this tab's rows must not be re-added"
    assert "session_id ~ :uuid_pattern", "browser uuid shape only"
    assert "client_meta->>'unsolicited'" in where and "client_meta->>'room_claude'" in where
    assert "source" not in where, "a source filter would hide the 394 null-source rows"
    assert "LIMIT :lim" in where
    src = inspect.getsource(fetch_other_chat_rows)
    assert "SET LOCAL statement_timeout" in src, "the query must be bounded"
    assert "module_engine" in src, "one cached pool, never one engine per turn"


def test_blend_wired_on_both_paths_after_restore() -> None:
    """Acceptance 4 and 14 at the call sites the unit tests cannot drive: the
    websocket handler blends on every turn from the live list, and the HTTP
    route blends after the thin restore, not inside it."""
    import re
    from pathlib import Path

    scripts_dir = Path(rehydrate_mod.__file__).resolve().parent

    ws = (scripts_dir / "websocket_handler.py").read_text()
    assert "turn_history = await blend_history_with_other_chats(" in ws
    lane = ws[ws.index("async def _run_lane(") :]
    unified = lane[: lane.index("with_biometrics=_with_biometrics", lane.index("run_unified_turn("))]
    assert "history=turn_history" in unified, "the unified lane must read the blended copy"

    api = (scripts_dir / "api_routes.py").read_text()
    # Slice from the HTTP unified branch's thin restore through the turn: the
    # blend must appear inside it, and after the restore. Anchoring on
    # build_continuity_messages would start the slice after the blend call.
    start = api.index("_augment_thin_history_from_persisted(\n            session_id=session_id")
    route = api[start : api.index("frames = await execute_unified_turn(", start)]
    assert "blend_history_with_other_chats" in route
    assert route.index("_augment_thin_history_from_persisted") < route.index(
        "blend_history_with_other_chats"
    ), "the blend runs after the thin restore, so an already-restored page turn still blends"


def test_legacy_path_messages_stay_llmmessage_buildable() -> None:
    """Acceptance 9. The legacy chat path calls build_continuity_messages with
    keep_timestamps=False and feeds CortexChatRequest.messages, a
    list[LLMMessage] with extra=forbid and only role+content. A blended
    history must lose the other_chat key there or every such request is
    rejected outright."""
    from scripts.cortex_request_builder import build_continuity_messages

    blended = blend_other_chats(
        [{"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"}],
        [_row(PHONE, "orchard", "resting", "2026-12-12T10:10:00+00:00")],
        session_id=LAPTOP,
        max_turns=12,
    )
    legacy = build_continuity_messages(
        history=blended, latest_user_prompt="hia", turns=12
    )
    assert all("other_chat" not in m for m in legacy)
    from orion.core.bus.bus_schemas import LLMMessage

    for m in legacy:
        LLMMessage(**m)  # raises ValidationError if the key leaked through
