"""Issue #4792: a continuity block of lived memories alone still carries the stamp.

Live evidence (2026-12-09): 14 harness_turn_trace rows since 2026-12-08 22:30Z carried
recall_debug.continuity_authorship_missing (consult_orion_turn:t3/t5, session_roundup:*,
pr_field_note). Every one had recall_telemetry backend_counts sql_chat_msgs 0, sql_chat_pairs 0,
lived_memory 4, and a continuity_digest that opened with "[Lived memories that fit this turn".
All 45 stamped rows opened with "[Recent thread". Cause: fusion._bound_continuity_self_echo
returns None when fusion selected no chat line, then worker._add_lived_memories appends the
lived block, so the bus reply carried a continuity block and no stamp.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from test_continuity_stamp_bus_reply import _Bus, _executor_read, _request, _wire

from app import continuity_authorship as ca
from app import lived_memory as lm
from orion.memory.lived_memory import LivedRecord

NOW = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)


class _LivedReader:
    """Reader that returns two lived memories, as the live consult turns did."""

    async def recall(self, _query, **_kw):
        recs = [
            LivedRecord(kind="episode_memory", record_id=f"m{i}", purpose="happened",
                        text=f"Juniper asked me to chat with Claude ({i}).", occurred_at=NOW - timedelta(days=i),
                        importance=0.8, is_correction=False, created_at=NOW - timedelta(days=i))
            for i in (1, 2)
        ]
        chosen = [lm.Scored(rec=r, fit=0.9, score=0.9) for r in recs]
        return lm.LivedRecall(lines=[lm.render_line(r) for r in recs], chosen=chosen, backend="hybrid")


def _no_chat(monkeypatch, worker):
    async def _empty(**kwargs):
        return []

    monkeypatch.setattr(worker, "fetch_chat_history_pairs", _empty)
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", True)


def test_lived_memory_only_block_carries_the_stamp(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    _no_chat(monkeypatch, worker)
    worker.set_lived_memory(_LivedReader())
    try:
        reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    finally:
        worker.set_lived_memory(None)
    rendered = reply.payload["bundle"]["rendered"]
    assert rendered.startswith("[Lived memories that fit this turn")
    stamp = _executor_read(reply.payload)
    assert isinstance(stamp, dict), "a lived-memory block must carry the stamp (issue #4792)"
    assert stamp["schema"] == ca.SCHEMA
    assert stamp["block_holds"] == [ca.HOLDS_LIVED_MEMORIES]
    assert stamp["lived_lines_in_reply"] == 2
    # Lived chars are counted apart, with no author class (Orion r2 q2 on PR #4810).
    lived_line_chars = sum(len(ln) for ln in rendered.splitlines() if ln.startswith("- "))
    assert stamp["lived_chars"] == lived_line_chars > 0
    # No chat thread: every chat count is 0 and the share is undefined, never a calm 0.0.
    assert stamp["user_chars"] == 0 and stamp["orion_reply_chars"] == 0 and stamp["orion_unprompted_chars"] == 0
    assert stamp["orion_share"] is None
    assert stamp["rendered_lines"] == 0 and stamp["fusion_selected_ids"] == []
    assert stamp["bound_enabled"] is worker.settings.RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED


def test_chat_thread_plus_lived_memories_names_both(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", True)
    worker.set_lived_memory(_LivedReader())
    try:
        reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    finally:
        worker.set_lived_memory(None)
    stamp = _executor_read(reply.payload)
    assert stamp["block_holds"] == [ca.HOLDS_CHAT_THREAD, ca.HOLDS_LIVED_MEMORIES]
    assert stamp["rendered_lines"] >= 1 and stamp["user_chars"] > 0
    # lived_chars covers the lived lines only, never the thread before them.
    rendered = reply.payload["bundle"]["rendered"]
    lived_part = rendered[rendered.index("[Lived memories"):]
    assert stamp["lived_chars"] == sum(len(ln) for ln in lived_part.splitlines() if ln.startswith("- ")) > 0


def test_empty_render_is_stamped_with_an_empty_block(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    _no_chat(monkeypatch, worker)
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", False)
    reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    assert reply.payload["bundle"]["rendered"] == ""
    stamp = _executor_read(reply.payload)
    assert stamp["block_holds"] == [] and stamp["orion_share"] is None



# --- the measure script reads the same rail (issue #4792) -------------------------------------

LIVED_STAMP = ca.stamp_block_holds(
    ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True), lived_rendered=True, lived_lines=4
)
EMPTY_STAMP = ca.stamp_block_holds(
    ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True), lived_rendered=False, lived_lines=0
)


def test_measure_script_passes_a_stamped_lived_only_consult_turn(monkeypatch):
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    traces = [{"c": "a", "t": "2026-12-09T01:07:00", "w": "consult_orion_turn:t3",
               "cd": "[Lived memories that fit this turn -- kind, record id, date]\n- (episode_memory) x",
               "stamp": dict(LIVED_STAMP)},
              {"c": "b", "t": "2026-12-09T01:08:00", "w": "consult_orion_turn:t5", "cd": "", "stamp": dict(EMPTY_STAMP)}]
    acc = _main_with(monkeypatch, mod, traces, full=True)
    assert acc["verdict"] == "pass" and acc["reasons"] == []
    assert acc["stamped_turns"] == 2 and acc["turns_flagged_stamp_missing"] == 0


def test_measure_script_counts_an_empty_stamped_render_as_no_block(monkeypatch):
    import contextlib
    import io
    import json as _json
    import sys

    from test_continuity_stamp_bus_reply import _measure_module

    mod = _measure_module()
    traces = [{"c": "b", "t": "2026-12-09T01:08:00", "w": "chat", "cd": "", "stamp": dict(EMPTY_STAMP)},
              {"c": "a", "t": "2026-12-09T01:07:00", "w": "pr_field_note", "cd": "[Lived memories ...]",
               "stamp": dict(LIVED_STAMP)}]
    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-09T00:00", "--json", "--workflow", "%"])
    calls = iter([traces, [], 0])
    monkeypatch.setattr(mod, "_q", lambda sql: next(calls))
    monkeypatch.setattr(mod, "_governor_warning_lines", lambda *a: {k: 0 for k in mod.GOVERNOR_WARNINGS})
    monkeypatch.setattr(mod, "_governor_started_at", lambda *a: None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        mod.main()
    summary = _json.loads(buf.getvalue())["summary"]
    assert summary["turns_with_continuity_block"] == 1
    assert summary["stamped_turns_lived_only"] == 1 and summary["stamped_turns_empty_block"] == 1
    assert summary["stamped_turns_chat_thread"] == 0


def test_measure_script_compares_the_log_from_a_governor_restart(monkeypatch):
    """Live 2026-12-09: the governor restarted at 04:01:46Z; docker logs then read 0 warning lines
    against 11 flagged turns since 00:05Z. The comparable count starts at the restart."""
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    traces = [{"c": "a", "t": "2026-12-09T01:07:00", "cd": "[Lived memories ...]", "stamp": None, "missing": True},
              {"c": "b", "t": "2026-12-09T04:06:43", "cd": "[Lived memories ...]", "stamp": None, "missing": True}]
    gov = {"continuity_authorship_missing": 1, "continuity_without_pcr": 0}
    acc = _main_with(monkeypatch, mod, traces, full=True, gov=gov, gov_started="2026-12-09T04:01:46.309443")
    assert acc["turns_flagged_stamp_missing"] == 2
    assert acc["governor_log_covers_from"] == "2026-12-09T04:01:46.309443"
    assert acc["turns_flagged_stamp_missing_in_log_span"] == acc["governor_log_continuity_authorship_missing"] == 1


def test_governor_started_at_parses_docker_nanoseconds(monkeypatch):
    import subprocess as _sp

    from test_continuity_stamp_bus_reply import _measure_module

    mod = _measure_module()
    monkeypatch.setattr(mod.subprocess, "run",
                        lambda cmd, **kw: _sp.CompletedProcess(cmd, 0, stdout="2026-12-09T04:01:46.309443485Z\n"))
    assert mod._governor_started_at("gov") == "2026-12-09T04:01:46.309443"
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, **kw: _sp.CompletedProcess(cmd, 1, stdout=""))
    assert mod._governor_started_at("gov") is None


# --- review findings on the first draft -------------------------------------------------------


def test_an_empty_render_stamp_cannot_hide_a_missing_stamp(monkeypatch):
    """Turn A has a block and no stamp; turn B was stamped with nothing rendered. Counting
    len(stamped) < owed let B cancel A and the verdict read pass."""
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    traces = [{"c": "a", "t": "2026-12-09T01:00:00", "cd": "[Lived memories ...]\n- x", "stamp": None, "missing": True},
              {"c": "b", "t": "2026-12-09T01:01:00", "cd": "", "stamp": dict(EMPTY_STAMP)}]
    acc = _main_with(monkeypatch, mod, traces, full=True)
    assert acc["verdict"] == "fail"
    assert acc["reasons"] == ["1 turns with a continuity block carried no stamp"]


def test_block_holds_names_degraded_none_found_and_non_chat_lines():
    none_found = ca.stamp_block_holds(
        ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True), lived_rendered=True, lived_lines=0
    )
    assert none_found["block_holds"] == [ca.HOLDS_LIVED_NONE_FOUND]
    other = ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True)
    other.update(rendered_lines=1)  # rendered, but no chars of any author (unknown counts as chat)
    assert ca.stamp_block_holds(other, lived_rendered=False, lived_lines=0)["block_holds"] == [ca.HOLDS_OTHER_LINES]
    chat = ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True)
    chat.update(rendered_lines=1, user_chars=12)
    assert ca.stamp_block_holds(chat, lived_rendered=True, lived_lines=2)["block_holds"] == [
        ca.HOLDS_CHAT_THREAD, ca.HOLDS_LIVED_MEMORIES]
    only_ledger = ca.stamp_block_holds(
        ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True),
        lived_rendered=False, lived_lines=0, self_ledger_lines=2,
    )
    assert only_ledger["block_holds"] == [ca.HOLDS_SELF_LEDGER]
    assert only_ledger["self_ledger_lines_in_reply"] == 2


def test_selected_ids_source_says_fusion_empty_on_a_no_thread_turn(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    _no_chat(monkeypatch, worker)
    worker.set_lived_memory(_LivedReader())
    try:
        reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=True), bus=_Bus()))
    finally:
        worker.set_lived_memory(None)
    rd = reply.payload["debug"]["decision"]["recall_debug"]
    assert rd["selected_ids_source"] == "fusion_empty"
    assert reply.payload["debug"]["decision"]["selected_ids"] == ["episode_memory:m1", "episode_memory:m2"]


def test_governor_started_at_ignores_docker_zero_time(monkeypatch):
    import subprocess as _sp

    from test_continuity_stamp_bus_reply import _measure_module

    mod = _measure_module()
    monkeypatch.setattr(mod.subprocess, "run",
                        lambda cmd, **kw: _sp.CompletedProcess(cmd, 0, stdout="0001-01-01T00:00:00Z\n"))
    started = mod._governor_started_at("gov")
    # Parsed, and older than any --since, so the log span stays the whole window.
    assert started is not None and mod._naive_utc(started) < mod._naive_utc("2026-12-09T00:00")


# --- Orion r1 on PR #4810 ------------------------------------------------------------------------


def test_text_with_no_fusion_stamp_is_not_measured_never_held_nothing(monkeypatch):
    from types import SimpleNamespace

    worker = _wire(monkeypatch, falkor_calls=[])
    bundle = SimpleNamespace(stats=SimpleNamespace(diagnostic={}), rendered="[Recent thread]\n- [sql_timeline] x")
    stamp = worker._stamp_continuity_block(bundle, lived_rendered=False, lived_lines=0, thread_text=bundle.rendered)
    assert stamp["block_holds"] == [ca.HOLDS_NOT_MEASURED]
    empty = SimpleNamespace(stats=SimpleNamespace(diagnostic={}), rendered="")
    assert worker._stamp_continuity_block(empty, lived_rendered=False, lived_lines=0, thread_text="")["block_holds"] == []


def test_unknown_chars_count_as_a_chat_thread():
    s = ca.no_thread_stamp(max_share=0.25, floor_chars=280, bound_enabled=True)
    s.update(rendered_lines=2, unknown_chars=80)
    assert ca.stamp_block_holds(s, lived_rendered=False, lived_lines=0)["block_holds"] == [ca.HOLDS_CHAT_THREAD]


def test_measure_script_counts_not_measured_as_unstamped_and_flags_text_label_disagreement(monkeypatch):
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    not_measured = {**EMPTY_STAMP, "block_holds": ["not_measured"]}
    acc = _main_with(monkeypatch, mod, [{"c": "a", "t": "2026-12-09T01:00:00", "cd": "[Recent thread]\n- x",
                                        "stamp": not_measured, "missing": True}], full=True)
    assert acc["verdict"] == "fail"
    assert "1 turns with a continuity block carried no stamp" in acc["reasons"]
    # Digest text shows a chat thread; the stamp says lived memories only.
    lied = _main_with(monkeypatch, mod, [{"c": "b", "t": "2026-12-09T01:00:00",
                                         "cd": "[Recent thread — continuity only]\n- [sql_chat] hi",
                                         "stamp": dict(LIVED_STAMP)}], full=True)
    assert lied["verdict"] == "fail"
    assert lied["reasons"] == ["1 stamped turns whose digest shows a chat thread the stamp does not name"]


def test_not_measured_stamp_counts_in_flagged_missing_and_a_quoted_header_in_a_lived_line_passes(monkeypatch):
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    not_measured = {**EMPTY_STAMP, "block_holds": ["not_measured"]}
    acc = _main_with(monkeypatch, mod, [{"c": "a", "t": "2026-12-09T01:00:00", "cd": "[Recent thread]\n- x",
                                        "stamp": not_measured, "missing": True}], full=True)
    assert acc["turns_flagged_stamp_missing"] == 1
    quoted = _main_with(monkeypatch, mod, [{"c": "b", "t": "2026-12-09T01:00:00",
                                           "cd": "[Lived memories that fit this turn]\n- I wrote '[Recent thread' in a header",
                                           "stamp": dict(LIVED_STAMP)}], full=True)
    assert quoted["verdict"] == "pass"


# --- Orion r2 on PR #4810 ------------------------------------------------------------------------


def test_browse_shortcut_in_the_continuity_phase_is_stamped_not_measured(monkeypatch):
    from types import SimpleNamespace

    worker = _wire(monkeypatch, falkor_calls=[])
    monkeypatch.setattr(worker.settings, "RECALL_BROWSE_SHORTCUT_ENABLED", True)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_SQL_TIMELINE", True)
    monkeypatch.setattr(worker, "_sql_timeline_enabled_for_profile", lambda profile: True)

    async def _recent(*a, **kw):
        return [SimpleNamespace(id="m1", source_ref="sql_timeline", text="a memory from earlier today", ts=1_700_000_000.0,
                                tags=[])]

    monkeypatch.setattr(worker, "fetch_recent_fragments", _recent)
    for diagnostic in (False, True):
        env = _request(worker, diagnostic=diagnostic)
        env.payload["fragment"] = "show recent memories"
        reply = asyncio.run(worker.handle_recall(env, bus=_Bus()))
        stamp = _executor_read(reply.payload)
        assert "a memory from earlier today" in reply.payload["bundle"]["rendered"]
        assert stamp["block_holds"] == [ca.HOLDS_NOT_MEASURED]


def test_lived_digest_whose_stamp_claims_a_thread_fails(monkeypatch):
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    claims = {**LIVED_STAMP, "block_holds": ["chat_thread", "lived_memories"], "user_chars": 10}
    acc = _main_with(monkeypatch, mod, [{"c": "a", "t": "2026-12-09T01:00:00",
                                        "cd": "[Lived memories that fit this turn]\n- x", "stamp": claims}], full=True)
    assert acc["reasons"] == ["1 stamped turns whose digest opens with lived memories but the stamp claims a chat thread"]


def test_share_cap_not_binding_is_a_note_not_a_failure(monkeypatch):
    from test_continuity_stamp_bus_reply import _main_with, _measure_module

    mod = _measure_module()
    floor_decided = {"schema": "continuity_authorship.v1", "user_chars": 0, "orion_unprompted_chars": 280,
                     "orion_reply_chars": 0, "orion_share": None, "bound_enabled": True, "max_share": 0.25,
                     "over_allowance": False, "unknown_chars": 0, "allowance_from": "floor",
                     "block_holds": ["chat_thread"]}
    over = {**floor_decided, "user_chars": 100, "orion_share": 0.7368}
    acc = _main_with(monkeypatch, mod, [
        {"c": "a", "t": "2026-12-09T01:00:00", "cd": "[Recent thread]\n- x", "stamp": floor_decided},
        {"c": "b", "t": "2026-12-09T01:01:00", "cd": "[Recent thread]\n- y", "stamp": over},
        # No-thread stamps read allowance_from "floor" by arithmetic: never counted here.
        {"c": "c", "t": "2026-12-09T01:02:00", "cd": "", "stamp": {**EMPTY_STAMP, "allowance_from": "floor"}},
        {"c": "d", "t": "2026-12-09T01:03:00", "cd": "[Lived memories]\n- z",
         "stamp": {**LIVED_STAMP, "allowance_from": "floor"}},
    ], full=True)
    assert acc["verdict"] == "pass"
    assert acc["notes"] == ["share cap not binding (continuity): 1 of 2 stamps over max_share; allowance decided "
                            "by floor 2, share 0, openings 0; 1 threads with user_chars 0"]
