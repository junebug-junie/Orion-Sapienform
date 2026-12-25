"""Hub side of the voice mirror readout (Patch 2).

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, section 2.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
from datetime import datetime, timezone

import pytest

import scripts.curiosity_investigation as ci
from orion.curiosity.self_inquiry import LivedAnswer
from orion.curiosity.self_question_pool import load_seed_questions
from scripts.curiosity_investigation import CuriosityInvestigation
from scripts.voice_readout import READOUT_SQL, read_voice_readout

NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
LONG_CONTRAST = "That is a choice, not a rule. " * 10
LONG_PLAIN = "The cache was cold after the restart today. " * 6


class _Conn:
    def __init__(self, rows=None, fail=None, last_good=None):
        self.rows, self.fail, self.last_good, self.calls = rows or [], fail, last_good, []

    async def fetch(self, sql, *args):
        self.calls.append((sql, args))
        if self.fail:
            raise self.fail
        # Ask-overlay queries join eval_label_review_state; default: no asks.
        if "eval_label_review_state" in sql:
            return []
        return self.rows

    async def fetchrow(self, sql, *args):
        self.calls.append((sql, args))
        if self.fail:
            raise self.fail
        return None

    async def fetchval(self, sql, *args):
        self.calls.append((sql, args))
        return self.last_good

    async def execute(self, sql, *args):
        self.executed = getattr(self, "executed", []) + [sql]

    def transaction(self):
        class _Tx:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *a):
                return False

        return _Tx()


class _Pool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        conn = self.conn

        class _Ctx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, *a):
                return False

        return _Ctx()


def _row(cid, text, model):
    return {"correlation_id": cid, "response": text, "served_model": model}


def test_readout_counts_rows_from_the_window() -> None:
    conn = _Conn(rows=[_row("a", LONG_CONTRAST, "flash"), _row("b", LONG_PLAIN, "flash"),
                       _row("c", LONG_CONTRAST, "qwen")])
    r = asyncio.run(read_voice_readout(_Pool(conn), now=NOW, shown_habits=["contrast_not"],
                                       choices={"contrast_not": "stop"}, arm="self_inquiry"))
    assert r.error is None and r.model == "flash"
    assert r.rates["n"] == 2 and r.rates["counts"] == {"contrast_not": 1}
    assert r.left_out["other_models"] == 1 and r.choices == {"contrast_not": "stop"}
    sql, (start, end) = conn.calls[0]
    # Binds are naive UTC (chat_history_log.created_at has no tz); wall time matches NOW.
    assert sql == READOUT_SQL and (end - start).days == 28
    assert end == NOW.astimezone(timezone.utc).replace(tzinfo=None)
    assert start.tzinfo is None and end.tzinfo is None
    assert conn.executed == ["SET LOCAL statement_timeout = 45000"]


def test_readout_sql_reads_sightings_by_key_and_checks_stage_first() -> None:
    assert "s.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)" in READOUT_SQL
    assert "CASE WHEN s.stage = 'finalize'" in READOUT_SQL
    assert "h.source = 'hub_orion'" in READOUT_SQL


def test_failed_read_is_an_error_with_the_last_good_date_never_empty() -> None:
    conn = _Conn(fail=RuntimeError("boom"), last_good=datetime(2026, 12, 2, 9, tzinfo=timezone.utc))
    r = asyncio.run(read_voice_readout(_Pool(conn), now=NOW, shown_habits=["contrast_not"],
                                       choices={}, arm="self_inquiry"))
    assert r.error == "RuntimeError" and r.rates is None
    assert r.failed_at == "2026-12-09" and r.last_good_at == "2026-12-02"


def test_last_good_lookup_is_bounded(monkeypatch) -> None:
    import scripts.voice_readout as vr

    class _Hang(_Conn):
        async def fetchval(self, sql, *args):
            await asyncio.sleep(5)

    monkeypatch.setattr(vr, "LAST_GOOD_TIMEOUT_SEC", 0.01)
    r = asyncio.run(read_voice_readout(_Pool(_Hang(fail=RuntimeError("busy"))), now=NOW,
                                       shown_habits=["contrast_not"], choices={}, arm="self_inquiry"))
    assert r.error == "RuntimeError" and r.last_good_at is None


def test_constants_hold_no_reply_text() -> None:
    import json

    conn = _Conn(rows=[_row("a", LONG_CONTRAST, "flash"), _row("b", LONG_PLAIN, "flash")])
    r = asyncio.run(read_voice_readout(_Pool(conn), now=NOW, shown_habits=["contrast_not"],
                                       choices={}, arm="self_inquiry"))
    blob = json.dumps(r.as_constants())
    assert "choice, not a rule" not in blob and "cache was cold" not in blob


def test_slow_read_times_out_as_an_error() -> None:
    class _Slow(_Conn):
        async def fetch(self, sql, *args):
            await asyncio.sleep(1)
            return []

    r = asyncio.run(read_voice_readout(_Pool(_Slow()), now=NOW, shown_habits=["contrast_not"],
                                       choices={}, arm="self_inquiry", timeout_sec=0.01))
    assert r.error == "TimeoutError"


def test_no_pool_is_an_error() -> None:
    r = asyncio.run(read_voice_readout(None, now=NOW, shown_habits=["contrast_not"], choices={}, arm="x"))
    assert r.error == "no_database_pool"


def _loop(**attrs) -> CuriosityInvestigation:
    loop = object.__new__(CuriosityInvestigation)
    for k, v in attrs.items():
        setattr(loop, k, v)
    return loop


def test_flag_off_parks_lived_voice_on_on_keeps_it() -> None:
    from dataclasses import replace

    seed = load_seed_questions()
    # lived.voice is seeded in Patch 3 (spec rev 5); a stand-in built from a real lived entry.
    pool = seed + [replace(next(q for q in seed if q.family == "lived"), question_id="lived.voice")]
    assert any(q.question_id == "lived.voice" for q in pool)
    assert not any(q.question_id == "lived.voice" for q in _loop(voice_mirror_enabled=False)._voice_pool(pool))
    assert _loop(voice_mirror_enabled=True)._voice_pool(pool) == pool


def test_decision_row_stores_the_readout_numbers(monkeypatch) -> None:
    seen = {}

    async def _record(pool, **kw):
        seen.update(kw)

    monkeypatch.setattr(ci, "record_offer_decision", _record)
    loop = _loop(spend_log_enabled=True, self_inquiry_outcomes_enabled=True, _pool_provider=lambda: None)
    conn = _Conn(rows=[_row("a", LONG_CONTRAST, "flash")])
    readout = asyncio.run(read_voice_readout(_Pool(conn), now=NOW, shown_habits=["contrast_not"],
                                             choices={}, arm="self_inquiry"))
    asyncio.run(loop._record_self_inquiry_decision("r1", voice_readout=readout))
    assert seen["constants"]["voice_readout"]["rates"]["n"] == 1
    assert seen["constants"]["line"]
    seen.clear()
    asyncio.run(loop._record_self_inquiry_decision("r2"))
    assert "voice_readout" not in seen["constants"]


def test_readout_is_built_before_the_decision_row_and_handed_to_the_prompt() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(CuriosityInvestigation._self_inquire)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

    def first(name):
        return min(c.lineno for c in calls if getattr(c.func, "attr", None) == name)

    assert first("_build_voice_readout") < first("_record_self_inquiry_decision")
    # The readout needs the previous note's choices, so the previous answer is read first.
    assert first("_read_previous_lived") < first("_build_voice_readout")
    prompt = next(c for c in calls if getattr(c.func, "id", None) == "build_self_inquiry_prompt")
    assert any(k.arg == "voice_readout" for k in prompt.keywords)


def test_investigation_runs_never_mirror_the_voice_note() -> None:
    published = []

    class _Bus:
        async def publish(self, *a, **k):
            published.append(a)

    loop = _loop(_bus=_Bus())
    answer = LivedAnswer(run_id="r1", question_id="lived.voice", family="lived", text="t", evidence=["x"])
    assert asyncio.run(loop._mirror_lived_answer(answer, run_id="r1", correlation_id="c", per_question=True)) is False
    assert published == []


def test_build_voice_readout_uses_cleared_habits_and_previous_choices(monkeypatch) -> None:
    from orion.curiosity.self_inquiry_prompt import PreviousLivedAnswer

    # Overlay path calls cleared_habit_names(quality); keep the stub arity-compatible.
    monkeypatch.setattr(ci, "cleared_habit_names", lambda *_a, **_k: ("contrast_not",))
    conn = _Conn(rows=[_row("a", LONG_CONTRAST, "flash")])
    loop = _loop(_pool_provider=lambda: _Pool(conn))
    prev = PreviousLivedAnswer(content="c", evidence=[], run_id="r0", habits={"contrast_not": "ease"})
    r = asyncio.run(loop._build_voice_readout(now=NOW, previous=prev))
    assert r.shown_habits == ("contrast_not",) and r.choices == {"contrast_not": "ease"}
    monkeypatch.setattr(ci, "cleared_habit_names", lambda *_a, **_k: ())
    r = asyncio.run(loop._build_voice_readout(now=NOW, previous=None))
    assert r.shown_habits == () and r.rates is None and r.choices == {"contrast_not": "no_choice"}
    assert r.has_note is False
    unread = PreviousLivedAnswer(content="", evidence=[], unreadable=True)
    r = asyncio.run(loop._build_voice_readout(now=NOW, previous=unread))
    assert r.has_note is None  # unknown, never "you have not written one"


def test_voice_note_mirror_drops_a_readout_ref_from_another_run_and_cites_its_own() -> None:
    """Orion's review of #4325, Q10: a voice_readout ref must name the run that showed the readout."""
    from test_curiosity_investigation import _FakeBus, _FakeReader, _graph_loop
    from test_curiosity_self_inquiry import _GrantConn, _mirrors

    bus = _FakeBus()
    loop = _graph_loop(bus, reader=_FakeReader(), conn=_GrantConn(), self_inquiry_enabled=True)
    run = "abcdef123456"
    answer = LivedAnswer(run_id=run, question_id="lived.voice", family="lived", text="Plain and warm.",
                         evidence=["voice_readout:000000000000", "chat_message:1"])
    assert asyncio.run(loop._mirror_lived_answer(answer, run_id=run, correlation_id="c")) is True
    (_, env), = _mirrors(bus)
    refs = env.payload["evidence_refs"]
    assert "voice_readout:000000000000" not in refs
    assert f"voice_readout:{run}" in refs and "chat_message:1" in refs
