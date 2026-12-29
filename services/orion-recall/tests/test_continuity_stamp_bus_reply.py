"""Epic 4 live gap (after PR #4679): the continuity stamp reaches the bus reply with
diagnostic off, and FalkorDB chat turns stay out of the continuity thread.

Live evidence: 0 of ~103 harness_turn_trace rows after the 2026-12-08 14:37Z deploy carried
continuity_authorship (recall replied with debug only when options.diagnostic was set, and the
chat path never sets it). Juniper's Hub turns 74e983da / beef7d21 / 4cfbce70 rendered a
falkor_chat copy of chat_history_log turn 7a687d88 with Orion's whole reply: Orion 0.95 of the thread.
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
from pathlib import Path
from uuid import uuid4

_REPO = Path(__file__).resolve().parents[3]
_RECALL_ROOT = _REPO / "services" / "orion-recall"
for p in (_RECALL_ROOT, _REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app import continuity_authorship as ca
from app import sql_chat
from app.profiles import get_profile

LONG_REPLY = " ".join(f"Sentence {i} of Orion's long reply about the cabinet heat." for i in range(40))
OUTREACH = {"unsolicited": True, "source": "curiosity_outreach"}


class _Bus:
    def __init__(self):
        self.published = []

    async def publish(self, channel, env):
        self.published.append((channel, env))


def _wire(monkeypatch, *, falkor_calls):
    from app import worker

    monkeypatch.setattr(worker.settings, "RECALL_PCR_ENABLED", True)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_SQL_CHAT", True)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_SQL_TIMELINE", False)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_RDF", False)
    monkeypatch.setattr(worker.settings, "RECALL_INTENT_ROUTING_ENABLED", False)
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", False)
    monkeypatch.setattr(worker.settings, "RECALL_FALKOR_IN_CHAT", True)  # the live value

    now = time.time()

    async def _fetch_pairs(**kwargs):
        return [
            sql_chat.ChatItem(id="u1", ts=now - 60, text=sql_chat.render_quoted_chat_text("short ask", "ok", None),
                              source_ref="chat_history_log", author=ca.USER),
            sql_chat.ChatItem(id="o1", ts=now - 120, text=sql_chat.render_quoted_chat_text("", LONG_REPLY, OUTREACH),
                              source_ref="chat_history_log", author=ca.ORION_UNPROMPTED),
        ]

    async def _falkor(**kwargs):
        falkor_calls.append(kwargs)
        return [{
            "id": "u1", "source": "falkor_chat", "source_ref": "falkordb", "uri": "u1",
            "text": sql_chat.render_quoted_chat_text("short ask", LONG_REPLY, None)[:1800],
            "ts": now - 60, "tags": ["falkor", "chat", "chatturn"], "score": 0.5, "meta": {},
        }]

    async def _empty(**kwargs):
        return []

    async def _anchor(**kwargs):
        return [], {}

    async def _no_persist(_decision):
        return None

    monkeypatch.setattr(worker, "fetch_chat_history_pairs", _fetch_pairs)
    monkeypatch.setattr(worker, "fetch_chat_messages", _empty)
    monkeypatch.setattr(worker, "fetch_falkor_chatturn_fragments", _falkor)
    monkeypatch.setattr(worker, "_fetch_anchor_candidates", _anchor)
    monkeypatch.setattr(worker, "persist_decision_async", _no_persist)
    return worker


def _request(worker, *, diagnostic: bool, profile: str = "chat.continuity.v1"):
    from orion.core.bus.bus_schemas import BaseEnvelope

    payload = {"fragment": "did it stall", "profile": profile, "recall_phase": "continuity", "session_id": "s"}
    if diagnostic:
        payload["options"] = {"diagnostic": True}
    return BaseEnvelope(kind=worker.RECALL_REQUEST_KIND, source=worker._source(), correlation_id=str(uuid4()),
                        payload=payload)


def _executor_read(reply_payload):
    """What cortex-exec's executor reads: res.debug -> decision -> recall_debug -> pcr.

    Mirrors services/orion-cortex-exec/app/executor.py (the Epic 4 hoist, "pcr_dbg"); that
    side is covered by services/orion-cortex-exec/tests/test_continuity_authorship_hoist.py.
    Change both together."""
    from orion.core.contracts.recall import RecallReplyV1

    res = RecallReplyV1.model_validate(reply_payload)
    assert isinstance(res.debug, dict)
    return ((res.debug.get("decision") or {}).get("recall_debug") or {}).get("pcr", {}).get("continuity_authorship")


def test_stamp_reaches_the_bus_reply_with_diagnostic_off(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    stamp = _executor_read(reply.payload)
    assert stamp is not None and stamp["schema"] == ca.SCHEMA
    decision = reply.payload["debug"]["decision"]
    # Only the stamp: the full decision stays diagnostic-only.
    assert set(decision) == {"corr_id", "profile", "recall_debug"}
    assert set(decision["recall_debug"]) == {"pcr", "source_gating"}
    assert set(decision["recall_debug"]["pcr"]) == {"continuity_authorship"}
    # Live turns show the FalkorDB gating (Orion r2 on PR #4741, q5).
    assert decision["recall_debug"]["source_gating"]["falkor_chat"] == "disabled_by_profile_or_global"


def test_diagnostic_on_still_gets_the_full_payload(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=True), bus=_Bus()))
    decision = reply.payload["debug"]["decision"]
    assert "selected_ids" in decision and "backend_counts" in decision
    assert _executor_read(reply.payload)["schema"] == ca.SCHEMA


def test_continuity_profile_excludes_falkor_chat():
    assert get_profile("chat.continuity.v1").get("enable_falkor_chat") is False
    # Other profiles keep falkor (the default is on).
    assert get_profile("chat.general.v1").get("enable_falkor_chat", True) is True


def test_live_continuity_turn_never_fetches_or_renders_falkor(monkeypatch):
    calls: list = []
    worker = _wire(monkeypatch, falkor_calls=calls)
    # The live chat path: diagnostic off.
    live = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    assert calls == []
    assert "falkor_chat" not in live.payload["bundle"]["rendered"]
    assert "OrionResponse" not in live.payload["bundle"]["rendered"]
    reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=True), bus=_Bus()))
    assert calls == []
    rendered = reply.payload["bundle"]["rendered"]
    assert "falkor_chat" not in rendered
    assert "OrionResponse" not in rendered
    gating = reply.payload["debug"]["decision"]["recall_debug"]["source_gating"]
    assert gating["falkor_chat"] == "disabled_by_profile_or_global"
    assert _executor_read(reply.payload)["unknown_lines"] == 0


def test_measure_script_counts_untagged_source_lines_as_unknown():
    spec = importlib.util.spec_from_file_location(
        "measure_continuity_self_echo", _REPO / "scripts" / "measure_continuity_self_echo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pair = 'ExactUserText: "short ask" OrionResponse: "' + LONG_REPLY[:700]
    digest = "\n".join([
        "[Recent thread - continuity only]",
        "Recent context:",
        '- [sql_chat:chat_history_log] Older_user_turn: "short ask"',
        "- [rdf_chat:fuseki] " + pair,
    ])
    c = mod._rebuild(digest, [{"p": "short ask", "r": LONG_REPLY, "m": {}}])
    assert c["unknown_source_lines"] == 1
    assert c["unknown"] == len(pair)
    assert c["orion_reply"] == 0 and c["leaked_pairs"] == 0
    assert c["user"] == len("short ask")
    # falkor_chat lines carry author tags now (PR #4741, Orion r1 q8): measured like sql_chat, so
    # a leaked falkor pair shows up as a leaked pair with Orion's reply chars, not as unknown.
    falkor = "\n".join(["[Recent thread - continuity only]", "- [falkor_chat:falkordb] " + pair])
    f = mod._rebuild(falkor, [{"p": "short ask", "r": LONG_REPLY, "m": {}}])
    assert f["unknown_source_lines"] == 0 and f["leaked_pairs"] == 1
    assert f["orion_reply"] == len(LONG_REPLY[:700])


def test_falkor_off_in_continuity_leaves_belief_entity_injection_on():
    """Orion r1 on PR #4741, q4: enable_falkor_chat is also read by
    _pcr_plan_allows_chat_entity_injection (purposeful / belief branch). That branch runs on
    the belief profile of its own recall call, never on chat.continuity.v1, so belief-lane
    entity injection keeps running. test_pcr_purposeful_entity_injection.py covers the
    end-to-end belief path; this pins the gate on the real profiles."""
    from app.worker import _pcr_plan_allows_chat_entity_injection

    plan = {"rdf_chat": True}
    assert _pcr_plan_allows_chat_entity_injection(plan, dict(get_profile("chat.continuity.v1"))) is False
    for name in ("chat.belief.open_loop.v1", "chat.belief.semantic.v1", "chat.belief.relational.v1"):
        assert _pcr_plan_allows_chat_entity_injection(plan, dict(get_profile(name))) is True, name


def test_measure_script_reports_belief_chat_lines_apart():
    spec = importlib.util.spec_from_file_location(
        "measure_continuity_self_echo", _REPO / "scripts" / "measure_continuity_self_echo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    digest = "\n".join([
        "[Durable beliefs - purposeful recall: open_loop]",
        "Recent context:",
        '- [falkor_chat:falkordb] ExactUserText: "how did the loop close" OrionResponse: "Notes recorded."',
        "- [falkor_chat:falkordb] ... reverie chains overnight ...",
        '- [sql_chat:chat_history_log] ExactUserText: "is the window cut here',
        "- [concept_region] Concept 1: not a chat line",
    ])
    c = mod._belief(digest)
    assert c["belief_chat_lines"] == 3
    assert c["belief_user_chars"] == len("how did the loop close") + len("is the window cut here")
    assert c["belief_orion_reply_chars"] == len("Notes recorded.")
    assert c["belief_unknown_chars"] == len("... reverie chains overnight ...")


def test_measure_script_refuses_a_dsn_for_another_role(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "measure_continuity_self_echo", _REPO / "scripts" / "measure_continuity_self_echo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Cur:
        def __init__(self):
            self.sql = []

        def execute(self, sql):
            self.sql.append(sql)

        def fetchone(self):
            return ("postgres", "conjourney") if self.sql[-1].startswith("select current_user") else ('[{"x": 1}]',)

    class _Conn:
        autocommit = False

        def __init__(self):
            self.cur = _Cur()

        def cursor(self):
            return self.cur

        def close(self):
            pass

    import types

    fake = types.SimpleNamespace(connect=lambda dsn: _Conn())
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    import pytest

    conns = []

    def _connect(dsn):
        conns.append(_Conn())
        return conns[-1]

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=_connect))
    with pytest.raises(SystemExit, match="only orion_readonly"):
        mod._q_dsn("select 1", "postgresql://postgres@x/db")
    sql = conns[-1].cur.sql
    assert sql[0] == "BEGIN READ ONLY" and sql[-1] == "ROLLBACK"
    assert "select 1" not in sql  # the query never ran as the wrong role
    # A write is refused before any connection is made.
    before = len(conns)
    with pytest.raises(ValueError):
        mod._q_dsn("delete from chat_history_log", "postgresql://orion_readonly@x/db")
    assert len(conns) == before


def test_measure_script_dsn_success_path(monkeypatch):
    import types

    mod = _measure_module()

    class _Cur:
        def __init__(self, result, database="conjourney"):
            self.sql, self.result, self.database = [], result, database

        def execute(self, sql):
            self.sql.append(sql)

        def fetchone(self):
            if self.sql[-1].startswith("select current_user"):
                return ("orion_readonly", self.database)
            return (self.result,)

    for result in ('[{"x": 1}]', [{"x": 1}]):  # a driver that returns text, one that parses json
        cur = _Cur(result)
        closed = []
        conn = types.SimpleNamespace(autocommit=False, cursor=lambda c=cur: c, close=lambda: closed.append(1))
        monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda dsn, c=conn: c))
        assert mod._q_dsn("select 1", "postgresql://orion_readonly@x/db") == [{"x": 1}]
        assert conn.autocommit is True
        assert cur.sql[0] == "BEGIN READ ONLY"
        assert cur.sql.index("select current_user, current_database()") < cur.sql.index("select 1")
        assert cur.sql[-1] == "ROLLBACK" and closed == [1]


def test_measure_script_refuses_a_bad_workflow(monkeypatch):
    import pytest

    mod = _measure_module()
    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-08T00:00", "--workflow", "chat' or 1=1"])
    monkeypatch.setattr(mod, "_q", lambda sql: (_ for _ in ()).throw(AssertionError("query ran")))
    with pytest.raises(SystemExit, match="refused"):
        mod.main()


def _measure_module():
    spec = importlib.util.spec_from_file_location(
        "measure_continuity_self_echo", _REPO / "scripts" / "measure_continuity_self_echo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measure_script_refuses_another_database(monkeypatch):
    import types

    import pytest

    mod = _measure_module()

    class _Cur:
        def __init__(self):
            self.sql = []

        def execute(self, sql):
            self.sql.append(sql)

        def fetchone(self):
            return ("orion_readonly", "postgres")

    cur = _Cur()
    conn = types.SimpleNamespace(autocommit=False, cursor=lambda: cur, close=lambda: None)
    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda dsn: conn))
    with pytest.raises(SystemExit, match="only conjourney"):
        mod._q_dsn("select 1", "postgresql://orion_readonly@x/postgres")
    assert "select 1" not in cur.sql


def test_measure_script_dsn_env_order(monkeypatch):
    mod = _measure_module()
    for key in mod.DSN_ENVS:
        monkeypatch.delenv(key, raising=False)
    assert mod._dsn() == ""
    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://orion_readonly:pw@db/conjourney")
    assert mod._dsn().endswith("@db/conjourney")
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:CHANGE_ME@localhost:55432/conjourney")
    assert mod._dsn().endswith("@db/conjourney")  # a CHANGE_ME placeholder counts as unset
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:pw@localhost:55432/conjourney")
    assert mod._dsn().endswith("localhost:55432/conjourney")


def _main_with(monkeypatch, mod, traces, *extra, full=False, gov=None, gov_started=None):
    import contextlib
    import io
    import json as _json

    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-08T00:00", "--json", *extra])
    # traces, chat rows, then the belief_authorship column check (0: not there yet, issue #4743).
    calls = iter([traces, [], 0])
    monkeypatch.setattr(mod, "_q", lambda sql: next(calls))
    monkeypatch.setattr(mod, "_governor_warning_lines",
                        lambda *a: gov or {k: "unavailable" for k in mod.GOVERNOR_WARNINGS})
    monkeypatch.setattr(mod, "_governor_started_at", lambda *a: gov_started)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = mod.main()
    acceptance = _json.loads(buf.getvalue())["summary"]["acceptance"]
    if not full:
        acceptance = {"pass": acceptance["pass"], "reasons": acceptance["reasons"]}
    return (acceptance, code) if extra else acceptance


def test_acceptance_fails_on_measure_only_and_on_removed_leaks(monkeypatch):
    mod = _measure_module()
    base = {"schema": "continuity_authorship.v1", "user_chars": 50, "orion_unprompted_chars": 40,
            "orion_reply_chars": 0, "orion_share": 0.44, "bound_enabled": True, "max_share": 0.25,
            "over_allowance": False, "unknown_chars": 0}
    ok = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]", "stamp": dict(base)}])
    assert ok == {"pass": True, "reasons": []}
    off = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]",
                                         "stamp": {**base, "bound_enabled": False}}])
    assert off == {"pass": False, "reasons": ["1 stamped turns ran with the bound off (measure_only)"]}
    leak = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]",
                                          "stamp": {**base, "leaked_reply_chars_removed": 300, "user_lines_releaned": 1}}])
    assert leak == {"pass": False, "reasons": [
        "1 stamped turns had Orion reply chars removed from a user line",
        "1 stamped turns had a user line still carrying the pair label",
    ]}
    over = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]",
                                          "stamp": {**base, "over_allowance": True, "unknown_lines": 1}}])
    assert over == {"pass": False, "reasons": [
        "1 stamped turns over the allowance", "1 turns had lines no author rule covers",
    ]}
    missing = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]", "stamp": None}])
    assert missing["pass"] is False
    assert missing["reasons"][0] == "1 turns with a continuity block carried no stamp"
    none = _main_with(monkeypatch, mod, [], full=True)
    assert none["pass"] is False and none["reasons"] == []
    assert none["verdict"] == "nothing_to_judge"
    assert none["note"] == "no turn had a continuity block: nothing to judge"
    # Nothing to judge is not a failure: --strict exits 0, so a quiet night never reads as the
    # alarm (Orion r3 on PR #4741, q3). A real failure still exits 1.
    assert _main_with(monkeypatch, mod, [], "--strict")[1] == 0
    assert _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]",
                                          "stamp": {**base, "bound_enabled": False}}], "--strict")[1] == 1
    ok_strict = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]", "stamp": dict(base)}], "--strict")
    assert ok_strict == ({"pass": True, "reasons": []}, 0)


def test_stamp_only_reply_has_no_source_gating_when_recall_debug_lacks_it(monkeypatch):
    worker = _wire(monkeypatch, falkor_calls=[])
    real = worker.process_recall

    async def _no_gating(q, **kw):
        bundle, decision = await real(q, **kw)
        rd = dict(decision.recall_debug or {})
        rd.pop("source_gating", None)
        return bundle, decision.model_copy(update={"recall_debug": rd})

    monkeypatch.setattr(worker, "process_recall", _no_gating)
    reply = asyncio.run(worker.handle_recall(_request(worker, diagnostic=False), bus=_Bus()))
    assert set(reply.payload["debug"]["decision"]["recall_debug"]) == {"pcr"}


def test_acceptance_fails_on_duplicate_turn_ids_and_on_continuity_without_pcr(monkeypatch):
    mod = _measure_module()
    base = {"schema": "continuity_authorship.v1", "user_chars": 50, "orion_unprompted_chars": 10,
            "orion_reply_chars": 0, "orion_share": 0.17, "bound_enabled": True, "max_share": 0.25,
            "over_allowance": False, "unknown_chars": 0}
    dup = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "[Recent thread]",
                                         "stamp": {**base, "duplicate_turn_ids": 1}}])
    assert dup == {"pass": False, "reasons": ["1 stamped turns selected the same turn id twice"]}
    nopcr = _main_with(monkeypatch, mod, [{"c": "a", "t": "x", "cd": "Older_user_turn: \"hi\"",
                                           "stamp": None, "nopcr": True}])
    assert nopcr == {"pass": False, "reasons": ["1 turns rendered a continuity thread without PCR (no bound)"]}


def test_acceptance_prints_stamp_counts_and_governor_log_lines(monkeypatch):
    mod = _measure_module()
    base = {"schema": "continuity_authorship.v1", "user_chars": 50, "orion_unprompted_chars": 10,
            "orion_reply_chars": 0, "orion_share": 0.17, "bound_enabled": True, "max_share": 0.25,
            "over_allowance": False, "unknown_chars": 0}
    traces = [{"c": "a", "t": "x", "cd": "[Recent thread]", "stamp": dict(base)},
              {"c": "b", "t": "x", "cd": "[Recent thread]", "stamp": None, "missing": True}]
    gov = {"continuity_authorship_missing": 1, "continuity_without_pcr": 0}
    acc = _main_with(monkeypatch, mod, traces, full=True, gov=gov)
    assert acc["stamped_turns"] == 1
    assert acc["turns_flagged_stamp_missing"] == 1
    assert acc["governor_log_continuity_authorship_missing"] == 1
    assert acc["governor_log_continuity_without_pcr"] == 0
    assert acc["verdict"] == "fail"


def test_governor_warning_lines_count_docker_logs_or_report_unavailable(monkeypatch):
    import subprocess as _sp

    mod = _measure_module()
    seen = {}

    def _run(cmd, **kw):
        seen["cmd"] = cmd
        return _sp.CompletedProcess(cmd, 0, stdout="ok\n",
                                    stderr="WARNING continuity_authorship_missing corr_id=a\n"
                                           "WARNING continuity_authorship_missing corr_id=b\n"
                                           "WARNING continuity_without_pcr corr_id=c\n")

    monkeypatch.setattr(mod.subprocess, "run", _run)
    # docker refuses +0000; an offset is converted to UTC with Z (review finding on r3).
    assert mod._docker_ts("2026-12-08T08:37:00-06:00") == "2026-12-08T14:37:00Z"
    assert mod._docker_ts("2026-12-08T14:37:00+00:00") == "2026-12-08T14:37:00Z"
    got = mod._governor_warning_lines("2026-12-08T14:37", "2026-12-08T20:00", "gov")
    assert got == {"continuity_authorship_missing": 2, "continuity_without_pcr": 1}
    assert seen["cmd"] == ["docker", "logs", "--since", "2026-12-08T14:37:00Z",
                           "--until", "2026-12-08T20:00:00Z", "gov"]

    def _missing(cmd, **kw):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(mod.subprocess, "run", _missing)
    assert set(mod._governor_warning_lines("2026-12-08T14:37", None, "gov").values()) == {"unavailable"}
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, **kw: _sp.CompletedProcess(cmd, 1, "", "denied"))
    assert set(mod._governor_warning_lines("2026-12-08T14:37", None, "gov").values()) == {"unavailable"}


def test_a_caller_with_seconds_can_leave_lived_memory_out(monkeypatch):
    """The thin turn's hint (orion/hub/thin_turn.py). Any other continuity recall reads lived memory as before."""
    from orion.core.contracts.recall import RecallQueryV1

    worker = _wire(monkeypatch, falkor_calls=[])
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", True)
    started = []

    def _start(*_a, **_kw):
        started.append(1)
        return None

    monkeypatch.setattr(worker, "_start_lived_recall", _start)

    def _recall(**hints):
        q = RecallQueryV1(fragment="did it stall", profile="chat.continuity.v1", recall_phase="continuity", session_id="s", **hints)
        asyncio.run(worker.process_recall(q, corr_id=str(uuid4())))

    _recall(task_hints={"skip_lived_memory": True})
    assert started == []
    _recall()
    assert started == [1]
