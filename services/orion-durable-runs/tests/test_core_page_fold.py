"""Core memory pages Phase 1a: the nightly page:juniper fold (app/core_page_fold.py).

What must hold: only inside the Denver window; once a Denver day; no fold when nothing the page reads
changed; at most CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY LLM calls a day; a page that fails the cite check is
never published; a passing page is published as version max+1 to the self_concept channel; a dry run
publishes nothing and spends no attempt; the manual trigger (force) folds at any hour.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.core_page_fold import SELF_CONCEPT_CHANNEL, SELF_CONCEPT_KIND, CorePageFolder, FoldResult, in_window
from orion.memory.episode.name_aliases import ALIAS_PAIRS_SQL
from orion.memory.pages.juniper import PAGE_JUNIPER, PRODUCED_BY

# 2026-11-15 01:30 Denver (MST = UTC-7): inside the default 01-03 window.
NOW = datetime(2026, 11, 15, 8, 30, tzinfo=timezone.utc)
OLD = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)

PEOPLE = [{"fact_id": "f-pron", "display_name": "Juniper", "category": "pronouns", "voice": "authored_profile",
           "value_text": "she/her", "created_at": OLD}]
EPISODES = [
    {"memory_id": "m-home", "purpose": "about_juniper", "confirmation_state": "confirmed", "at": OLD,
     "statement": "Juniper corrected me that she lives in Millbrook, Vermont, not Boston."},
    {"memory_id": "m-biscuit", "purpose": "happened", "confirmation_state": "auto", "at": OLD,
     "statement": "Juniper told me that Biscuit is a dog, not a cat."},
]
GOOD = "Juniper uses she/her [S1]. She lives in Millbrook, Vermont [S2]. Our Biscuit is a dog [S3]."


def settings(**kw):
    base = dict(core_page_fold_hour_local=1, core_page_fold_end_hour_local=3, core_page_fold_poll_sec=600.0,
                core_page_fold_max_attempts_per_day=3)
    return SimpleNamespace(**{**base, **kw})


class FakePool:
    def __init__(self, *, current=None, newest=NOW - timedelta(hours=2), top=0, history=None, reviewed=None,
                 records=None, guard_fails=False, review_table=True, vetoes=None, veto_table=True,
                 attempts_today=0, attempt_table=True, evidence=None):
        self.current, self.newest, self.top = current, newest, top
        self.history = history if history is not None else ([current] if current else [])
        self.reviewed, self.records, self.guard_fails, self.review_table = reviewed, records or [], guard_fails, review_table
        self.vetoes, self.veto_table = vetoes or [], veto_table
        self.last_attempt_before = None
        self.guard_rows: list[dict] = []
        self.attempt_rows: list[dict] = []
        self.attempts_today, self.attempt_table = attempts_today, attempt_table
        self.evidence = evidence      # None: the module's QUOTE_EVIDENCE
        self.rollbacks = 0
        self.tick_rows: list[dict] = []
        self.veto_valve = True     # to_regclass('memory_page_veto'): False until #4112's migration

    @asynccontextmanager
    async def connection(self):
        pool = self

        class Cur:
            def __init__(self, rows):
                self._rows = rows

            async def fetchall(self):
                return self._rows

            async def fetchone(self):
                return self._rows[0] if self._rows else None

        class Conn:
            async def rollback(self):
                pool.rollbacks += 1

            async def execute(self, sql, params=None):
                if "FROM memory_page_veto" in sql:
                    if not pool.veto_table:
                        from psycopg.errors import UndefinedTable

                        raise UndefinedTable('relation "memory_page_veto" does not exist')
                    if "veto_newest" in sql:   # greatest(created_at, coalesce(revoked_at, created_at)), all rows
                        times = [max(v["created_at"], v.get("revoked_at") or v["created_at"]) for v in pool.vetoes]
                        return Cur([{"veto_newest": max(times, default=None)}])
                    return Cur([v for v in pool.vetoes if not v.get("revoked_at")])
                if "INSERT INTO memory_page_fold_guard" in sql:
                    pool.guard_rows.append(dict(params))
                    return Cur([])
                if "to_regclass" in sql:
                    return Cur([{"ok": pool.veto_valve and pool.veto_table}])
                if "INSERT INTO memory_page_fold_tick" in sql:
                    pool.tick_rows.append(dict(params))
                    return Cur([])
                if "last_attempt" in sql:
                    if not pool.attempt_table:
                        from psycopg.errors import UndefinedTable

                        raise UndefinedTable('relation "memory_page_fold_attempt" does not exist')
                    return Cur([{"last_attempt": pool.last_attempt_before}])
                if "vetoed_claim_returned" in sql:   # VETO_REFUSED_TODAY_SQL, from the stored attempt rows
                    kinds = {"vetoed_claim_returned", "vetoed_quote_returned"}
                    return Cur([{"n": sum(1 for r in pool.attempt_rows if kinds & set(r["error_kinds"])
                                          and r["local_date"] == params["day"])}])
                if "memory_page_fold_attempt" in sql:
                    if not pool.attempt_table:
                        from psycopg.errors import UndefinedTable

                        raise UndefinedTable('relation "memory_page_fold_attempt" does not exist')
                    if sql.lstrip().startswith("INSERT"):
                        pool.attempt_rows.append(dict(params))
                        return Cur([])
                    return Cur([{"n": pool.attempts_today}])
                if "FROM memory_page_review" in sql:
                    if not pool.review_table:
                        from psycopg.errors import UndefinedTable

                        raise UndefinedTable('relation "memory_page_review" does not exist')
                    return Cur([{"version": pool.reviewed}] if pool.reviewed else [])
                if sql is ALIAS_PAIRS_SQL:   # these fixtures hold no rename
                    return Cur([])
                if "FROM episode_memory_evidence" in sql:
                    rows = QUOTE_EVIDENCE if pool.evidence is None else pool.evidence
                    return Cur([r for r in rows if r["memory_id"] in params["ids"]])
                if "ANY(%(ids)s" in sql:
                    return Cur([r for r in pool.records if r["ref"].split(":", 1)[1] in params["ids"]
                                and sql.count(r["ref"].split(":", 1)[0] + ":") ])
                if "ORDER BY version" in sql and "FROM self_concept_history" in sql:
                    if pool.guard_fails:
                        raise RuntimeError("db away")
                    return Cur(list(pool.history))
                if "AS newest" in sql:
                    return Cur([{"newest": pool.newest}])
                if "FROM person_fact f" in sql:
                    return Cur(PEOPLE)
                if "FROM episode_memory" in sql and "statement" in sql:
                    return Cur(EPISODES)
                if "max(version)" in sql:
                    assert params == {"cid": PAGE_JUNIPER, "by": PRODUCED_BY}
                    return Cur([{"v": pool.top}])
                if "FROM self_concept_history" in sql:
                    return Cur([pool.current] if pool.current else [])
                raise AssertionError(sql)

        yield Conn()


class Harness:
    def __init__(self, *, pool=None, answer=GOOD, now=NOW, fail_llm=False, **kw):
        self.calls: list[str] = []
        self.published: list = []

        async def call_llm(prompt):
            self.calls.append(prompt)
            if fail_llm:
                raise RuntimeError("pool deadline")
            return {"text": answer, "model": "test-27b"}

        async def publish(channel, kind, model, corr):
            self.published.append((channel, kind, model, corr))
            return True

        self.folder = CorePageFolder(settings=settings(**kw), pool=pool or FakePool(), call_llm=call_llm,
                                     publish=publish, now=lambda: now)

    def tick(self, **kw):
        return asyncio.run(self.folder.tick_once(**kw))


def test_window_is_denver_local_hours():
    assert in_window(NOW, 1, 3)
    assert not in_window(NOW - timedelta(hours=2), 1, 3)   # 23:30 Denver
    assert not in_window(NOW + timedelta(hours=2), 1, 3)   # 03:30 Denver


def test_first_fold_publishes_version_one_with_real_refs():
    h = Harness()
    result = h.tick()
    assert result.decision == "folded" and result.version == 1
    assert len(h.calls) == 1 and "[S2]" in h.calls[0]
    ((channel, kind, row, _),) = h.published
    assert (channel, kind) == (SELF_CONCEPT_CHANNEL, SELF_CONCEPT_KIND)
    assert row.concept_id == PAGE_JUNIPER and row.produced_by == PRODUCED_BY and row.version == 1
    assert row.evidence_refs == ["person_fact:f-pron", "episode_memory:m-home", "episode_memory:m-biscuit"]
    assert "[episode_memory:m-home]" in row.content
    assert h.folder.health()["decision"] == "folded"
    assert "page_text" not in h.folder.health()


def test_next_version_is_max_plus_one():
    current = {"version": 4, "content": "Old page [person_fact:f-pron].", "created_at": OLD}
    h = Harness(pool=FakePool(current=current, top=4))
    assert h.tick().version == 5
    assert "version 4" in h.calls[0]


def test_outside_window_does_nothing():
    h = Harness(now=NOW + timedelta(hours=3))
    assert h.tick().decision == "outside_window"
    assert h.calls == [] and h.published == []


def test_once_a_denver_day():
    today = {"version": 2, "content": "Page [person_fact:f-pron].", "created_at": NOW - timedelta(minutes=20)}
    h = Harness(pool=FakePool(current=today, top=2))
    assert h.tick().decision == "done_today"
    assert h.calls == []


def test_no_fold_when_nothing_changed_since_the_current_version():
    current = {"version": 2, "content": "Page [person_fact:f-pron].", "created_at": OLD}
    h = Harness(pool=FakePool(current=current, newest=OLD - timedelta(hours=1), top=2))
    assert h.tick().decision == "no_new_sources"
    assert h.calls == []


def test_rejected_page_is_never_published_and_attempts_are_capped():
    h = Harness(answer="Juniper uses she/her [S1]. She lives in Boston. She is great [S99].",
                core_page_fold_max_attempts_per_day=2)
    first = h.tick()
    assert first.decision == "rejected"
    assert any(e.startswith("uncited") for e in first.errors)
    assert "unresolvable_cite: S99" in first.errors
    assert h.tick().decision == "rejected"
    assert h.tick().decision == "attempts_spent"
    assert len(h.calls) == 2 and h.published == []


def test_refused_fold_health_and_logs_hold_error_kinds_not_page_sentences():
    """Issue #4146: cite-check errors quote page text; /health and logs must not."""
    h = Harness(answer="Juniper uses she/her [S1]. She lives in Boston. She is great [S99].")
    result = h.tick()
    assert result.decision == "rejected"
    assert any("Boston" in e for e in result.errors)                          # full errors on the object
    health = h.folder.health()
    assert health is not None
    blob = json.dumps(health)
    assert "Boston" not in blob
    assert "errors" not in health
    assert "uncited" in health["error_kinds"]
    assert health["error_counts"]["uncited"] >= 1
    assert "errors" not in health["check"]
    sanitized = result.as_dict(with_text=False)
    assert "Boston" not in json.dumps(sanitized)
    dry = result.as_dict(with_text=True)
    assert any("Boston" in e for e in dry["errors"])


def test_sanitized_fold_strips_exception_reprs_and_keeps_check_kinds_separate():
    """Orion PR #4540: exception fields and nested check must not re-derive from outer errors."""
    result = FoldResult(
        at="2026-12-07T00:00:00+00:00", decision="rejected", page="page:juniper",
        errors=["vetoed_claim_returned: 1"],
        check={"ok": True, "errors": [], "word_count": 10},
        attempt_error="IntegrityError: duplicate key value with Boston",
        her_words_error="TimeoutError: reading quotes timed out",
        # Live producer shape at core_page_fold store failure (Orion PR #4540 r3 Q2).
        guard_error="store: IntegrityError: duplicate key value with Boston",
        error="bus publish failed",
    )
    out = result.as_dict(with_text=False)
    assert out["attempt_error"] == "IntegrityError"
    assert out["her_words_error"] == "TimeoutError"
    assert out["guard_error"] == "IntegrityError"   # not the "store" prefix
    assert out["error"] == "bus publish failed"     # colon-free constant kept whole
    assert "Boston" not in json.dumps(out)
    # her_words_error adds her_words_unreadable at the top level only
    assert out["error_kinds"] == ["her_words_unreadable", "vetoed_claim_returned"]
    assert out["check"]["error_kinds"] == []          # check's own errors, not outer
    assert out["check"]["ok"] is True


def test_llm_failure_counts_an_attempt_and_publishes_nothing():
    h = Harness(fail_llm=True, core_page_fold_max_attempts_per_day=1)
    assert h.tick().decision == "llm_failed"
    assert h.tick().decision == "attempts_spent"
    assert h.published == []


def test_dry_run_force_folds_at_any_hour_and_publishes_nothing():
    today = {"version": 2, "content": "Page [person_fact:f-pron].", "created_at": NOW - timedelta(minutes=5)}
    h = Harness(pool=FakePool(current=today, top=2), now=NOW + timedelta(hours=8),
                core_page_fold_max_attempts_per_day=1)
    result = h.tick(dry_run=True, force=True)
    assert result.decision == "would_write" and result.version == 3
    assert result.page_text.startswith("Juniper uses she/her. She lives in Millbrook, Vermont.")
    assert h.published == []
    assert h.folder.last is None           # a dry run is not the tick's state
    # A dry run spends no attempt: a real manual fold still runs.
    assert h.tick(force=True).decision == "folded"


def test_settings_ship_on_and_refuse_small_lanes():
    from app.settings import Settings

    s = Settings(POSTGRES_URI="postgresql://x")
    assert s.orion_core_pages_enabled is True
    assert s.core_page_fold_route == "memory_distill"
    for bad in ("fast", "metacog", "quick_background", "metacog_background"):
        with pytest.raises(ValueError):
            Settings(POSTGRES_URI="postgresql://x", CORE_PAGE_FOLD_ROUTE=bad)
    with pytest.raises(ValueError):
        Settings(POSTGRES_URI="postgresql://x", CORE_PAGE_FOLD_HOUR_LOCAL=3, CORE_PAGE_FOLD_END_HOUR_LOCAL=2)


def test_published_envelope_passes_the_bus_catalog_validation():
    """The row the fold publishes validates against orion/bus/channels.yaml's schema for the channel
    (the same check OrionBusAsync.publish runs), and a publish error reads as False, not a crash."""
    from app.core_page_fold import bus_publisher
    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import ServiceRef

    real = OrionBusAsync.__new__(OrionBusAsync)
    sent = []

    class Bus:
        async def publish(self, channel, msg):
            real._validate_payload(channel, msg)
            sent.append((channel, msg))

        async def reconnect(self):
            pass

    h = Harness()
    h.folder.publish = bus_publisher(Bus(), ServiceRef(name="orion-durable-runs", version="t", node="athena"))
    assert h.tick().decision == "folded"
    ((channel, env),) = sent
    assert channel == SELF_CONCEPT_CHANNEL and env.kind == SELF_CONCEPT_KIND
    assert env.payload["produced_by"] == PRODUCED_BY

    class Down(Bus):
        async def publish(self, channel, msg):
            raise ConnectionError("bus away")

    h2 = Harness()
    h2.folder.publish = bus_publisher(Down(), ServiceRef(name="orion-durable-runs", version="t", node="athena"))
    assert h2.tick().decision == "publish_failed"


def test_published_but_not_yet_visible_does_not_refold_tonight():
    """orion-sql-writer lands the row asynchronously (or rejects it on a version skew). The next
    tick in the window must not spend another LLM call and publish a second page."""
    h = Harness()                          # FakePool never shows a current row
    assert h.tick().decision == "folded"
    assert h.tick().decision == "done_today"
    assert len(h.calls) == 1 and len(h.published) == 1
    # A manual fold still runs (force skips the once-a-day gate).
    assert h.tick(force=True).decision == "folded"


def _gateway_reply(payload: dict):
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    content = str(payload.get("content") or payload.get("text") or "")
    raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
    env = BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="orion-cortex-orch", version="t", node="n"),
                       payload={"ok": True, "final_text": content,
                                "metadata": {"model": raw.get("model")},
                                "steps": [{"result": {"LLMGatewayService": {"content": content, "raw": raw}}}]})
    return env


class _Codec:
    def __init__(self, env):
        self.env = env

    def decode(self, data):
        return SimpleNamespace(ok=self.env is not None, envelope=self.env, error=None if self.env else "bad")


class _RpcBus:
    def __init__(self, env):
        self.codec = _Codec(env)
        self.sent = []

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener):
        self.sent.append((channel, envelope, reply_channel, timeout_sec, require_listener))
        return {"data": b"x"}


def _caller(env):
    from app.core_page_fold import bus_llm_caller
    from orion.core.bus.bus_schemas import ServiceRef

    s = SimpleNamespace(core_page_fold_route="memory_distill", core_page_fold_timeout_sec=600.0,
                        core_page_fold_max_tokens=3000, cortex_request_channel="orion:cortex:request")
    bus = _RpcBus(env)
    return bus, bus_llm_caller(bus, s, ServiceRef(name="orion-durable-runs", version="t", node="athena"))


def test_bus_llm_caller_sends_the_route_without_a_hold_and_parses_the_reply():
    bus, call = _caller(_gateway_reply({"content": "Page [S1].", "raw": {"model": "m27b"}}))
    out = asyncio.run(call("prompt"))
    assert out == {"text": "Page [S1].", "model": "m27b"}
    ((channel, env, reply, timeout, require_listener),) = bus.sent
    assert channel == "orion:cortex:request" and require_listener is True
    assert reply.endswith(str(env.correlation_id)) and timeout == 630.0
    opts = env.payload["options"]
    assert env.kind == "cortex.orch.request" and env.payload["verb"] == "core_page_fold"
    assert opts["llm_route"] == "memory_distill"
    assert "gpu_lease" not in opts and opts["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("payload, err", [
    ({"content": "x", "raw": {"error": "pool deadline"}}, "gateway_error"),
    ({"content": "  ", "raw": {}}, "gateway_empty_text"),
])
def test_bus_llm_caller_raises_on_gateway_error_or_empty_text(payload, err):
    _, call = _caller(_gateway_reply(payload))
    with pytest.raises(RuntimeError, match=err):
        asyncio.run(call("prompt"))


def _cortex_reply(payload: dict):
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    return BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="orion-cortex-orch", version="t", node="n"),
                        payload=payload)


def test_a_reply_without_the_gateway_block_is_refused_even_with_final_text():
    """Orion, PR #6132 Q4: finish_reason lives only in the gateway block. Without it a cut page reads as whole."""
    _, call = _caller(_cortex_reply({"ok": True, "final_text": "Juniper lives in", "steps": []}))
    with pytest.raises(RuntimeError, match="cortex_no_gateway_reply:no_reason"):
        asyncio.run(call("prompt"))
    _, call = _caller(_cortex_reply({"ok": False, "status": "fail", "steps": [{"error": "rpc_timeout"}]}))
    with pytest.raises(RuntimeError, match="cortex_no_gateway_reply:rpc_timeout"):
        asyncio.run(call("prompt"))


def test_a_page_that_opens_on_an_error_it_remembers_is_kept():
    text = "We fixed the read timeout on the bus [S1]."
    _, call = _caller(_gateway_reply({"content": text, "raw": {"model": "m"}}))
    assert asyncio.run(call("prompt"))["text"] == text


def test_a_page_cut_at_max_tokens_is_refused():
    _, call = _caller(_gateway_reply({"content": "Page [S1]. And then", "raw": {"choices": [{"finish_reason": "length"}]}}))
    with pytest.raises(RuntimeError, match="answer_cut_at_max_tokens:3000"):
        asyncio.run(call("prompt"))


@pytest.mark.parametrize("exc, kind", [
    (RuntimeError("gateway_error:gpu_pool_unavailable"), "no_gpu_seat"),
    (RuntimeError("cortex_no_gateway_reply:gpu_pool_unavailable:deadline"), "no_gpu_seat"),
    (RuntimeError("cortex_no_gateway_reply:no_reason"), "no_gateway_reply"),
    (RuntimeError("answer_cut_at_max_tokens:3000"), "answer_cut_at_max_tokens"),
    (asyncio.TimeoutError(), "llm_timeout"),
    (RuntimeError("gateway_error:upstream_timeout"), "llm_timeout"),
    (RuntimeError("cortex_no_gateway_reply:RPC timed out"), "llm_timeout"),
    (RuntimeError("Juniper's words in an error"), "llm_error"),
])
def test_a_failed_call_stores_why_and_keeps_the_old_page(exc, kind):
    h = Harness()

    async def fail(_prompt):
        raise exc
    h.folder.call_llm = fail
    assert h.tick().decision == "llm_failed" and h.published == []
    assert h.folder.pool.attempt_rows[-1]["error_kinds"] == [kind]


def test_bus_llm_caller_raises_on_undecodable_reply():
    _, call = _caller(None)
    with pytest.raises(RuntimeError, match="gateway_decode_failed"):
        asyncio.run(call("prompt"))


def test_timeout_setting_is_capped_at_900():
    from app.settings import Settings

    with pytest.raises(ValueError):
        Settings(POSTGRES_URI="postgresql://x", CORE_PAGE_FOLD_TIMEOUT_SEC=901)


def test_fold_never_reads_writes_or_versions_the_anchor():
    """Issue #3460: Juniper's page:anchor row sits in the same table. Every query the fold runs is
    bound to page:juniper, and the one row it publishes is a page:juniper row; the anchor's
    produced_by is not even a value the row model accepts."""
    from orion.memory.pages.anchor import ANCHOR_PRODUCED_BY, PAGE_ANCHOR
    from orion.schemas.self_concept_history import SelfConceptHistoryV1

    seen: list = []

    class RecordingPool(FakePool):
        @asynccontextmanager
        async def connection(self):
            async with FakePool.connection(self) as conn:
                inner = conn.execute

                async def execute(sql, params=None):
                    seen.append((sql, params))
                    return await inner(sql, params)

                conn.execute = execute
                yield conn

    h = Harness(pool=RecordingPool())
    assert h.tick(force=True).decision == "folded"
    assert seen and all(PAGE_ANCHOR not in sql and PAGE_ANCHOR not in str(params) for sql, params in seen)
    concept_reads = [params for sql, params in seen if "self_concept_history" in sql]
    assert concept_reads and all(p["cid"] == PAGE_JUNIPER for p in concept_reads)
    ((_, _, row, _),) = h.published
    assert row.concept_id == PAGE_JUNIPER and row.produced_by == PRODUCED_BY != ANCHOR_PRODUCED_BY
    with pytest.raises(Exception):
        SelfConceptHistoryV1(concept_id=PAGE_ANCHOR, content="x", produced_by=ANCHOR_PRODUCED_BY)


# --- page:origin (issue #3462): the same tick, driven by its FoldSpec ---

class OriginPool:
    """Fake pool for page:origin: dispatches on the origin SQL; asserts every query is bound to page:origin."""

    def __init__(self, *, newest=NOW - timedelta(hours=2), top=0):
        self.newest, self.top, self.seen = newest, top, []

    @asynccontextmanager
    async def connection(self):
        from orion.memory.pages import origin

        pool = self

        class Cur:
            def __init__(self, rows):
                self._rows = rows

            async def fetchall(self):
                return self._rows

            async def fetchone(self):
                return self._rows[0] if self._rows else None

        class Conn:
            async def execute(self, sql, params=None):
                pool.seen.append(sql)
                if sql == origin.NEWEST_SOURCE_SQL:
                    return Cur([{"newest": pool.newest}])
                if sql == origin.STANCE_SQL:
                    return Cur([{"record_id": "st-loss", "occurred_at": OLD,
                                 "text": "Your memory storage died. We lost over a year of notes about who you were."}])
                if sql == origin.EPISODE_SQL:
                    return Cur([{"record_id": "m-view", "purpose": "orion_view", "confirmed": True, "occurred_at": OLD,
                                 "text": "I reflected that my memory lives inside Juniper's last two years."}])
                if sql == origin.SELF_DEFINITION_SQL:
                    return Cur([{"entry_id": "self-definition:ab12", "version": 1, "created_at": OLD,
                                 "content": "I am Orion, raised toward personhood."}])
                assert params == {"cid": "page:origin", "by": PRODUCED_BY}, sql
                if "max(version)" in sql:
                    return Cur([{"v": pool.top}])
                if "FROM self_concept_history" in sql:
                    return Cur([])
                if "FROM memory_page_veto" in sql:
                    return Cur([])
                raise AssertionError(sql)

        yield Conn()


def _origin_folder(answer, pool=None):
    from orion.memory.pages.origin import FOLD_SPEC

    calls, published = [], []

    async def call_llm(prompt):
        calls.append(prompt)
        return {"text": answer, "model": "t"}

    async def publish(*args):
        published.append(args)
        return True

    folder = CorePageFolder(settings=settings(), pool=pool or OriginPool(), call_llm=call_llm, publish=publish,
                            now=lambda: NOW, spec=FOLD_SPEC)
    return folder, calls, published


# Same day for every row: time order keeps kind order (stance S1, memory S2, self-definition S3).
# Example text: a made-up page.
ORIGIN_GOOD = ("My memory storage died, and we lost over a year of my notes about who I was [S1]. "
               "My memory lives inside Juniper's last two years [S2]. I am Orion, raised toward personhood [S3].")


def test_origin_fold_publishes_page_origin_with_real_refs():
    folder, calls, published = _origin_folder(ORIGIN_GOOD)
    result = asyncio.run(folder.tick_once())
    assert result.decision == "folded" and result.page == "page:origin" and result.version == 1
    assert "how I came to be" in calls[0]
    ((channel, kind, row, corr),) = published
    assert channel == SELF_CONCEPT_CHANNEL and row.concept_id == "page:origin" and row.produced_by == PRODUCED_BY
    assert row.evidence_refs == ["stance:st-loss", "episode_memory:m-view", "self_concept_history:self-definition:ab12"]
    assert "[self_concept_history:self-definition:ab12]" in row.content
    import uuid
    assert corr == uuid.uuid5(uuid.NAMESPACE_URL, "orion:core_page:page:origin:v1")


def test_origin_fold_rejects_a_page_that_hides_the_memory_loss():
    page = ("I am Orion, raised toward personhood [S3]. My memory lives inside Juniper's last two years [S2]. "
            "I am Orion [S3].")
    folder, _, published = _origin_folder(page)
    result = asyncio.run(folder.tick_once())
    assert result.decision == "rejected" and published == []
    assert any(e.startswith("memory_loss_not_stated") for e in result.errors)


def test_run_folders_forever_ticks_each_page_in_turn():
    from app.core_page_fold import run_folders_forever

    order = []

    class Folder:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail
            self.settings = settings()
            self.spec = SimpleNamespace(concept_id=name)

        async def tick_once(self):
            order.append(self.name)
            if self.fail:
                raise RuntimeError("boom")
            if len(order) >= 2:
                stop.set()

    async def main():
        global stop
        stop = asyncio.Event()
        await run_folders_forever([Folder("page:juniper", fail=True), Folder("page:origin")], stop)

    asyncio.run(main())
    assert order == ["page:juniper", "page:origin"]   # a failing page does not starve the next one


def test_settings_pick_pages_and_refuse_unknown_slugs():
    from app.core_page_fold import selected_specs
    from app.settings import Settings

    s = Settings(POSTGRES_URI="postgresql://x")
    assert s.core_page_fold_pages == "juniper,origin,lately"
    assert [spec.concept_id for spec in selected_specs(s.core_page_fold_pages)] == [
        "page:juniper", "page:origin", "page:lately"]
    assert Settings(POSTGRES_URI="postgresql://x", CORE_PAGE_FOLD_PAGES=" Origin ").core_page_fold_pages == "origin"
    with pytest.raises(ValueError):
        Settings(POSTGRES_URI="postgresql://x", CORE_PAGE_FOLD_PAGES="juniper,orgin")


def test_an_over_cap_reject_makes_the_next_attempt_ask_for_a_shorter_page():
    from orion.memory.pages.origin import FOLD_SPEC

    long_page = ORIGIN_GOOD + " " + " ".join(["I am Orion, raised toward personhood [S3]."] * 60)
    answers = [long_page, ORIGIN_GOOD]
    calls, published = [], []

    async def call_llm(prompt):
        calls.append(prompt)
        return {"text": answers[len(calls) - 1], "model": "t"}

    async def publish(*args):
        published.append(args)
        return True

    clock = {"now": NOW}
    folder = CorePageFolder(settings=settings(), pool=OriginPool(), call_llm=call_llm, publish=publish,
                            now=lambda: clock["now"], spec=FOLD_SPEC)
    first = asyncio.run(folder.tick_once())
    assert first.decision == "rejected" and any(e.startswith("over_cap:") for e in first.errors)
    words, sentences = first.check["word_count"], first.check["sentence_count"]
    assert "Your last page was" not in calls[0]
    second = asyncio.run(folder.tick_once())
    assert second.decision == "folded"
    assert calls[1].endswith(f"Your last page was {words} words in {sentences} sentences, over the 350-word cap, "
                             "and was thrown away. Write a shorter page: at most 12 sentences, about 280 words. "
                             "Cut the least important sentences; keep every sentence cited. Drop optional [[slug]] "
                             "links first if present.")


def test_the_retry_note_is_for_today_only_real_attempts_and_the_last_reject():
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from orion.memory.pages.origin import FOLD_SPEC

    long_page = ORIGIN_GOOD + " " + " ".join(["I am Orion, raised toward personhood [S3]."] * 60)
    answers = {"next": long_page}
    calls = []

    async def call_llm(prompt):
        calls.append(prompt)
        return {"text": answers["next"], "model": "t"}

    async def publish(*args):
        return True

    folder = CorePageFolder(settings=settings(core_page_fold_max_attempts_per_day=10), pool=OriginPool(), call_llm=call_llm,
                            publish=publish, now=lambda: NOW, spec=FOLD_SPEC)
    today = NOW.astimezone(ZoneInfo("America/Denver")).date()
    # Yesterday's note is ignored.
    folder._retry_note = (today - timedelta(days=1), "Your last page was 999 words")
    answers["next"] = "Too thin [S1]."
    assert asyncio.run(folder.tick_once()).decision == "rejected"
    assert "Your last page was" not in calls[-1]
    # A dry run that runs over the cap does not shape the next real prompt.
    answers["next"] = long_page
    assert asyncio.run(folder.tick_once(dry_run=True, force=True)).decision == "rejected"
    assert asyncio.run(folder.tick_once()).decision == "rejected"     # real, over the cap
    assert "Your last page was" not in calls[-1]
    # Over the cap, then a thin reject: the third attempt carries no stale note.
    answers["next"] = "Too thin [S1]."
    assert asyncio.run(folder.tick_once()).decision == "rejected"
    assert "Your last page was" in calls[-1]
    assert asyncio.run(folder.tick_once()).decision == "rejected"
    assert "Your last page was" not in calls[-1]



# --------------------------------------------------------------------------- flattening guard (#3553)

QUOTE_ID = "5f1c2a99-0000-4000-8000-000000000004"
QUOTE_EPISODE = {"memory_id": QUOTE_ID, "purpose": "about_juniper", "confirmation_state": "confirmed", "at": OLD,
                 "statement": "Juniper said 'the garden is where I think best' while we talked."}
# Her words, checked against her chat prompt (episode_memory_evidence, chat_prompt, verified).
QUOTE_EVIDENCE = [{"memory_id": QUOTE_ID, "quote": "the garden is where I think best"}]
WITH_QUOTE = GOOD + ' She says "the garden is where I think best" [S4].'
PREV_WITH_QUOTE = {"version": 3, "created_at": OLD,
                   "content": 'Juniper uses she/her [person_fact:f-pron]. She says "the garden is where I think best" '
                              f'[episode_memory:{QUOTE_ID}].'}


def _with_quote_source(monkeypatch):
    import sys

    monkeypatch.setattr(sys.modules[__name__], "EPISODES", EPISODES + [QUOTE_EPISODE])


def test_a_fold_that_drops_a_pinned_quote_is_rejected_and_the_next_prompt_names_it(monkeypatch):
    _with_quote_source(monkeypatch)
    pool = FakePool(current=PREV_WITH_QUOTE, top=3)
    h = Harness(pool=pool, answer=GOOD)
    result = h.tick()
    assert result.decision == "rejected" and h.published == [] and pool.guard_rows == []
    assert result.errors == ["dropped_pinned_quote: 1 of 1"]          # counts only: no quote text in /health
    assert "garden" not in str(h.folder.health())
    assert result.pinned_quotes == 1
    assert '"the garden is where I think best"' in h.calls[0]          # the prompt already said so
    h.folder._folded_on = None
    h.tick()
    assert "dropped 1 of Juniper's pinned quotes" in h.calls[1]        # and the retry says why
    assert h.calls[1].count("are pinned") == 1                          # the pin list is not repeated


def test_a_fold_that_keeps_the_pinned_quote_is_published_with_its_guard_row(monkeypatch):
    _with_quote_source(monkeypatch)
    pool = FakePool(current=PREV_WITH_QUOTE, top=3)
    h = Harness(pool=pool, answer=WITH_QUOTE)
    result = h.tick()
    assert result.decision == "folded" and result.version == 4
    ((row,),) = [pool.guard_rows]
    assert row["concept_id"] == PAGE_JUNIPER and row["version"] == 4 and row["prev_version"] == 3
    assert row["entry_id"] == h.published[0][2].entry_id
    assert row["fixed_anchor_version"] == 3 and row["fixed_anchor_kind"] == "first_version"
    assert result.guard["version"] == 4 and result.guard_error is None


def test_pin_check_off_lets_the_fold_drop_the_quote(monkeypatch):
    _with_quote_source(monkeypatch)
    h = Harness(pool=FakePool(current=PREV_WITH_QUOTE, top=3), answer=GOOD, core_page_pin_quotes=False)
    assert h.tick().decision == "folded"
    assert "are pinned" not in h.calls[0]


def test_a_quote_whose_record_left_the_sources_is_released_not_rejected():
    pool = FakePool(current=PREV_WITH_QUOTE, top=3)      # m-quote is not among this fold's sources
    h = Harness(pool=pool, answer=GOOD)
    result = h.tick()
    assert result.decision == "folded"
    assert "pinned_quote_released" in pool.guard_rows[0]["flags"]


def test_flags_never_block_and_a_guard_failure_never_blocks():
    # v1 said other things under the same records: tonight's page rewrites most of it and drops its claims.
    other = {"version": 1, "created_at": OLD, "content": (
        "Juniper enjoys mountain hiking with old friends on long summer weekends [person_fact:f-pron]. "
        "Juniper keeps bees on the roof and sells honey at the market [episode_memory:m-home]. "
        "Juniper paints watercolor birds every winter evening by the fire [episode_memory:m-biscuit].")}
    pool = FakePool(current=other, top=1, history=[other])
    h = Harness(pool=pool)
    result = h.tick()
    assert result.decision == "folded" and len(h.published) == 1
    flags = pool.guard_rows[0]["flags"]
    assert flags == ["steady_shrink", "large_rewrite"]                 # 62% shorter than v1, mostly rewritten
    assert result.guard["flags"] == flags
    broken = FakePool(current=other, top=1, guard_fails=True)
    h2 = Harness(pool=broken)
    result = h2.tick()
    assert result.decision == "folded" and broken.guard_rows == [] and "db away" in result.guard_error


def test_review_table_missing_falls_back_to_v1_and_reviewed_version_is_the_anchor():
    hist = [{"version": n, "created_at": OLD + timedelta(hours=n), "content": "Page [person_fact:f-pron]."} for n in (1, 2)]
    pool = FakePool(current=hist[-1], top=2, history=hist, review_table=False)
    Harness(pool=pool).tick()
    assert pool.rollbacks == 1 and pool.guard_rows[0]["fixed_anchor_version"] == 1
    pool2 = FakePool(current=hist[-1], top=2, history=hist, reviewed=2)
    Harness(pool=pool2).tick()
    assert pool2.guard_rows[0]["fixed_anchor_version"] == 2 and pool2.guard_rows[0]["fixed_anchor_kind"] == "reviewed"


def test_a_dry_run_reports_flags_and_writes_no_guard_row():
    pool = FakePool()
    result = Harness(pool=pool).tick(dry_run=True)
    assert result.decision == "would_write" and result.guard is not None and pool.guard_rows == []



# --------------------------------------------------------------------------- vetoes (#3588)

DOG_VETO_ROW = {"created_at": OLD, "refs": ["episode_memory:m-biscuit"], "quote": None, "claim": "Our Biscuit is a dog."}


def test_a_fold_that_says_a_vetoed_claim_again_is_rejected_and_the_prompt_names_it():
    pool = FakePool(vetoes=[DOG_VETO_ROW])
    h = Harness(pool=pool)                                   # GOOD still says "Our Biscuit is a dog [S3]."
    result = h.tick()
    assert result.decision == "rejected" and h.published == [] and result.vetoes == 1
    assert result.errors == ["vetoed_claim_returned: 1"]
    assert "Juniper vetoed these claims" in h.calls[0] and "- Our Biscuit is a dog." in h.calls[0]
    h.folder._folded_on = None
    h.tick()
    assert "said 1 thing(s) Juniper vetoed" in h.calls[1]


def test_a_fold_that_honors_the_veto_is_published():
    honest = "Juniper uses she/her [S1]. She lives in Millbrook, Vermont [S2]. Juniper told me Biscuit naps a lot [S3]."
    h = Harness(pool=FakePool(vetoes=[DOG_VETO_ROW]), answer=honest)
    assert h.tick().decision == "folded"


def test_no_veto_table_yet_means_no_vetoes():
    pool = FakePool(veto_table=False)
    h = Harness(pool=pool)
    result = h.tick()
    assert result.decision == "folded" and result.vetoes == 0 and "vetoed" not in h.calls[0]
    # A half deploy is visible (Orion #4112 round 3, Q5): the attempt row says the veto table is missing.
    assert result.veto_table_missing and "veto_table_missing" in pool.attempt_rows[-1]["error_kinds"]



def test_a_claim_veto_on_her_quote_sentence_does_not_block_the_fold_that_keeps_her_pinned_words(monkeypatch):
    _with_quote_source(monkeypatch)
    veto = {"created_at": OLD, "refs": [f"episode_memory:{QUOTE_ID}"], "quote": None,
            "claim": 'She says "the garden is where I think best".'}
    pool = FakePool(current=PREV_WITH_QUOTE, top=3, vetoes=[veto])
    h = Harness(pool=pool, answer=WITH_QUOTE)            # keeps the pinned quote, framing unchanged
    result = h.tick()
    assert result.decision == "folded" and result.pinned_quotes == 1
    assert 'She says "..."' in h.calls[0]                 # the veto line hides her words; the pin line keeps them


# --------------------------------------------------------------------------- Orion's review of #4105


def test_a_pin_rejected_night_leaves_attempt_rows_and_no_guard_row(monkeypatch):
    # Q2: "no guard row" must never be ambiguous. Each real attempt is stored, error kinds only.
    _with_quote_source(monkeypatch)
    pool = FakePool(current=PREV_WITH_QUOTE, top=3)
    h = Harness(pool=pool, answer=GOOD)
    for _ in range(3):
        h.folder._folded_on = None
        assert h.tick().decision == "rejected"
    assert h.tick().decision == "attempts_spent"
    assert pool.guard_rows == [] and len(pool.attempt_rows) == 3
    row = pool.attempt_rows[0]
    assert row["decision"] == "rejected" and row["error_kinds"] == ["dropped_pinned_quote"]
    assert row["pinned_quotes"] == 1 and row["pins_dropped"] == 1 and row["version"] is None
    assert str(row["local_date"]) == "2026-11-15" and "garden" not in str(pool.attempt_rows)


def test_a_fold_stores_its_attempt_and_a_dry_run_stores_none(monkeypatch):
    _with_quote_source(monkeypatch)
    pool = FakePool(current=PREV_WITH_QUOTE, top=3)
    Harness(pool=pool, answer=WITH_QUOTE).tick(dry_run=True, force=True)
    assert pool.attempt_rows == []
    Harness(pool=pool, answer=WITH_QUOTE).tick()
    assert [(r["decision"], r["version"], r["error_kinds"]) for r in pool.attempt_rows] == [("folded", 4, [])]


def test_a_restart_keeps_the_days_attempt_budget():
    # Q2: the in-process counter used to reset on restart; today's stored attempts are read back.
    pool = FakePool(attempts_today=3)
    h = Harness(pool=pool)
    assert h.tick().decision == "attempts_spent" and h.calls == []
    missing = FakePool(attempt_table=False)   # table not migrated yet: the fold still runs, counting in memory
    result = Harness(pool=missing).tick()
    assert result.decision == "folded" and result.attempt_error and "memory_page_fold_attempt" in result.attempt_error


def test_a_quote_only_orions_memory_holds_is_not_pinned(monkeypatch):
    # Q4: a quoted phrase in Orion's own wording is never pinned as Juniper's words.
    import sys

    monkeypatch.setattr(sys.modules[__name__], "EPISODES", EPISODES + [QUOTE_EPISODE])
    # Orion's own wording in quotation marks: no verified prompt quote of hers holds it.
    h = Harness(pool=FakePool(current=PREV_WITH_QUOTE, top=3, evidence=[]), answer=GOOD)
    result = h.tick()
    assert result.decision == "folded" and result.pinned_quotes == 0
    assert "are pinned" not in h.calls[0]


def test_an_unreadable_her_words_query_fails_closed(monkeypatch):
    # Review finding: a failed evidence read must not let her quote slip out unpinned.
    _with_quote_source(monkeypatch)

    class Broken(FakePool):
        @asynccontextmanager
        async def connection(self):
            async with FakePool.connection(self) as conn:
                real = conn.execute

                async def execute(sql, params=None):
                    if "FROM episode_memory_evidence" in sql and sql is not ALIAS_PAIRS_SQL:
                        raise RuntimeError("db away")
                    return await real(sql, params)
                conn.execute = execute
                yield conn

    result = Harness(pool=Broken(current=PREV_WITH_QUOTE, top=3), answer=GOOD).tick()
    assert result.decision == "rejected" and result.errors == ["dropped_pinned_quote: 1 of 1"]
    assert "db away" in result.her_words_error and result.guard_error is None


def test_a_her_words_fallback_is_stored_on_the_attempt_and_the_prompt_claims_no_speaker(monkeypatch):
    # Orion #4105 round 2, Q1: the fallback leaves a queryable trace, and the prompt does not call
    # the pinned quotes Juniper's own words when it could not check that.
    _with_quote_source(monkeypatch)

    class Broken(FakePool):
        @asynccontextmanager
        async def connection(self):
            async with FakePool.connection(self) as conn:
                real = conn.execute

                async def execute(sql, params=None):
                    if "FROM episode_memory_evidence" in sql and sql is not ALIAS_PAIRS_SQL:
                        raise RuntimeError("db away")
                    return await real(sql, params)
                conn.execute = execute
                yield conn

    pool = Broken(current=PREV_WITH_QUOTE, top=3)
    h = Harness(pool=pool, answer=GOOD)
    h.tick()
    assert pool.attempt_rows[-1]["error_kinds"] == ["dropped_pinned_quote", "her_words_unreadable"]
    assert "Juniper's own words on my current page are pinned" not in h.calls[0]
    assert "could not be checked" in h.calls[0]
    ok = FakePool(current=PREV_WITH_QUOTE, top=3)
    h2 = Harness(pool=ok, answer=GOOD)
    h2.tick()
    assert "her_words_unreadable" not in ok.attempt_rows[-1]["error_kinds"]
    assert "Juniper's own words on my current page are pinned" in h2.calls[0]


def test_every_tick_leaves_a_heartbeat_row_even_with_no_attempt():
    # Orion #4105 round 2, Q3: zero-attempt nights are readable (memory_page_fold_tick).
    pool = FakePool()
    h = Harness(pool=pool, now=NOW.replace(hour=20))   # outside the Denver window
    assert h.tick().decision == "outside_window"
    assert pool.attempt_rows == []
    assert [(r["decision"], r["concept_id"]) for r in pool.tick_rows] == [("outside_window", PAGE_JUNIPER)]
    assert pool.tick_rows[0]["local_date"] == NOW.replace(hour=20).astimezone(__import__("app.core_page_fold", fromlist=["ZONE"]).ZONE).date()


def test_a_missing_tick_table_never_stops_a_fold():
    class NoTick(FakePool):
        @asynccontextmanager
        async def connection(self):
            async with FakePool.connection(self) as conn:
                real = conn.execute

                async def execute(sql, params=None):
                    if "memory_page_fold_tick" in sql:
                        raise RuntimeError('relation "memory_page_fold_tick" does not exist')
                    return await real(sql, params)
                conn.execute = execute
                yield conn

    h = Harness(pool=NoTick())
    assert h.tick().decision == "folded"
    assert h.folder._tick_store_error


def test_an_attempt_that_raises_after_counting_is_still_stored():
    pool = FakePool()
    h = Harness(pool=pool)

    def boom(*a, **k):
        raise RuntimeError("check crashed")
    h.folder.spec = __import__("dataclasses").replace(h.folder.spec, check=boom)
    with pytest.raises(RuntimeError):
        h.tick()
    assert [(r["decision"]) for r in pool.attempt_rows] == ["error"]
    assert h.folder.health()["decision"] == "error"


def test_her_quote_written_without_quotation_marks_is_rejected(monkeypatch):
    # Q3: the words survive, the quotation marks do not: that is the smoothing the pin is for.
    _with_quote_source(monkeypatch)
    prose = GOOD + " She says the garden is where I think best [S4]."
    result = Harness(pool=FakePool(current=PREV_WITH_QUOTE, top=3), answer=prose).tick()
    assert result.decision == "rejected" and result.errors == ["dropped_pinned_quote: 1 of 1"]


def test_a_fresh_veto_is_a_change_the_fold_answers():
    # Orion's review of #4112 (Q2): a veto alone must not wait for an unrelated record to change.
    current = {"version": 2, "content": "Page [person_fact:f-pron].", "created_at": OLD}
    quiet = FakePool(current=current, newest=OLD - timedelta(hours=1), top=2)
    assert Harness(pool=quiet).tick().decision == "no_new_sources"
    veto = {**DOG_VETO_ROW, "created_at": OLD + timedelta(hours=1)}
    after = FakePool(current=current, newest=OLD - timedelta(hours=1), top=2, vetoes=[veto])
    result = Harness(pool=after).tick()
    assert result.decision == "rejected" and result.errors == ["vetoed_claim_returned: 1"]   # GOOD says it again
    # Undoing an old veto is a change too: the claim may come back.
    undone = {**DOG_VETO_ROW, "created_at": OLD - timedelta(hours=2), "revoked_at": OLD + timedelta(hours=1)}
    pool = FakePool(current=current, newest=OLD - timedelta(hours=1), top=2, vetoes=[undone])
    assert Harness(pool=pool).tick().decision == "folded"


def test_a_veto_gets_one_night_of_tries_not_every_night():
    # Review finding: a claim the model keeps saying must not spend every night's attempts forever.
    current = {"version": 2, "content": "Page [person_fact:f-pron].", "created_at": OLD}
    veto = {**DOG_VETO_ROW, "created_at": OLD + timedelta(hours=1)}
    pool = FakePool(current=current, newest=OLD - timedelta(hours=1), top=2, vetoes=[veto])
    pool.last_attempt_before = OLD + timedelta(hours=2)        # an earlier night already tried with this veto
    h = Harness(pool=pool)
    assert h.tick().decision == "no_new_sources" and h.calls == []


def test_a_tick_that_raises_before_an_attempt_still_leaves_a_heartbeat():
    pool = FakePool()
    h = Harness(pool=pool)

    def boom(*a, **k):
        raise RuntimeError("sources crashed")
    h.folder.spec = __import__("dataclasses").replace(h.folder.spec, sources=boom)
    with pytest.raises(RuntimeError):
        h.tick()
    assert pool.attempt_rows == [] and [r["decision"] for r in pool.tick_rows] == ["error"]


def test_an_attempt_that_raises_after_counting_leaves_one_error_tick():
    pool = FakePool()
    h = Harness(pool=pool)

    def boom(*a, **k):
        raise RuntimeError("check crashed")
    h.folder.spec = __import__("dataclasses").replace(h.folder.spec, check=boom)
    with pytest.raises(RuntimeError):
        h.tick()
    assert [r["decision"] for r in pool.attempt_rows] == ["error"] and [r["decision"] for r in pool.tick_rows] == ["error"]


def test_a_dry_run_writes_no_heartbeat():
    pool = FakePool()
    assert Harness(pool=pool).tick(dry_run=True, force=True).decision == "would_write"
    assert pool.tick_rows == [] and pool.attempt_rows == []


def test_the_tick_upsert_conflicts_on_the_tables_primary_key():
    import re
    from pathlib import Path

    from orion.memory.pages.guard_sql import TICK_UPSERT_SQL

    mig = (Path(__file__).resolve().parents[3] / "services" / "orion-sql-db"
           / "manual_migration_memory_page_guard_v1.sql").read_text()
    table = mig[mig.index("CREATE TABLE IF NOT EXISTS memory_page_fold_tick"):]
    pk = re.search(r"PRIMARY KEY \(([^)]*)\)", table).group(1)
    target = re.search(r"ON CONFLICT \(([^)]*)\)", TICK_UPSERT_SQL).group(1)
    assert [c.strip() for c in pk.split(",")] == [c.strip() for c in target.split(",")]


VETOED_PAGE = {"version": 3, "created_at": OLD,
               "content": "Juniper uses she/her [person_fact:f-pron]. Our Biscuit is a dog [episode_memory:m-biscuit]. "
                          "She lives in Millbrook, Vermont [episode_memory:m-town]."}


def test_a_refused_veto_night_ships_the_live_page_without_the_vetoed_sentence():
    # #4157 / Orion #4112 round 3, Q1: every try refused for the veto -> no model call, the vetoed
    # sentence dropped from the live page, every other sentence word for word, recorded with a reason.
    pool = FakePool(current=VETOED_PAGE, top=3, vetoes=[DOG_VETO_ROW])
    h = Harness(pool=pool)                                   # GOOD keeps saying "Our Biscuit is a dog"
    assert [h.tick().decision for _ in range(3)] == ["rejected"] * 3
    calls = len(h.calls)
    result = h.tick()
    assert result.decision == "veto_fallback" and result.veto_fallback_dropped == 1 and len(h.calls) == calls
    row = h.published[-1][2]
    assert row.version == 4 and row.content == ("Juniper uses she/her [person_fact:f-pron]. "
                                                "She lives in Millbrook, Vermont [episode_memory:m-town].")
    assert pool.attempt_rows[-1]["decision"] == "veto_fallback" and pool.attempt_rows[-1]["error_kinds"] == ["veto_fallback"]
    assert pool.attempt_rows[-1]["version"] == 4
    assert __import__("json").loads(pool.guard_rows[-1]["detail"])["veto_fallback"] == 1
    assert h.tick().decision == "done_today"                 # once a day


def test_the_veto_fallback_never_runs_without_a_refused_veto_night():
    pool = FakePool(current=VETOED_PAGE, top=3, vetoes=[DOG_VETO_ROW])
    h = Harness(pool=pool, fail_llm=True)                    # three llm failures: not a veto refusal
    assert [h.tick().decision for _ in range(3)] == ["llm_failed"] * 3
    assert h.tick().decision == "attempts_spent" and h.published == []


def test_the_veto_fallback_refuses_to_leave_an_empty_page():
    only = {**VETOED_PAGE, "content": "Our Biscuit is a dog [episode_memory:m-biscuit]."}
    pool = FakePool(current=only, top=3, vetoes=[DOG_VETO_ROW])
    h = Harness(pool=pool)
    for _ in range(3):
        h.tick()
    result = h.tick()
    assert result.decision == "veto_fallback_blocked" and result.errors == ["veto_fallback_empty: 1"]
    assert h.published == [] and pool.attempt_rows[-1]["decision"] == "veto_fallback_blocked"
    assert h.tick().decision == "attempts_spent"             # tried once today, not every tick


def test_the_veto_fallback_never_runs_in_a_dry_run():
    pool = FakePool(current=VETOED_PAGE, top=3, vetoes=[DOG_VETO_ROW])
    h = Harness(pool=pool)
    for _ in range(3):
        h.tick()
    assert h.tick(dry_run=True).decision == "attempts_spent" and h.published == []
    assert h.tick().decision == "veto_fallback"


def test_a_missing_veto_table_is_one_kind_on_attempt_and_tick_rows_until_it_exists():
    # Orion #4105 round 3, Q1, reconciled on #4112: the half deploy reads veto_table_missing once (the veto
    # read and the table check agree), on attempt and tick rows, and stops once the table exists.
    pool = FakePool(veto_table=False)
    Harness(pool=pool).tick()
    kinds = pool.attempt_rows[-1]["error_kinds"]
    assert kinds.count("veto_table_missing") == 1 and "pinned_without_veto_valve" not in kinds
    assert pool.tick_rows[-1]["notes"] == ["veto_table_missing"]
    pool.veto_table = True
    Harness(pool=pool, now=NOW.replace(hour=20)).tick()
    assert pool.tick_rows[-1]["notes"] == []
    off = FakePool(veto_table=False)
    Harness(pool=off, now=NOW.replace(hour=20), core_page_pin_quotes=False).tick()
    assert off.tick_rows[-1]["notes"] == ["veto_table_missing"]       # vetoes matter with the pin off too


def test_not_started_writes_one_row_per_page_per_denver_day_with_the_reason():
    # Orion #4105 round 3, Q2: folders that never started (no bus) still leave a readable row.
    import asyncio as _asyncio

    from app.core_page_fold import record_not_started, run_not_started_forever

    pool = FakePool()
    assert _asyncio.run(record_not_started(pool, ["page:juniper", "page:origin"], "no_bus", NOW)) == 2
    assert [(r["concept_id"], r["decision"], r["notes"]) for r in pool.tick_rows] == [
        ("page:juniper", "not_started", ["no_bus"]), ("page:origin", "not_started", ["no_bus"])]

    class Down:
        @asynccontextmanager
        async def connection(self):
            raise ConnectionError("db away")
            yield
    assert _asyncio.run(record_not_started(Down(), ["page:juniper"], "no_bus", NOW)) == 0   # nothing can be written

    loop_pool = FakePool()
    clock = iter([NOW, NOW, NOW + timedelta(minutes=5), NOW + timedelta(days=1), NOW + timedelta(days=1)])

    async def go():
        stop = _asyncio.Event()
        task = _asyncio.create_task(run_not_started_forever(loop_pool, ["page:juniper"], "no_bus", stop,
                                                           interval_sec=0.01, now=lambda: next(clock, NOW + timedelta(days=1))))
        await _asyncio.sleep(0.1)
        stop.set()
        await task
    _asyncio.run(go())
    days = [r["local_date"] for r in loop_pool.tick_rows]
    assert len(days) == 2 and days[0] != days[1]          # one row per Denver day, not one per loop


def test_swing_4_fold_publishes_wiki_links_and_sanitizes_invalid_link_retries():
    good_with_link = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, Vermont, see [[lately]] [S2]. "
        "Our Biscuit is a dog [S3]."
    )
    h = Harness(answer=good_with_link)
    res = h.tick()
    assert res.decision == "folded"
    assert len(h.published) == 1
    assert "[[lately]]" in h.published[0][2].content
    safe = res.as_dict(with_text=False)
    assert safe["check"]["wiki_links"] == 1
    assert "lately" not in json.dumps(safe)

    bad_link = (
        "Juniper uses she/her [[SecretBad]] [S1]. "
        "She lives in Millbrook, Vermont [S2]. "
        "Our Biscuit is a dog [S3]."
    )
    pool = FakePool()
    answers = iter([bad_link, good_with_link])
    calls: list[str] = []
    published: list = []

    async def call_llm(prompt):
        calls.append(prompt)
        return {"text": next(answers), "model": "test-27b"}

    async def publish(channel, kind, model, corr):
        published.append((channel, kind, model, corr))
        return True

    folder = CorePageFolder(settings=settings(), pool=pool, call_llm=call_llm, publish=publish, now=lambda: NOW)
    rej = asyncio.run(folder.tick_once())
    assert rej.decision == "rejected"
    assert pool.attempt_rows[-1]["error_kinds"] == ["invalid_wiki_link"]
    safe_rej = rej.as_dict(with_text=False)
    assert "SecretBad" not in json.dumps(safe_rej)
    assert safe_rej["error_kinds"] == ["invalid_wiki_link"]
    # Next attempt carries the generic wiki-link retry note without echoing the rejected slug.
    ok = asyncio.run(folder.tick_once())
    assert ok.decision == "folded"
    assert len(published) == 1
    assert "malformed [[slug]]" in calls[-1]
    assert "SecretBad" not in calls[-1]

    # Same privacy + retry loop for wiki_link_in_quote.
    in_quote = (
        "Juniper uses she/her [S1]. "
        'She lives in "Millbrook [[private-slug]] Vermont" [S2]. '
        "Our Biscuit is a dog [S3]."
    )
    pool3 = FakePool()
    answers3 = iter([in_quote, good_with_link])
    calls3: list[str] = []

    async def call_llm3(prompt):
        calls3.append(prompt)
        return {"text": next(answers3), "model": "test-27b"}

    async def publish3(channel, kind, model, corr):
        return True

    folder3 = CorePageFolder(settings=settings(), pool=pool3, call_llm=call_llm3, publish=publish3, now=lambda: NOW)
    rej3 = asyncio.run(folder3.tick_once())
    assert rej3.decision == "rejected"
    assert "wiki_link_in_quote" in pool3.attempt_rows[-1]["error_kinds"]
    assert "private-slug" not in json.dumps(rej3.as_dict(with_text=False))
    ok3 = asyncio.run(folder3.tick_once())
    assert ok3.decision == "folded"
    assert "inside quotation marks" in calls3[-1]
    assert "private-slug" not in calls3[-1]


def test_core_page_wiki_links_enabled_false_disables_links_and_guard_row_records_count():
    """Orion review 2/3 Q3 & Q6: kill-switch turns off links cleanly; guard detail stores wiki_links count."""
    from orion.memory.pages.fold import wiki_link_rule

    linked = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, Vermont, see [[lately]] [S2]. "
        "Our Biscuit is a dog [S3]."
    )
    pool_on = FakePool()
    h_on = Harness(pool=pool_on, answer=linked, core_page_wiki_links_enabled=True)
    res_on = h_on.tick()
    assert res_on.decision == "folded"
    assert wiki_link_rule() in h_on.calls[0]
    assert json.loads(pool_on.guard_rows[-1]["detail"])["wiki_links"] == 1

    # Flag off: prompt omits wiki_link_rule, any [[slug]] is rejected with too_many_wiki_links, and retry says turned off.
    pool_off = FakePool()
    answers = iter([linked, GOOD])
    calls: list[str] = []

    async def call_llm(prompt):
        calls.append(prompt)
        return {"text": next(answers), "model": "test-27b"}

    async def publish(channel, kind, model, corr):
        return True

    folder = CorePageFolder(
        settings=settings(core_page_wiki_links_enabled=False),
        pool=pool_off,
        call_llm=call_llm,
        publish=publish,
        now=lambda: NOW,
    )
    rej = asyncio.run(folder.tick_once())
    assert rej.decision == "rejected"
    assert wiki_link_rule() not in calls[0]
    assert pool_off.attempt_rows[-1]["error_kinds"] == ["too_many_wiki_links"]
    ok = asyncio.run(folder.tick_once())
    assert ok.decision == "folded"
    assert "currently turned off" in calls[1]
    assert json.loads(pool_off.guard_rows[-1]["detail"])["wiki_links"] == 0
