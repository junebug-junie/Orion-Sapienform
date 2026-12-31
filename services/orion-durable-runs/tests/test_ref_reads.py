"""By-id reads behind orion/refs.py: GET /acts/{act_id} and GET /temporal-self/arcs/{arc_id}.

The arc read's SQL runs against Postgres in test_temporal_self_chronicle_postgres.py; here the route
contract: id shape checked before any query, 404 when absent, timestamps as ISO text.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from fastapi import HTTPException

ACT = "act_42c0e5f55fbd5d881786ebd4"


class _Cur:
    def __init__(self, row):
        self.row = row

    async def fetchone(self):
        return self.row


class _Conn:
    def __init__(self, rows, seen):
        self.rows, self.seen = rows, seen

    async def execute(self, sql, params):
        self.seen.append((sql, params))
        return _Cur(self.rows.get(params.get("a")))


class _Pool:
    def __init__(self, rows):
        self.rows, self.seen = rows, []

    @asynccontextmanager
    async def connection(self):
        yield _Conn(self.rows, self.seen)


def test_act_by_id_reads_one_row_and_refuses_a_bad_id_before_querying(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from app import main as app_main

    opened = datetime(2026, 10, 30, 9, 26, tzinfo=timezone.utc)
    pool = _Pool({ACT: {"act_id": ACT, "actor": "prime", "verb": "ask", "opened_at": opened, "outcome_value": 0.0}})
    monkeypatch.setattr(app_main, "_checkpointer_cm", pool)
    out = asyncio.run(app_main.act_by_id(ACT))
    assert out == {"act_id": ACT, "actor": "prime", "verb": "ask", "opened_at": opened.isoformat(), "outcome_value": 0.0}
    assert "FROM grammar_acts WHERE act_id = %(a)s" in pool.seen[0][0]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app_main.act_by_id("act_" + "0" * 24))
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app_main.act_by_id("x'; drop table grammar_acts; --"))
    assert exc.value.status_code == 422
    # Two reads of the ledger, and one of look_back_open for the act that was found. None for the bad id.
    assert [("grammar_acts" in q[0]) for q in pool.seen] == [True, False, True]


def _read_act(monkeypatch, row):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from app import main as app_main

    monkeypatch.setattr(app_main, "_checkpointer_cm", _Pool({ACT: {"act_id": ACT, "verb": "infer", **row}}))
    return asyncio.run(app_main.act_by_id(ACT))


@pytest.mark.parametrize("actor", ["curiosity.replica", "curiosity.replica.answer"])
def test_the_two_covered_fields_read_the_same_on_every_replica_act(monkeypatch, actor):
    from orion.refs import KINDS

    stored = [("holdback:treated", "challenge: r | focus f1 | delivered"),
              ("holdback:control", "challenge: r | focus f1 | held back (control): not shown to Prime"),
              (None, "answered Prime's focus f1: support (treated, delivered)"), (None, None)]
    reads = [_read_act(monkeypatch, {"actor": actor, "outcome_value": 1.0, "test_before": t, "outcome_note": n})
             for t, n in stored]
    assert all(r == reads[0] for r in reads)
    assert reads[0]["test_before"] is None
    printed = "\n".join(KINDS["act"].render(reads[0]))
    assert "not shown here while the curiosity offer-order test is open" in printed
    assert "why it woke" not in printed  # the fixed sentence never reads as wake data
    assert not any(word in printed for word in ("treated", "control", "holdback", "test_before"))


@pytest.mark.parametrize("actor", ["curiosity.replica", "curiosity.replica.answer"])
def test_a_replica_act_reads_the_same_however_it_turned_out(monkeypatch, actor):
    """Reply thoughts too: their ``predicted`` is a running average they share with the hidden plan acts."""
    from orion.refs import KINDS

    numbers = [(1.0, 0.9, 0.1, 0.105, "surprisal"), (0.0, 0.9, -0.9, 2.303, "surprisal"), (0.0, None, None, None, None),
               (None,) * 5]
    keys = ("outcome_value", "predicted", "error", "surprise_nats", "surprise_kind")
    row = {"actor": actor, "outcome_source": "producer", "closed_at": datetime(2026, 12, 16, tzinfo=timezone.utc)}
    reads = [_read_act(monkeypatch, {**row, **dict(zip(keys, n))}) for n in numbers]
    assert all(r == reads[0] for r in reads)
    assert all(reads[0][k] is None for k in keys)
    printed = "\n".join(KINDS["act"].render(reads[0]))
    assert "outcome None" in printed and "not shown here while the curiosity offer-order test is open" in printed


def test_a_reply_thought_and_a_hidden_plan_act_share_one_running_average():
    """Why the numbers are covered on reply thoughts: the act ledger averages by (verb, actor, signal)."""
    from orion.curiosity.replica.answers import reply_act
    from orion.curiosity.replica.state import plan_act

    cells = {(a.verb, a.actor, a.expect.signal_id) for a in (reply_act("t1", horizon_sec=60.0), plan_act("t2", "r1"))}
    assert len(cells) == 1


def test_a_replica_plan_act_is_not_found_and_reads_like_a_missing_one(monkeypatch):
    with pytest.raises(HTTPException) as plan:
        _read_act(monkeypatch, {"actor": "curiosity.replica", "object_ref": "curiosity_replica_plan:p1"})
    from app import main as app_main

    monkeypatch.setattr(app_main, "_checkpointer_cm", _Pool({}))
    with pytest.raises(HTTPException) as missing:
        asyncio.run(app_main.act_by_id(ACT))
    assert (plan.value.status_code, plan.value.detail) == (404, missing.value.detail)


def test_the_lookup_and_the_database_view_cover_the_same_actors():
    """The view (orion_scope.grammar_acts) and this route each name the replica's actors. A name added to one
    and not the other would leave that actor's acts readable on one surface."""
    import re
    from pathlib import Path

    from orion.temporal_self.sources import REPLICA_ACTORS

    sql = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql").read_text()
    # The view of record is the newest file that makes it. An older one run again would show the five numbers.
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    lists = re.findall(r"\ba\.actor (?:NOT )?IN \(([^)]*)\)", body)
    assert len(lists) == 7  # one for each covered field
    assert all(set(re.findall(r"'([^']+)'", names)) == set(REPLICA_ACTORS) for names in lists)

    from app.main import REPLICA_COVERED
    from orion.curiosity.replica.state import PLAN_REF_PREFIX
    from orion.grammar.act_links import BLIND_GATE_REPLICA_PLAN_PREFIX
    from orion.schemas.curiosity_replica import ANSWER_ACTOR

    assert PLAN_REF_PREFIX == BLIND_GATE_REPLICA_PLAN_PREFIX and f"NOT LIKE '{PLAN_REF_PREFIX}%'" in body
    assert ANSWER_ACTOR in REPLICA_ACTORS
    # Field by field: what the view covers on a replica act is what the lookup covers. A field added to one side only fails here.
    # outcome_source is a CASE in the view for another reason (an act Orion is looking back at), and names no replica actor.
    acts_view = body.partition("CREATE OR REPLACE VIEW orion_scope.act_downstream_use")[0]
    in_view = set(re.findall(r"\bEND AS (\w+)", acts_view)) - {"outcome_source"}
    assert in_view == {"test_before", "outcome_note", "outcome_value", "predicted", "error", "surprise_nats", "surprise_kind"}
    assert set(REPLICA_COVERED) | {"test_before", "outcome_note"} == in_view


@pytest.mark.parametrize("actor", ["prime", "curiosity", "curiosity.replicate", None])
def test_every_other_act_is_returned_as_stored(monkeypatch, actor):
    row = {"actor": actor, "test_before": "holdback:control", "outcome_note": "control run 34d7345e36e7 died"}
    assert _read_act(monkeypatch, row) == {"act_id": ACT, "verb": "infer", **row}


def test_arc_by_id_refuses_a_bad_id_before_any_store_read(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from app import main as app_main

    def boom():
        raise AssertionError("no store read for a malformed id")

    monkeypatch.setattr(app_main, "_chronicle_store", boom)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app_main.temporal_self_arc("../frame"))
    assert exc.value.status_code == 422
