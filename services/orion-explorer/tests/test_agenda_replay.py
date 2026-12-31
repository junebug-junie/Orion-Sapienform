"""The replay eval's own arithmetic (issue #5158, task D2): no database."""

from __future__ import annotations

import importlib.util
import random
from datetime import timedelta

from app.agenda_page import Links
from conftest import NOW, SERVICE
from orion.schemas.agenda import AgendaFindingV1

spec = importlib.util.spec_from_file_location("agenda_replay", SERVICE / "evals/run_agenda_replay_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def finding(n, *things, kind="connection", source=None, at=None, **kw):
    return AgendaFindingV1(**{
        "finding_id": f"f{n}", "kind": kind, "things": things, "evidence_refs": [f"memory_episode:{n}"], "upstream": source or f"run{n}",
        "source_keys": [source or f"run{n}"], "linked_refs": [], "hub_things": [], "chain_id": f"c{n}", "started_by_prime": False, "names_prime_act": None,
        "measure": 1.0, "found_at": NOW + timedelta(hours=n) if at is None else at, "label": "l", "start_ref": "want:s", "domain": "memory", **kw})


def counts(got):
    return tuple(got[k] for k in ev.COUNTS)


def test_the_counts_worked_out_by_hand():
    rows = [finding(1, "want:a"), finding(2, "want:a"), finding(3, "want:b", source="one"), finding(4, "want:b", source="one"),
            finding(5, "want:c", started_by_prime=True), finding(6, "want:c")]
    # Nothing held: none of them has anything to join.
    assert counts(ev.replay(rows, set(), {})) == (0, 0, 0, 0, 0)
    # All held: a has two sources, b has one source twice, c has one that counts.
    got = ev.replay(rows, {"want:a", "want:b", "want:c"}, {})
    assert counts(got) == (6, 3, 1, 2, 2) and got["support"] == {"counts": 5, "started_by_prime": 1}
    # A contradiction joins by itself, and another finding about the same thing can then join it.
    assert counts(ev.replay([finding(1, "want:a", kind="contradiction"), finding(2, "want:a")], set(), {})) == (2, 1, 1, 2, 2)
    # Further apart than an item lives: two threads, and neither is ripe.
    far = [finding(1, "want:a"), finding(2, "want:a", at=NOW + timedelta(days=9))]
    assert counts(ev.replay(far, {"want:a"}, {})) == (2, 2, 0, 0, 1)


def test_a_shuffle_keeps_what_it_does_not_break():
    rows, rng, links = [finding(n, f"want:{n}", f"want:x{n}") for n in range(8)], random.Random(3), Links()
    for n in range(8):
        links.add(f"want:{n}", f"memory_episode:near{n}")
    timed = ev.times_shuffled(rows, rng)
    assert sorted(f.found_at for f in timed) == [f.found_at for f in rows] and [f.things for f in timed] == [f.things for f in rows]
    assert [f.found_at for f in timed] != [f.found_at for f in rows]
    dealt = ev.things_shuffled(rows, links, rng)
    assert sorted(t for f in dealt for t in f.things) == sorted(t for f in rows for t in f.things) and [f.things for f in dealt] != [f.things for f in rows]
    assert [(f.source_keys, f.found_at) for f in dealt] == [(f.source_keys, f.found_at) for f in rows]
    along = ev.things_shuffled(rows, links, rng, with_sources=True)
    assert all(set(f.source_keys) == {f"run{t.lstrip('want:x')}" for t in f.things} for f in along)
    # Things that many findings share: no finding loses one by being dealt it twice.
    shared = [finding(n, f"want:{n % 3}", f"want:{n % 3 + 3}") for n in range(12)]
    assert all(len(f.things) == 2 for _ in range(20) for f in ev.things_shuffled(shared, links, rng))
    for f in dealt:         # a thing takes its links along
        assert f.linked_refs == [f"memory_episode:near{t[5:]}" for t in f.things if t[5:].isdigit()]


def test_the_door_fills_in_a_query_as_text(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    asked = []

    def run(argv, **_):
        asked.append(next(a for a in argv if "json_agg" in a))
        return SimpleNamespace(returncode=0, stdout='[{"a": 1}]', stderr="")
    monkeypatch.setattr(ev.subprocess, "run", run)
    rows = asyncio.run(ev.Door().rows("SELECT 1 AS a WHERE %(x)s = ANY(%(many)s) AND 'a%%' <> %(q)s", x="it's", many=["b", "c"], q=2))
    asyncio.run(ev.Door().rows("SELECT %(x)s WHERE 'a' = ANY(%(many)s)", x="one", many=["m" * 100] * 3000))
    assert len(asked) == 5 and all(len(a) < 128 * 1024 for a in asked)      # in quarters: no argument is too long
    assert rows == [{"a": 1}] and "'it''s' = ANY('{b,c}') AND 'a%' <> 2" in asked[0]
