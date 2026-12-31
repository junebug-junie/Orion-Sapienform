"""Orion's now on durable-runs (integration design 2026-11-15, Part A patch 1), no database.

* ``SalienceBook``: salience at insert from the kind's own 30-day history, loaded once, extended only
  after a commit, never re-scoring a stored row.
* The lifecycle, end to end through the real chronicle, the real routes and an in-memory store with the
  same contract as ``ExperienceStore``: an organ emits -> its experience is stored with salience -> it
  appears in another organ's now -> that reader cites it -> the cite is checked and stored -> the
  integration metric moves from 0. The same path on real Postgres is test_experience_now_postgres.py.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS)]

from app.temporal_self_chronicle import Chronicler, SalienceBook  # noqa: E402
from app.temporal_self_store import WindowWrite, event_row  # noqa: E402
from orion.integration.organs import load_organs  # noqa: E402
from orion.temporal_self import sources as S  # noqa: E402
from temporal_self_world import FakeReader, FakeStore, World, utc  # noqa: E402
from test_temporal_self_chronicle import STEP, cfg  # noqa: E402

T0 = utc(2026, 11, 15, 15, 0)


def gpu(i, at, waited):
    return {"event_id": f"g{i}", "generated_at": at, "event": "granted", "priority": "background",
            "holder": "orion-mind", "work_class": "x", "waited_ms": waited}


def reading(i, at, surprise=0.001, note="stage1_completed"):
    return {"act_id": f"act_{i:024x}", "object_ref": f"https://example.org/{i}", "correlation_id": f"seed-{i}",
            "opened_at": at - timedelta(minutes=2), "closed_at": at, "outcome_value": 1, "outcome_note": note,
            "surprise_nats": surprise, "seed_title": f"Article {i}"}


def prime(i, at, note="woke: quiet | no move"):
    return {"act_id": f"act_{0xfeed0000 + i:024x}", "object_ref": f"prime_thought:{i:016x}", "correlation_id": None,
            "opened_at": at - timedelta(seconds=14), "closed_at": at, "outcome_value": 1, "outcome_note": note,
            "surprise_nats": 0.0004}


# --------------------------------------------------------------------------- SalienceBook


def test_salience_book_loads_history_once_scores_in_time_order_and_skips_stored_rows():
    loads = []
    stored = [{"event_id": f"gpu_wait:gh{i}", "occurred_at": T0 - timedelta(hours=i + 1), "verdict": None,
               "payload": {"waited_ms": 600.0 + i}, "surprise_nats": None} for i in range(25)]

    async def load(kind, since):
        loads.append((kind, since))
        return stored if kind == "gpu_wait" else []

    book = SalienceBook({"gpu_wait": "waited_ms"}, load)
    small = S.gpu_wait(gpu(1, T0, 550.0))
    big = S.gpu_wait(gpu(2, T0 + timedelta(seconds=5), 10_000.0))
    chat = S.chat_turn({"id": "c1", "session_id": "s", "created_at": T0, "has_prompt": True})
    again = S.gpu_wait({**gpu("h3", T0 - timedelta(hours=4), 603.0)})  # already stored: never re-scored
    scores, pending = asyncio.run(book.score([big, small, chat, again], T0))
    assert scores[small.event_id] == 0.0  # smaller than every past wait: the rest point
    # big sees the 25 stored waits and `small` (earlier in the same window): all strictly smaller.
    assert scores[big.event_id] == 1.0
    assert chat.event_id not in scores and again.event_id not in scores
    assert [k for k, _ in loads] == ["gpu_wait"]
    book.commit(pending, T0)
    asyncio.run(book.score([S.gpu_wait(gpu(3, T0 + timedelta(minutes=1), 900.0))], T0))
    assert len(loads) == 1  # history is extended in memory, not re-read


def test_salience_is_none_until_the_kind_has_twenty_past_events():
    async def load(kind, since):
        return []

    book = SalienceBook({"gpu_wait": "waited_ms"}, load)
    events = [S.gpu_wait(gpu(i, T0 + timedelta(minutes=i), 500.0 + i)) for i in range(21)]
    scores, _ = asyncio.run(book.score(events, T0))
    assert [scores[e.event_id] for e in events[:20]] == [None] * 20
    assert scores[events[20].event_id] == 1.0


def test_event_row_writes_salience_and_the_sources_surprisal():
    e = S.reading_turn(reading(1, T0, surprise=0.25))
    r = event_row(e, salience=0.4)
    assert r["salience"] == 0.4 and r["surprise_nats"] == 0.25
    assert event_row(S.chat_turn({"id": "c", "created_at": T0}))["surprise_nats"] is None


# --------------------------------------------------------------------------- the lifecycle


class MemDB(FakeStore):
    """FakeStore plus what the now needs: salience and ingest time per stored event, and the two tables."""

    def __init__(self, world: World) -> None:
        super().__init__()
        self.world = world
        self.meta: dict[str, dict] = {}
        self.shown_rows: dict[str, dict] = {}
        self.use_rows: dict[str, dict] = {}

    async def commit_window(self, w: WindowWrite) -> None:
        await super().commit_window(w)
        for e in [*w.events, *w.late_events]:
            if e.event_id not in self.meta:
                self.meta[e.event_id] = dict(event_row(e, salience=w.salience.get(e.event_id)),
                                             ingested_at=self.world.now)

    async def magnitude_history(self, kind, since):
        return [{"event_id": m["event_id"], "occurred_at": m["occurred_at"], "verdict": m["verdict"],
                 "payload": __import__("json").loads(m["payload"]), "surprise_nats": m["surprise_nats"]}
                for m in self.meta.values() if m["source_kind"] == kind and m["occurred_at"] >= since]

    # ExperienceStore's contract
    async def last_shown(self, organ):
        ats = [r["shown_at"] for r in self.shown_rows.values()
               if r["reader_organ"] == organ and r.get("advances_cursor", True) and r.get("closed_at") is not None]
        return max(ats) if ats else None

    async def candidates(self, *, since, as_of, own_kinds, per_kind):
        import json

        rows = [m for m in self.meta.values() if since < m["ingested_at"] <= as_of and m["source_kind"] not in own_kinds]
        out, by_kind = [], {}
        for m in rows:
            by_kind.setdefault(m["source_kind"], []).append(m)
        for kind, ms in by_kind.items():
            ms.sort(key=lambda m: (m["salience"] is None, -(m["salience"] or 0), -m["occurred_at"].timestamp(), m["event_id"]))
            for m in ms[:per_kind]:
                out.append({"event_id": m["event_id"], "source_kind": kind, "occurred_at": m["occurred_at"],
                            "label": m["label"], "verdict": m["verdict"], "related_refs": m["related_refs"],
                            "payload": json.loads(m["payload"]), "salience": m["salience"],
                            "surprise_nats": m["surprise_nats"]})
        return out, len(rows)

    async def held_candidates(self, *, keys, lo, as_of, own_kinds, window_lo=None, limit=50):
        import json

        ks = set(keys)
        rows = [m for m in self.meta.values() if lo < m["ingested_at"] <= as_of and m["source_kind"] not in own_kinds
                and ({m["event_id"], m["source_ref"], m["correlation_id"], m["subject_ref"]} | set(m["related_refs"])) & ks]
        rows.sort(key=lambda m: (-m["occurred_at"].timestamp(), m["event_id"]))
        return [{"event_id": m["event_id"], "source_kind": m["source_kind"], "occurred_at": m["occurred_at"],
                 "label": m["label"], "verdict": m["verdict"], "related_refs": m["related_refs"],
                 "payload": json.loads(m["payload"]), "salience": m["salience"], "surprise_nats": m["surprise_nats"],
                 "source_ref": m["source_ref"], "correlation_id": m["correlation_id"], "subject_ref": m["subject_ref"],
                 "before_window": m["ingested_at"] <= (window_lo or lo)}
                for m in rows[:limit]]

    async def arc_subjects(self, arc_ids):
        return {a: s for a, s in getattr(self, "arcs", {}).items() if a in set(arc_ids)}

    async def insert_shown(self, **row):
        self.shown_rows[row["shown_id"]] = row

    async def record_cites(self, shown_id, decide, closed_at=None):
        shown = self.shown_rows.get(shown_id)
        if shown is None:
            return None
        result = decide(shown, [u["event_id"] for u in self.use_rows.values() if u["shown_id"] == shown_id])
        for u in result.uses:
            self.use_rows.setdefault(u.use_id, u.model_dump())
        if shown.get("closed_at") is None:  # CLOSE_SHOWN_SQL: the first close wins
            shown["closed_at"] = closed_at
        return result

    async def rate_inputs(self, lo, hi):
        kinds: dict[str, int] = {}
        for m in self.meta.values():
            if lo <= m["occurred_at"] < hi:
                kinds[m["source_kind"]] = kinds.get(m["source_kind"], 0) + 1
        uses = sorted({(u["event_id"], self.meta[u["event_id"]]["source_kind"], u["citing_organ"])
                       for u in self.use_rows.values()
                       if lo <= self.meta[u["event_id"]]["occurred_at"] < hi
                       and u["cited_at"] < self.meta[u["event_id"]]["occurred_at"] + timedelta(hours=24)})
        made: dict[str, int] = {}
        for u in self.use_rows.values():
            if lo <= u["cited_at"] < hi:
                made[u["citing_organ"]] = made.get(u["citing_organ"], 0) + 1
        return kinds, uses, made


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main, "_checkpointer_cm", object())
    return main, TestClient(main.app)  # no `with`: the lifespan (bus, pools) never starts


def test_lifecycle_emit_now_cite_store_metric(routes, monkeypatch):
    from datetime import datetime as real_datetime

    import app.temporal_self_store as store_mod

    main, client = routes
    w = World(T0)
    db = MemDB(w)
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    # 30 readings with small, FALLING surprisal (so the newest is never the biggest) and one that surprised
    # Orion in the middle; Prime thinks after. The rule is set here (the mechanism under test); the live
    # registry gives reading_turn no magnitude (its ledger surprisal drifts with age).
    for i in range(30):
        w.add("reading_turn", reading(i, T0 + timedelta(minutes=i), surprise=0.01 - i * 1e-4))
    w.add("reading_turn", reading(99, T0 + timedelta(minutes=22, seconds=30), surprise=3.0, note="no_read_evidence"))
    w.add("prime_thought", prime(1, T0 + timedelta(minutes=31)))
    rules = {**load_organs().magnitude_rule, "reading_turn": "surprise_nats"}
    ch = Chronicler(store=db, reader=FakeReader(w), cfg=cfg(), now=lambda: w.now,
                    salience=SalienceBook(rules, db.magnitude_history))
    while w.now < T0 + timedelta(minutes=45):
        w.now += STEP
        assert asyncio.run(ch.step())["error"] is None

    # 1. the organ emitted: experiences stored with salience
    surprising = f"reading_turn:act_{99:024x}"
    assert db.meta[surprising]["salience"] == 1.0 and db.meta[surprising]["surprise_nats"] == 3.0
    assert sum(1 for m in db.meta.values() if m["source_kind"] == "reading_turn") == 31
    assert db.meta[f"reading_turn:act_{29:024x}"]["salience"] == 0.0  # newest, smallest: the rest point

    # 2. it appears in a different organ's now; never in its own organ's now
    class Clock:
        @staticmethod
        def now(tz=None):
            return w.now.astimezone(tz) if tz else w.now

    monkeypatch.setattr("datetime.datetime", type("DT", (real_datetime,), {"now": Clock.now}))
    w.now += timedelta(minutes=5)  # past the read's commit margin
    since = (T0 - timedelta(hours=1)).isoformat()
    now = client.get("/temporal-self/now", params={"organ": "prime", "since": since, "run_ref": "prime_thought:x"}).json()
    ids = [i["event_id"] for i in now["items"]]
    assert ids[0] == surprising and now["items"][0]["salience"] == 1.0 and now["items"][0]["organ"] == "reading"
    assert all(i["organ"] != "prime" for i in now["items"]) and len([i for i in now["items"] if i["organ"] == "reading"]) <= 2
    own = client.get("/temporal-self/now", params={"organ": "reading", "since": since}).json()
    assert {i["organ"] for i in own["items"]} == {"prime"}
    assert db.shown_rows[now["shown_id"]]["event_ids"] == ids
    assert db.shown_rows[now["shown_id"]]["advances_cursor"] is False  # an explicit since= is an inspection read

    # 0. before any cite, the metric reads 0 (the rest point), and no organ is closed
    before = client.get("/temporal-self/integration", params={"hours": 24}).json()
    assert before["rate"] == 0.0 and before["closed_organs"] == []

    # 3. the reader cites it (plus one id it was never shown) -> 4. checked and stored
    res = client.post("/temporal-self/now/use", json={"shown_id": now["shown_id"], "citing_ref": "prime_thought:x",
                                                      "cites": [f"experience:{surprising}", "dream_cycle:never-shown"]}).json()
    assert [u["event_id"] for u in res["uses"]] == [surprising] and res["rejected_not_shown"] == ["dream_cycle:never-shown"]
    assert [u["citing_organ"] for u in db.use_rows.values()] == ["prime"]
    # re-sending the same cite stores nothing new
    client.post("/temporal-self/now/use", json={"shown_id": now["shown_id"], "citing_ref": "prime_thought:x",
                                                 "cites": [surprising]})
    assert len(db.use_rows) == 1

    # 5. the metric moved
    w.now += timedelta(seconds=1)
    after = client.get("/temporal-self/integration", params={"hours": 24}).json()
    assert after["used_by_other"] == 1 and after["rate"] == pytest.approx(1 / after["experiences"])
    assert after["closed_organs"] == ["reading"]
    assert {o["organ"]: o["cites_made"] for o in after["organs"]}["prime"] == 1


def test_routes_refuse_unknown_organs_unknown_shown_rows_and_obey_the_flag(routes, monkeypatch):
    import app.temporal_self_store as store_mod

    main, client = routes
    db = MemDB(World(T0))
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    assert client.get("/temporal-self/now", params={"organ": "nobody"}).status_code == 422
    assert client.get("/temporal-self/now", params={"organ": "prime", "since": "2026-11-15T00:00:00"}).status_code == 422
    r = client.post("/temporal-self/now/use", json={"shown_id": "nope", "citing_ref": "x", "cites": ["a:b"]})
    assert r.status_code == 404 and db.use_rows == {}
    assert client.post("/temporal-self/now/use", json={"shown_id": "s", "cites": []}).status_code == 422
    monkeypatch.setattr(main._settings, "temporal_self_now_enabled", False)
    assert client.get("/temporal-self/now", params={"organ": "prime"}).status_code == 404
    assert client.post("/temporal-self/now/use", json={"shown_id": "s", "citing_ref": "x"}).status_code == 404


def test_flag_ships_on_in_settings_env_example_and_compose():
    text = (SERVICE_ROOT / ".env_example").read_text()
    compose = (SERVICE_ROOT / "docker-compose.yml").read_text()
    assert "TEMPORAL_SELF_NOW_ENABLED=true" in text
    assert "TEMPORAL_SELF_NOW_ENABLED=${TEMPORAL_SELF_NOW_ENABLED:-true}" in compose
    assert "TEMPORAL_SELF_NOW_MAX_ITEMS=32" in text
    assert "TEMPORAL_SELF_NOW_MAX_ITEMS=${TEMPORAL_SELF_NOW_MAX_ITEMS:-32}" in compose
    from app.settings import Settings
    from orion.schemas.temporal_self import NOW_MAX_ITEMS

    assert Settings.model_fields["temporal_self_now_enabled"].default is True
    assert Settings.model_fields["temporal_self_now_max_items"].default == 32
    assert NOW_MAX_ITEMS == 32


def test_dockerfile_copies_the_organ_registry():
    assert "COPY config/integration/organs.yaml /app/config/integration/organs.yaml" in (SERVICE_ROOT / "Dockerfile").read_text()


def test_now_route_enforces_temporal_self_now_max_items_cap(routes, monkeypatch):
    """Review M2: GET /temporal-self/now honors TEMPORAL_SELF_NOW_MAX_ITEMS (24 during 2026-12-c,
    up to NOW_MAX_ITEMS=32 when raised) and Prime's frame footer reports the actual effective cap."""
    from datetime import datetime, timezone
    import app.temporal_self_store as store_mod
    from orion.integration.organs import load_organs
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import FrameInputs, build_frame
    from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS

    main, client = routes
    reg = load_organs()
    non_prime_kinds = [
        reg.kinds_of(o)[0]
        for o in reg.organs
        if o != "prime" and reg.kinds_of(o) and reg.kinds_of(o)[0] not in SHADOW_NOW_EXCLUDED_KINDS
    ]
    # Seed 2 items per non-prime organ (> 32 total candidates) within the live 1h window.
    now = datetime.now(timezone.utc)
    w = World(now)
    db = MemDB(w)
    ev_at = now - timedelta(minutes=10)
    for kind in non_prime_kinds:
        for idx in range(2):
            eid = f"{kind}:cap-{idx}"
            db.meta[eid] = {
                "event_id": eid, "source_kind": kind, "occurred_at": ev_at, "ingested_at": ev_at,
                "label": eid, "verdict": None, "payload": "{}", "related_refs": [],
                "salience": None, "surprise_nats": None, "correlation_id": None,
                "subject_ref": None, "source_ref": f"cap-{idx}",
            }
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    since = (now - timedelta(hours=1)).isoformat()

    # Default TEMPORAL_SELF_NOW_MAX_ITEMS=24 -> returns 24 items, dropped_by_total_cap > 0.
    monkeypatch.setattr(main._settings, "temporal_self_now_max_items", 24)
    body_24 = client.get("/temporal-self/now", params={"organ": "prime", "since": since}).json()
    assert len(body_24["items"]) == 24
    assert body_24["dropped_by_total_cap"] > 0

    # Prime frame footer truthfully reports "24 in all" (not "32 in all") while capped at 24.
    frame = build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now=body_24))
    assert "at most 2 per organ, 24 in all)" in frame
    assert "32 in all" not in frame

    # Orion R1 Q1: organ-cap-only drops keep exact pre-PR wording ("at most 2 per organ, 24 in all)")
    # so Prime's live frame wording stays unchanged during attention winner test 2026-12-c.
    organ_only = {**body_24, "items": body_24["items"][:5], "dropped_by_organ_cap": 3, "dropped_by_total_cap": 0}
    frame_organ = build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now=organ_only))
    assert "(3 more were recorded and not shown: at most 2 per organ, 24 in all)" in frame_organ

    # Orion R1 Q2: if fewer than 24 lines remain while total-cap drops fire, never print a fake cap like "23 in all".
    short_total = {**body_24, "items": body_24["items"][:23], "dropped_by_organ_cap": 0, "dropped_by_total_cap": 4}
    frame_short = build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now=short_total))
    assert "(4 more were recorded and not shown: at most 2 per organ, 24 in all)" in frame_short
    assert "23 in all" not in frame_short

    # Raised TEMPORAL_SELF_NOW_MAX_ITEMS=32 -> returns 32 items and Prime reports "32 in all".
    monkeypatch.setattr(main._settings, "temporal_self_now_max_items", 32)
    body_32 = client.get("/temporal-self/now", params={"organ": "prime", "since": since}).json()
    assert len(body_32["items"]) == 32
    assert body_32["dropped_by_total_cap"] > 0
    frame_32 = build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now=body_32))
    assert "at most 2 per organ, 32 in all)" in frame_32
    assert body_24["max_items"] == 24 and body_32["max_items"] == 32

    # Orion R3 Q1: after the flip, an organ-cap-only drop (the common Prime case) says 32, not 24.
    organ_only_32 = {**body_32, "items": body_32["items"][:16], "dropped_by_organ_cap": 5, "dropped_by_total_cap": 0}
    frame_organ_32 = build_frame(PrimeStateV1(), FrameInputs(now=now, orion_now=organ_only_32))
    assert "(5 more were recorded and not shown: at most 2 per organ, 32 in all)" in frame_organ_32
    # A server built before max_items (no field) now serves NOW_DEFAULT_MAX_ITEMS (32).
    legacy = {k: v for k, v in organ_only.items() if k != "max_items"}
    assert "(3 more were recorded and not shown: at most 2 per organ, 32 in all)" in build_frame(
        PrimeStateV1(), FrameInputs(now=now, orion_now=legacy))



def test_a_limit_shows_and_stores_only_that_many_and_can_only_lower_the_cap(routes, monkeypatch):
    """Orion set the feed of their curiosity runs to short (orion/curiosity/shown.py): what was left out is not stored as shown."""
    from datetime import datetime, timezone
    import app.temporal_self_store as store_mod
    from orion.integration.organs import load_organs
    from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS

    main, client = routes
    now, reg = datetime.now(timezone.utc), load_organs()
    db = MemDB(World(now))
    at = now - timedelta(minutes=10)
    for organ in reg.organs:
        kinds = [k for k in reg.kinds_of(organ) if k not in SHADOW_NOW_EXCLUDED_KINDS]
        if organ != "curiosity" and kinds:
            eid = f"{kinds[0]}:limit"
            db.meta[eid] = {"event_id": eid, "source_kind": kinds[0], "occurred_at": at, "ingested_at": at, "label": eid, "verdict": None,
                            "payload": "{}", "related_refs": [], "salience": None, "surprise_nats": None, "correlation_id": None,
                            "subject_ref": None, "source_ref": eid}
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    ask = {"organ": "curiosity", "since": (now - timedelta(hours=1)).isoformat()}
    whole = client.get("/temporal-self/now", params=ask).json()
    short = client.get("/temporal-self/now", params={**ask, "limit": 5}).json()
    assert len(whole["items"]) > 5 and len(short["items"]) == 5 and short["max_items"] == 5
    assert db.shown_rows[short["shown_id"]]["event_ids"] == [i["event_id"] for i in short["items"]]
    assert client.get("/temporal-self/now", params={**ask, "limit": 500}).json()["max_items"] == whole["max_items"]
    assert client.get("/temporal-self/now", params={**ask, "limit": 0}).status_code == 422


def test_cite_cap_is_per_shown_row_across_calls(routes, monkeypatch):
    import app.temporal_self_store as store_mod
    from datetime import datetime, timezone

    main, client = routes
    db = MemDB(World(T0))
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    ids = [f"gpu_wait:{i}" for i in range(6)]
    db.shown_rows["s"] = {"shown_id": "s", "reader_organ": "prime", "event_ids": ids,
                          "shown_at": datetime.now(timezone.utc), "advances_cursor": True}
    first = client.post("/temporal-self/now/use", json={"shown_id": "s", "citing_ref": "r", "cites": ids[:2]}).json()
    second = client.post("/temporal-self/now/use", json={"shown_id": "s", "citing_ref": "r", "cites": ids[:1] + ids[2:5]}).json()
    assert len(first["uses"]) == 2 and [u["event_id"] for u in second["uses"]] == [ids[2]]
    assert second["rejected_over_cap"] == ids[3:5] and len(db.use_rows) == 3


def test_a_read_skips_nothing_still_committing_and_inspection_reads_keep_the_cursor(routes, monkeypatch):
    """ingested_at is the commit's START time: a row stamped before a read but committed after it must be
    shown at the next default read (the read cuts NOW_COMMIT_MARGIN_SEC below the clock and the cursor
    starts there)."""
    from datetime import datetime as real_datetime

    import app.temporal_self_store as store_mod

    main, client = routes
    w = World(T0)
    db = MemDB(w)
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)

    class Clock:
        @staticmethod
        def now(tz=None):
            return w.now.astimezone(tz) if tz else w.now

    monkeypatch.setattr("datetime.datetime", type("DT", (real_datetime,), {"now": Clock.now}))

    def land(i, ingested):
        e = S.gpu_wait(gpu(i, T0, 900.0))
        db.meta[e.event_id] = dict(event_row(e), ingested_at=ingested)

    w.now = T0 + timedelta(hours=1)
    first = client.get("/temporal-self/now", params={"organ": "prime"}).json()
    client.post("/temporal-self/now/use", json={"shown_id": first["shown_id"], "citing_ref": "r", "cites": []})
    # a window whose commit started 30 s before that read and committed after it
    land(1, w.now - timedelta(seconds=30))
    client.get("/temporal-self/now", params={"organ": "prime", "since": (T0 - timedelta(days=1)).isoformat()})
    w.now += timedelta(minutes=10)
    nxt = client.get("/temporal-self/now", params={"organ": "prime"}).json()
    assert first["items"] == [] and [i["event_id"] for i in nxt["items"]] == ["gpu_wait:g1"]
    assert nxt["since"] == first["as_of"]  # the explicit-since read did not move the cursor


def test_a_salience_history_failure_stores_null_and_never_stalls_the_chronicle():
    w = World(T0)
    db = MemDB(w)
    calls = []

    async def broken(kind, since):
        calls.append(kind)
        raise TimeoutError("statement timeout")

    w.add("gpu_wait", gpu(1, T0 + timedelta(minutes=1), 900.0))
    ch = Chronicler(store=db, reader=FakeReader(w), cfg=cfg(), now=lambda: w.now,
                    salience=SalienceBook({"gpu_wait": "waited_ms"}, broken))
    while w.now < T0 + timedelta(minutes=20):
        w.now += STEP
        assert asyncio.run(ch.step())["error"] is None
    assert db.meta["gpu_wait:g1"]["salience"] is None and len(calls) >= 1


def test_held_refs_bring_a_concerns_reading_from_before_the_window_first_and_mark_it(routes, monkeypatch):
    """#3783: Prime held a concern about one reading (its seed's event_ref). The reading landed before this read's
    window and has no salience; 12 scored gpu waits landed inside it. With ``held=`` the reading comes first and
    names the ref; without it the body is the old shape (no ``held_refs`` key anywhere)."""
    from datetime import datetime as real_datetime

    import app.temporal_self_store as store_mod

    main, client = routes
    w = World(T0)
    db = MemDB(w)
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)

    class Clock:
        @staticmethod
        def now(tz=None):
            return w.now.astimezone(tz) if tz else w.now

    monkeypatch.setattr("datetime.datetime", type("DT", (real_datetime,), {"now": Clock.now}))
    seed_uuid = "50753c3f-d556-5a6f-bfa7-b02b95254905"
    r = S.reading_turn(dict(reading(7, T0), correlation_id=seed_uuid))
    db.meta[r.event_id] = dict(event_row(r), ingested_at=T0)
    for i in range(12):
        g = S.gpu_wait(gpu(i, T0 + timedelta(hours=5), 900.0 + i))
        db.meta[g.event_id] = dict(event_row(g, salience=0.5 + i / 30), ingested_at=T0 + timedelta(hours=5))
    w.now = T0 + timedelta(hours=6)
    since = (T0 + timedelta(hours=4)).isoformat()
    held = f"world_pulse_read_seed:reading:{seed_uuid}"
    got = client.get("/temporal-self/now", params=[("organ", "prime"), ("since", since), ("held", held),
                                                    ("held", "prime_concern:520a5a9f8d084495")]).json()
    assert got["items"][0]["event_id"] == r.event_id and got["items"][0]["held_refs"] == [held]
    assert got["items"][0]["salience"] is None
    # the reading from before the window is counted as a candidate: shown + dropped never exceeds candidates
    assert got["candidates"] == 13
    assert len(got["items"]) + got["dropped_by_organ_cap"] + got["dropped_by_total_cap"] <= got["candidates"]
    assert db.shown_rows[got["shown_id"]]["event_ids"][0] == r.event_id  # so a cite of it is valid
    plain = client.get("/temporal-self/now", params={"organ": "prime", "since": since}).json()
    assert r.event_id not in [i["event_id"] for i in plain["items"]]  # outside the window and not held
    assert all("held_refs" not in i for i in plain["items"])
    # The refs that arrived are counted, matched or not: "nothing matched" is not "they never came" (Orion, PR #5769).
    assert got["held_used"] == 2 and "held_used" not in plain
    # Seven concerns carry at most 21 refs, so none is cut. More than the cap is cut, and said so (Orion, PR #5769).
    warned: list[str] = []
    monkeypatch.setattr(main.logger, "warning", lambda msg, *a: warned.append(msg % a))
    for count, used in ((21, 21), (25, 24)):
        refs = [("held", f"prime_concern:{n:016x}") for n in range(count)]
        body = client.get("/temporal-self/now", params=[("organ", "prime"), ("since", since), *refs]).json()
        assert body["held_used"] == used and all("held_refs" not in i for i in body["items"])
    assert warned == ["temporal_self_now_held_cut organ=prime given=25 kept=24"]


def test_the_now_route_can_be_called_directly_without_held(routes):
    """test_experience_now_postgres.py calls the route function directly (no FastAPI), so ``held`` must default to
    None, not to a Query object (CI caught `'Query' object is not iterable`)."""
    import inspect

    main, _client = routes
    assert inspect.signature(main.temporal_self_now).parameters["held"].default is None


# --- #3498: the cursor moves when the reader closes the read, not when it reads ----------------------


def _span(now: dict) -> timedelta:
    from datetime import datetime

    def at(v):
        return datetime.fromisoformat(v.replace("Z", "+00:00"))

    return at(now["as_of"]) - at(now["since"])


def _cursor_world(routes, monkeypatch):
    from datetime import datetime as real_datetime

    import app.temporal_self_store as store_mod

    main, client = routes
    w = World(T0)
    db = MemDB(w)
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)

    class Clock:
        @staticmethod
        def now(tz=None):
            return w.now.astimezone(tz) if tz else w.now

    monkeypatch.setattr("datetime.datetime", type("DT", (real_datetime,), {"now": Clock.now}))

    def land(i, ingested):
        e = S.gpu_wait(gpu(i, ingested, 900.0))
        db.meta[e.event_id] = dict(event_row(e), ingested_at=ingested)
        return e.event_id

    def read(**params):
        return client.get("/temporal-self/now", params={"organ": "reverie", **params}).json()

    def close(shown_id, cites=()):
        r = client.post("/temporal-self/now/use", json={"shown_id": shown_id, "citing_ref": "reverie_question:q",
                                                         "cites": list(cites)})
        assert r.status_code == 200
        return r.json()

    return w, db, land, read, close


def test_an_unclosed_read_leaves_the_cursor_and_its_rows_are_offered_again(routes, monkeypatch):
    """A read the model never saw (a GPU refusal, a client timeout, a preempted turn): nothing closes it."""
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    w.now = T0 + timedelta(hours=1)
    close(read()["shown_id"])  # an earlier read the model saw: the cursor sits at its cut-off
    a = land(1, w.now)
    w.now += timedelta(hours=1)
    first = read()
    assert [i["event_id"] for i in first["items"]] == [a]
    w.now += timedelta(minutes=10)
    again = read()  # first was never closed
    assert again["since"] == first["since"] and [i["event_id"] for i in again["items"]] == [a]
    assert db.shown_rows[first["shown_id"]].get("closed_at") is None


def test_a_closed_read_with_no_cites_moves_the_cursor_and_reads_as_cited_nothing(routes, monkeypatch):
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    a = land(1, T0 + timedelta(minutes=10))
    w.now = T0 + timedelta(hours=1)
    first = read()
    res = close(first["shown_id"])  # the model ran, cited nothing
    assert res["uses"] == [] and res["rejected_not_shown"] == []
    assert db.shown_rows[first["shown_id"]]["closed_at"] is not None and db.use_rows == {}
    w.now += timedelta(minutes=10)
    nxt = read()
    assert nxt["since"] == first["as_of"] and a not in [i["event_id"] for i in nxt["items"]]


def test_closing_a_stale_read_after_a_newer_one_never_moves_the_cursor_backwards(routes, monkeypatch):
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    land(1, T0 + timedelta(minutes=10))
    w.now = T0 + timedelta(hours=1)
    old = read()
    land(2, T0 + timedelta(minutes=50))
    w.now += timedelta(minutes=30)
    new = read()
    close(new["shown_id"])
    close(old["shown_id"])  # the stale read closes late
    w.now += timedelta(minutes=10)
    assert read()["since"] == new["as_of"]
    # and closing the same row again keeps its first close time
    first_close = db.shown_rows[new["shown_id"]]["closed_at"]
    w.now += timedelta(minutes=10)
    close(new["shown_id"])
    assert db.shown_rows[new["shown_id"]]["closed_at"] == first_close


def test_closing_a_since_read_never_moves_the_cursor(routes, monkeypatch):
    """Prime reads with since= (its own cursor). Closing those reads records "read, cited nothing" but never
    moves the organ's server cursor."""
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    land(1, T0 + timedelta(minutes=10))
    w.now = T0 + timedelta(hours=1)
    insp = read(since=(T0 - timedelta(hours=1)).isoformat())
    close(insp["shown_id"])
    assert db.shown_rows[insp["shown_id"]]["closed_at"] is not None
    assert db.shown_rows[insp["shown_id"]]["advances_cursor"] is False
    w.now += timedelta(minutes=10)
    dflt = read()  # still the never-closed default: a rolling day back from the cut-off
    assert _span(dflt) == timedelta(hours=routes[0].NOW_DEFAULT_LOOKBACK_HOURS)


def test_a_wonder_sitting_reads_by_curiositys_rules_and_never_moves_its_place(routes, monkeypatch):
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    monkeypatch.setattr(routes[0]._settings, "now_shuffle_share", 1.0)
    a = land(1, T0 + timedelta(minutes=10))
    w.now = T0 + timedelta(hours=1)
    mine = read(organ="wonder", run_ref="wonder_sitting:w1")
    row = db.shown_rows[mine["shown_id"]]
    assert [i["event_id"] for i in mine["items"]] == [a] and row["reader_organ"] == "wonder"
    assert row.get("shuffled") is None, "nothing is chosen from this list, so it is no part of the ranking test"
    close(mine["shown_id"])
    w.now += timedelta(minutes=10)
    assert read(organ="wonder")["since"] == mine["as_of"], "its own place moved"
    assert [i["event_id"] for i in read(organ="curiosity")["items"]] == [a], "curiosity has still not read it"


def test_an_organ_that_never_closes_sees_a_rolling_day_not_an_ever_growing_window(routes, monkeypatch):
    """The bound on re-offer: never closed -> the last NOW_DEFAULT_LOOKBACK_HOURS; stopped closing -> since its
    last close, at most NOW_MAX_LOOKBACK_DAYS."""
    main = routes[0]
    w, db, land, read, close = _cursor_world(routes, monkeypatch)
    old = land(1, T0 + timedelta(minutes=10))
    w.now = T0 + timedelta(hours=1)
    read()
    w.now = T0 + timedelta(hours=30)  # never closed, a day and more later
    later = read()
    assert old not in [i["event_id"] for i in later["items"]]
    assert _span(later) == timedelta(hours=main.NOW_DEFAULT_LOOKBACK_HOURS)
    close(later["shown_id"])
    w.now += timedelta(days=60)  # closed once, then stopped closing for two months
    far = read()
    assert _span(far) == timedelta(days=main.NOW_MAX_LOOKBACK_DAYS)


def test_choice_sittings_are_kept_from_curiosity_only(routes, monkeypatch):
    """Issue #5348: the "Who am I now?" trial (issue #5679) must not see them yet. Prime and what feeds it do."""
    from datetime import datetime, timezone

    import app.temporal_self_store as store_mod

    main, client = routes
    now = datetime.now(timezone.utc)
    db = MemDB(World(now))
    at = now - timedelta(minutes=10)
    for eid in ("choice_sitting:reading:reading:s1", "reading_turn:r1"):
        db.meta[eid] = {"event_id": eid, "source_kind": eid.split(":")[0], "occurred_at": at, "ingested_at": at, "label": eid,
                        "verdict": None, "payload": "{}", "related_refs": ["world_pulse_read_seed:reading:s1"], "salience": None,
                        "surprise_nats": None, "correlation_id": None, "subject_ref": None, "source_ref": eid.split(":", 1)[1]}
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    since = (now - timedelta(hours=1)).isoformat()

    def shown(organ):
        body = client.get("/temporal-self/now", params={"organ": organ, "since": since}).json()
        return {i["source_kind"] for i in body["items"]} & {"choice_sitting", "reading_turn"}

    for organ in ("field_goals", "prime", "dream", "memory"):
        assert shown(organ) == {"choice_sitting", "reading_turn"}, organ
    assert shown("curiosity") == {"reading_turn"}
