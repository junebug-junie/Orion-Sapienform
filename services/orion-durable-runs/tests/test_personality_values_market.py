"""Personality rev 4 Move 2 in the live market: the reader (tendencies, choices, runaway guard), the per-bid
term (arm, care, fail-open), and Market.bid carrying it into the decision trace. Fakes for Postgres, Redis
and vector-host."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.personality_values import PersonalityValues, match_uncapped, parse_choice_row  # noqa: E402
from app.physiology_market import Market  # noqa: E402
from app.run_bids import want_object_text  # noqa: E402
from orion.physiology import personality_values as pv  # noqa: E402
from orion.physiology.families import load_families  # noqa: E402
from orion.schemas.physiology import PhysiologyConstraintReadingV1 as R, PhysiologyStateV1  # noqa: E402
from orion.schemas.physiology_want import WantV1  # noqa: E402

NOW = datetime.now(timezone.utc)
FAMS, _ = load_families(REPO_ROOT / "config/physiology/families.yaml")
DIM = 4
AXES = {"street": 0, "pipeline": 1, "people": 2}


def _vec_for(text: str) -> list[float]:
    v = [0.0] * DIM
    for word, i in AXES.items():
        if word in text:
            v[i] += 1.0
    if not any(v):
        v[3] = 1.0
    return v


class _Embedder:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    async def __call__(self, doc_id, text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("vector-host down")
        return _vec_for(text)


class _Cursor:
    def __init__(self, rows):
        self.rows = rows

    async def fetchall(self):
        return self.rows


class _Pool:
    def __init__(self, *, tendencies=(), choices=(), acts=(), fail=False):
        self.tendencies, self.choices, self.acts, self.fail = list(tendencies), list(choices), list(acts), fail

    def connection(self):
        pool = self

        class _Conn:
            async def execute(self, sql, params=None):
                if pool.fail:
                    raise RuntimeError("db down")
                if "personality_disposition" in sql:
                    return _Cursor(pool.tendencies)
                if "personality_choice" in sql:
                    return _Cursor(pool.choices)
                if "grammar_acts" in sql:
                    return _Cursor(pool.acts)
                return _Cursor([])

        class _CM:
            async def __aenter__(self):
                return _Conn()

            async def __aexit__(self, *a):
                return False

        return _CM()


def _tendency_row(tid="t-street", axis="street", weight=10.0):
    c = [0.0] * DIM
    c[AXES[axis]] = 1.0
    return {"disposition_id": tid, "label": f"{axis} over pipeline, 9 of 10", "centroid": c, "weight": weight}


def _choice_row(i, *, at, chosen_text="street arrivals", alt_texts=("pipeline logs",), lane="outreach",
                declined=False):
    chosen = None if declined else {"key": f"k{i}", "text": chosen_text, "market_rank": 2}
    alts = [{"key": f"a{i}-{j}", "text": t, "market_rank": j + 1} for j, t in enumerate(alt_texts)]
    return {"choice_id": f"{lane}:{i}", "lane": lane, "occurred_at": at, "chosen": json.dumps(chosen) if chosen else None,
            "alternatives": json.dumps(alts), "declined_all": declined, "care_promoted": False, "act_id": None}


def _values(pool, embed=None, **kw):
    return PersonalityValues(enabled=True, pool_getter=lambda: pool, embed=embed or _Embedder(), **kw)


def _care_want_id(prefix="w"):
    return next(f"{prefix}{i}" for i in range(100) if pv.holdback_arm(f"{prefix}{i}") == pv.ARM_CARE)


def _holdback_want_id(prefix="w"):
    return next(f"{prefix}{i}" for i in range(100) if pv.holdback_arm(f"{prefix}{i}") == pv.ARM_HOLDBACK)


def test_parse_choice_row_reads_families_and_shown_texts():
    rec, shown = parse_choice_row(_choice_row(1, at=NOW))
    assert rec.chosen_family == "hub.outreach" and rec.real_choice
    assert shown.texts == ("street arrivals", "pipeline logs")
    rec2, _ = parse_choice_row(_choice_row(2, at=NOW, declined=True))
    assert rec2.chosen_family is None and rec2.declined_all


def test_refresh_reads_tendencies_and_choices_and_care_matches_the_text():
    pool = _Pool(tendencies=[_tendency_row()], choices=[_choice_row(1, at=NOW - timedelta(hours=1))])
    v = _values(pool)
    snap = asyncio.run(v.refresh(NOW))
    assert len(snap.tendencies) == 1 and len(snap.choices) == 1 and snap.shown_options == 2
    term = asyncio.run(v.term(_care_want_id(), "who parks on the street at night"))
    assert term.arm == "care" and term.care == pytest.approx(0.5) and term.tendency_id == "t-street"
    miss = asyncio.run(v.term(_care_want_id(), "pipeline throughput"))
    assert miss.care == 0.0 and miss.reason == pv.REASON_NO_MATCH


def test_care_fails_open_to_zero_with_a_reason():
    pool = _Pool(tendencies=[_tendency_row()])
    v = _values(pool, embed=_Embedder(fail=True))
    asyncio.run(v.refresh(NOW))
    t = asyncio.run(v.term(_care_want_id(), "street"))
    assert t.care == 0.0 and t.reason == pv.REASON_EMBED_FAILED and v.counts["embed_failed"] == 1
    assert asyncio.run(v.term(_care_want_id(), None)).reason == pv.REASON_NO_TEXT
    unread = _values(_Pool(fail=True))
    asyncio.run(unread.refresh(NOW))
    assert unread.snapshot is None and unread.choices() is None
    assert asyncio.run(unread.term(_care_want_id(), "street")).reason == pv.REASON_UNREAD


def test_holdback_want_gets_no_care_and_off_gets_no_term():
    v = _values(_Pool(tendencies=[_tendency_row()]))
    asyncio.run(v.refresh(NOW))
    t = asyncio.run(v.term(_holdback_want_id(), "street"))
    assert t.arm == "holdback" and t.care == 0.0 and t.endorsement_excluded == "holdback"
    off = PersonalityValues(enabled=False, pool_getter=lambda: _Pool(), embed=_Embedder())
    assert asyncio.run(off.term("w1", "street")) is None and off.choices() is None
    assert off.kick(NOW) is None


def test_the_runaway_guard_caps_a_tendency_shown_above_sixty_percent_for_seven_days(caplog):
    rows = []
    for d in range(1, 8):
        at = datetime.combine((NOW - timedelta(days=d)).date(), datetime.min.time(), tzinfo=timezone.utc) \
            + timedelta(hours=12)
        rows.append(_choice_row(d, at=at, chosen_text="street a", alt_texts=("street b", "street c", "pipeline")))
    v = _values(_Pool(tendencies=[_tendency_row()], choices=rows))
    with caplog.at_level("WARNING"):
        snap = asyncio.run(v.refresh(NOW))
    assert "t-street" in snap.caps and snap.caps["t-street"].mean_share == pytest.approx(0.75)
    assert snap.tendencies[0].cap == pytest.approx(0.8)
    assert "personality_values_tendency_capped tendency=t-street" in caplog.text
    t = asyncio.run(v.term(_care_want_id(), "street"))
    assert t.care == pytest.approx(0.5 * 0.8)


def _state():
    return PhysiologyStateV1(tick_id=f"physiology:{NOW.isoformat()}", generated_at=NOW, constraints=[
        R(constraint="lane:agent", unit="slot_s", level=600.0, budget=3600.0, budget_kind="capacity",
          detail={"slots": 1, "window_sec": 3600.0},
          price={"value": 0.0, "ceiling": 1.0, "bind_state": "slack", "horizon_sec": 3600.0, "why": ""}),
    ])


class _Redis:
    async def get(self, key):
        return _state().model_dump_json()


def _acts():
    out = []
    for i in range(8):
        closed = NOW - timedelta(hours=2 + 3 * i)
        out.append({"act_id": f"a{i}", "actor": "durable.self_inquiry", "opened_at": closed - timedelta(hours=1),
                    "closed_at": closed, "outcome_value": 1.0, "outcome_source": "producer", "signal_id": None,
                    "cost_json": json.dumps({"seconds": 3600.0, "gpu_slot_s_by_lane": {"agent": 1200.0}})})
    return out


def _market(personality, pool):
    published = []

    async def publish(d):
        published.append(d)

    return Market(families=FAMS, families_error=None, pool_getter=lambda: pool, redis_getter=lambda: _Redis(),
                  publish=publish, personality=personality), published


def test_market_bid_records_arm_care_and_endorsement_in_the_decision_trace():
    pool = _Pool(tendencies=[_tendency_row()], acts=_acts())
    values = _values(pool)
    asyncio.run(values.refresh(NOW))
    m, published = _market(values, pool)
    want = WantV1(want_id=_care_want_id("si"), family="durable.self_inquiry", producer="unit", verb="ask", tier=2)
    d = asyncio.run(m.bid(want, NOW, object_text="street parking question"))
    assert "personality:arm=care" in d.warnings
    assert pv.trace_care(d.warnings) == pytest.approx(0.5)
    assert "personality:endorsement=none" in d.warnings
    assert published == [d] and m.health(NOW)["personality_values"]["care"] == 1


def test_market_with_personality_off_decides_exactly_as_before():
    pool = _Pool(acts=_acts())
    off = PersonalityValues(enabled=False, pool_getter=lambda: pool, embed=None)
    m_off, _ = _market(off, pool)
    m_none, _ = _market(None, pool)
    want = WantV1(want_id="w1", family="durable.self_inquiry", producer="unit", verb="ask", tier=2)
    a = asyncio.run(m_off.bid(want, NOW, object_text="street"))
    b = asyncio.run(m_none.bid(want, NOW))
    assert not any(w.startswith("personality:") for w in a.warnings)
    assert a.net == b.net and a.value_rank == b.value_rank and a.warnings == b.warnings


def test_want_object_text_reads_the_question_or_the_title_never_the_prompt():
    assert want_object_text({"brief": {"retrieval_query": "  why  do outreach\nmessages fail? ", "prompt": "x"}}) \
        == "why do outreach messages fail?"
    assert want_object_text({"brief": {"title": "fix(hub): a thing"}}) == "fix(hub): a thing"
    assert want_object_text({"brief": {"prompt": "long instructions"}}) is None
    assert want_object_text({}) is None


def test_a_failed_read_retries_once_per_ttl_not_on_every_bid():
    async def run():
        v = PersonalityValues(enabled=True, pool_getter=lambda: _Pool(fail=True), embed=_Embedder(), ttl_sec=600)
        t1 = v.kick(NOW)
        await t1
        assert v.kick(NOW + timedelta(seconds=5)) is None
        t2 = v.kick(NOW + timedelta(seconds=601))
        await t2
        return v.counts["refresh_failed"]

    assert asyncio.run(run()) == 2


def test_guard_embed_failures_keep_the_previous_caps():
    rows = []
    for d in range(1, 8):
        at = datetime.combine((NOW - timedelta(days=d)).date(), datetime.min.time(), tzinfo=timezone.utc) \
            + timedelta(hours=12)
        rows.append(_choice_row(d, at=at, chosen_text="street a", alt_texts=("street b", "street c", "pipeline")))
    emb = _Embedder()
    v = _values(_Pool(tendencies=[_tendency_row()], choices=rows), embed=emb)
    assert "t-street" in asyncio.run(v.refresh(NOW)).caps
    v._vec.clear()
    emb.fail = True
    snap = asyncio.run(v.refresh(NOW + timedelta(minutes=20)))
    assert snap.caps_kept and snap.guard_embed_failed == snap.shown_options and "t-street" in snap.caps


def _outreach_rows(n, said):
    return [_choice_row(100 + i, at=NOW - timedelta(days=1, minutes=i), declined=not said) for i in range(n)]


def test_market_care_arm_reads_source_c_and_holdback_does_not():
    acts = _acts() + [{"act_id": f"o{i}", "actor": "hub.outreach", "opened_at": NOW - timedelta(hours=5 + i),
                       "closed_at": NOW - timedelta(hours=4 + i), "outcome_value": None, "outcome_source": None,
                       "signal_id": None, "cost_json": "{}"} for i in range(3)]
    pool = _Pool(tendencies=[_tendency_row()], choices=_outreach_rows(30, said=False), acts=acts)
    values = _values(pool)
    asyncio.run(values.refresh(NOW))
    m, _ = _market(values, pool)
    m_off, _ = _market(None, pool)
    care = asyncio.run(m.bid(WantV1(want_id=_care_want_id("o"), family="hub.outreach", producer="unit",
                                    verb="say", tier=2), NOW))
    hold = asyncio.run(m.bid(WantV1(want_id=_holdback_want_id("o"), family="hub.outreach", producer="unit",
                                    verb="say", tier=2), NOW))
    off = asyncio.run(m_off.bid(WantV1(want_id="o-off", family="hub.outreach", producer="unit", verb="say",
                                       tier=2), NOW))
    assert "personality:endorsement=0.0000:n=30" in care.warnings
    assert care.family_weight < hold.family_weight
    assert hold.family_weight == off.family_weight


@pytest.mark.parametrize("hour", [0, 11, 13, 23])
def test_the_runaway_guard_window_covers_seven_complete_days_at_any_time_of_day(hour):
    """Regression: the guard read ``now - 7 days``, which cut the oldest complete day short after noon UTC,
    so no cap could ever form in the afternoon (CI went red at 16:36Z on 2026-11-13)."""
    now = datetime.combine(NOW.date(), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=hour, minutes=30)
    rows = []
    for d in range(1, 8):
        at = datetime.combine((now - timedelta(days=d)).date(), datetime.min.time(), tzinfo=timezone.utc) \
            + timedelta(hours=12)
        rows.append(_choice_row(d, at=at, chosen_text="street a", alt_texts=("street b", "street c", "pipeline")))
    v = _values(_Pool(tendencies=[_tendency_row()], choices=rows))
    assert "t-street" in asyncio.run(v.refresh(now)).caps


def test_a_refresh_at_live_size_does_not_freeze_the_event_loop():
    """Issue #5219: 5.6k shown options against 18 tendencies held the loop for 9-12 s on every refresh."""
    import random
    import time

    rng = random.Random(5219)
    dim, words = 1024, 1500
    vecs = {f"option {i}": [rng.gauss(0, 1) for _ in range(dim)] for i in range(words)}

    async def embed(_doc, text):
        return vecs[text]

    tendencies = [{"disposition_id": f"t{k}", "label": "", "centroid": [rng.gauss(0, 1) for _ in range(dim)],
                   "weight": 10.0} for k in range(18)]
    choices = [_choice_row(i, at=NOW - timedelta(hours=1), chosen_text=f"option {i % words}",
                           alt_texts=(f"option {(i + 1) % words}",)) for i in range(2800)]
    v = _values(_Pool(tendencies=tendencies, choices=choices), embed=embed)

    async def longest_stall():
        worst, done = 0.0, asyncio.create_task(v.refresh(NOW))
        while not done.done():
            t0 = time.perf_counter()
            await asyncio.sleep(0)
            worst = max(worst, time.perf_counter() - t0)
        return worst, done.result()

    worst, snap = asyncio.run(longest_stall())
    assert snap.shown_options == 5600 and snap.guard_embed_failed == 0 and snap.shown_matched > 0
    assert snap.match_checked == 20 and snap.match_differs == 0 and snap.match_ms > 0
    assert worst < 2.0, f"the refresh held the event loop for {worst:.1f} s"


def test_match_uncapped_names_the_same_winner_as_best_tendency():
    import random

    rng = random.Random(7)
    ts = [pv.Tendency(f"t{k}", "", pv.unit([rng.gauss(0, 1) for _ in range(DIM)]), rng.uniform(0, 40), 0.1)
          for k in range(6)]
    ts.append(pv.Tendency("short", "", pv.unit([1.0, 1.0]), 1e6))          # another embedding length
    ts.append(pv.Tendency("twin", "", ts[0].direction, ts[0].weight))      # a tie: the first one wins
    vecs = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(300)]
    vecs += [[-x for x in ts[0].direction], [0.0] * DIM, [float("nan")] * DIM, [2.0, 1.0], list(ts[0].direction)]

    def one(v):
        best, _c, score = pv.best_tendency(v, ts, with_cap=False)
        return best.disposition_id if best is not None and score > 0 else None

    want = [one(v) for v in vecs]
    assert match_uncapped(vecs, ts) == want
    assert None in want and "short" in want and len(set(want)) > 5         # every branch is really compared
    assert match_uncapped(vecs, []) == [None] * len(vecs)
    assert match_uncapped([], ts) == []


# --- the guard's background fill (issue #5829) ------------------------------------------------------------


def _shown_options(n):
    """n distinct shown options, two per choice, yesterday."""
    return [_choice_row(i, at=NOW - timedelta(days=1), chosen_text=f"street {2 * i}", alt_texts=(f"street {2 * i + 1}",))
            for i in range(n // 2)]


class _SlowEmbedder:
    """vector-host: one text at a time, ``sec`` each."""

    def __init__(self, sec):
        self.sec, self.texts, self.now, self.most = sec, [], 0, 0

    async def __call__(self, doc_id, text):
        self.texts.append(text)
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            await asyncio.sleep(self.sec)
        finally:
            self.now -= 1
        return _vec_for(text)


def test_a_cold_cache_on_a_slow_embedder_fills_over_refreshes_and_asks_for_each_text_once():
    async def run():
        emb = _SlowEmbedder(0.01)
        v = _values(_Pool(tendencies=[_tendency_row()], choices=_shown_options(60)), embed=emb, guard_wait_sec=0.1)
        first = await v.refresh(NOW)
        snaps = [first]
        while snaps[-1].guard_embed_failed and len(snaps) < 50:
            snaps.append(await v.refresh(NOW + timedelta(minutes=5 * len(snaps))))
        return v, emb, snaps

    v, emb, snaps = asyncio.run(run())
    first, last = snaps[0], snaps[-1]
    # The first refresh lands with most options unread: the tendencies are usable, the guard says it cannot judge.
    assert first.tendencies and first.caps_kept and 0 < first.guard_embed_failed < 60
    assert len(snaps) > 2 and last.guard_embed_failed == 0 and not last.caps_kept and last.shown_matched == 60
    assert sorted(emb.texts) == sorted(set(emb.texts)) and len(emb.texts) == 60 and emb.most == 1


def test_a_dead_embedder_costs_a_few_calls_per_refresh_not_one_per_option(caplog):
    async def run():
        emb = _Embedder(fail=True)
        v = _values(_Pool(tendencies=[_tendency_row()], choices=_shown_options(60)), embed=emb)
        per_refresh = []
        for i in range(3):
            before = emb.calls
            snap = await v.refresh(NOW + timedelta(minutes=5 * i))
            per_refresh.append(emb.calls - before)
            assert snap.caps_kept and snap.guard_embed_failed == 60
        emb.fail = False
        return per_refresh, await v.refresh(NOW + timedelta(minutes=20))

    with caplog.at_level("WARNING"):
        per_refresh, back = asyncio.run(run())
    assert per_refresh == [3, 3, 3]
    assert "personality_values_guard_fill asked=60 read=0 failed=3 not_tried=57 errors={'RuntimeError': 3}" in caplog.text
    assert back.guard_embed_failed == 0 and not back.caps_kept      # it recovers by itself


def test_texts_the_embedder_always_refuses_do_not_block_the_others():
    bad = {"street 0", "street 1", "street 2", "street 3"}

    async def embed(_doc, text):
        if text in bad:
            raise ValueError("refused")
        return _vec_for(text)

    async def run():
        v = _values(_Pool(tendencies=[_tendency_row()], choices=_shown_options(60)), embed=embed)
        return [(await v.refresh(NOW + timedelta(minutes=5 * i))).guard_embed_failed for i in range(4)]

    left = asyncio.run(run())
    assert left[0] == 60 and left[-1] == 4


def test_the_most_shown_options_are_read_first():
    async def run():
        emb = _SlowEmbedder(0.0)
        rows = _shown_options(20) + [_choice_row(100 + i, at=NOW - timedelta(hours=30), chosen_text="people",
                                                 alt_texts=()) for i in range(5)]
        await _values(_Pool(tendencies=[_tendency_row()], choices=rows), embed=emb).refresh(NOW)
        return emb.texts

    assert asyncio.run(run())[0] == "people"


def test_closing_stops_the_fill():
    async def run():
        emb = _SlowEmbedder(0.02)
        v = _values(_Pool(tendencies=[_tendency_row()], choices=_shown_options(60)), embed=emb, guard_wait_sec=0.01)
        await v.refresh(NOW)
        await v.aclose()
        await asyncio.sleep(0.01)
        asked = len(emb.texts)
        await asyncio.sleep(0.1)
        return asked, len(emb.texts)

    asked, later = asyncio.run(run())
    assert asked == later < 60


def test_a_refresh_lands_inside_the_refreshers_own_wait():
    import app.personality_values as apv
    import app.physiology_market as pm

    assert apv.GUARD_WAIT_SEC <= pm.REFRESH_TIMEOUT_SEC / 2


def test_a_bid_gives_up_on_a_slow_embed_but_the_next_bid_has_it():
    async def run():
        v = _values(_Pool(tendencies=[_tendency_row()]), embed=_SlowEmbedder(0.05), embed_timeout_sec=0.01)
        await v.refresh(NOW)
        a = await v.term(_care_want_id(), "street")
        await asyncio.sleep(0.1)
        return a, await v.term(_care_want_id(), "street"), v.counts

    a, b, counts = asyncio.run(run())
    assert a.care == 0.0 and a.reason == pv.REASON_EMBED_FAILED and b.care == pytest.approx(0.5)
    assert counts["care_text_new"] == 1 and counts["care_text_cached"] == 1 and counts["embed_failed"] == 1


def test_the_live_market_gives_the_embedder_longer_than_a_bid_waits(monkeypatch):
    """One 1 s timeout for both was the bug (issue #5829): a text slower than a bid's wait never reached the cache."""
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused")      # app.main reads its settings on import
    import app.main as main
    import app.personality_driver as driver
    from app.settings import Settings

    seen = {}

    def http_embedder(url, *, timeout_sec):
        seen["timeout"] = timeout_sec
        return _Embedder(), None

    monkeypatch.setattr(driver, "http_embedder", http_embedder)
    monkeypatch.setattr(main, "_settings", Settings(POSTGRES_URI="postgresql://unused", PHYSIOLOGY_PERSONALITY_VALUES="on",
                                                    PHYSIOLOGY_PERSONALITY_EMBED_TIMEOUT_SEC=1.0))
    market = main._build_market()
    assert market.personality._embed_timeout == 1.0 and seen["timeout"] == 30.0


def _seven_days(street_per_day, other_per_day):
    """Distinct texts on each of the 7 judged days."""
    rows = []
    for d in range(1, 8):
        at = datetime.combine((NOW - timedelta(days=d)).date(), datetime.min.time(), tzinfo=timezone.utc) \
            + timedelta(hours=12)
        texts = [f"street {d}-{i}" for i in range(street_per_day)] + [f"pipeline {d}-{i}" for i in range(other_per_day)]
        rows.append(_choice_row(d, at=at, chosen_text=texts[0], alt_texts=tuple(texts[1:])))
    return rows


@pytest.mark.parametrize("street,other,unread,kept", [
    (8, 0, lambda t: t.startswith("street 1-"), True),        # one whole day unread, 14%: that day is unknown
    (13, 7, lambda t: t.endswith("-0"), True),                # a true 65%, 10% unread spread over every day
    (10, 10, lambda t: t.endswith("-0"), False),              # 50%: capped before, and no unread option can save it
])
def test_unread_options_below_the_limit_do_not_lift_a_cap_they_could_decide(street, other, unread, kept):
    async def embed(_doc, text):
        if unread(text):
            raise RuntimeError("unread")
        return _vec_for(text)

    async def run():
        v = _values(_Pool(tendencies=[_tendency_row()], choices=_seven_days(8, 0)))
        before = await v.refresh(NOW)
        v._vec.clear()
        v._embed, v._pool_getter = embed, lambda: _Pool(tendencies=[_tendency_row()], choices=_seven_days(street, other))
        for i in range(8):
            snap = await v.refresh(NOW + timedelta(seconds=i))
        return before, snap

    before, snap = asyncio.run(run())
    assert "t-street" in before.caps
    assert 0 < snap.guard_embed_failed <= 0.2 * snap.shown_options and not snap.caps_kept
    assert ("t-street" in snap.caps) is kept
    if kept:
        assert snap.caps["t-street"] == before.caps["t-street"]


def test_bids_on_one_text_share_one_request():
    async def run():
        emb = _SlowEmbedder(0.05)
        v = _values(_Pool(tendencies=[_tendency_row()]), embed=emb, embed_timeout_sec=5.0)
        await v.refresh(NOW)
        terms = await asyncio.gather(*(v.term(_care_want_id(), "street") for _ in range(6)))
        return emb.texts, terms, v._in_flight

    texts, terms, left = asyncio.run(run())
    assert texts == ["street"] and all(t.care == pytest.approx(0.5) for t in terms) and not left
