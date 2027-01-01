"""Reveries that ask, Patch 1: gate tests for the spec's acceptance checks 2-6 and 8
(docs/superpowers/specs/2026-11-18-reverie-questions-design.md).

2 quiet gate (pure); 3 each seed reader from a fixture; 4 refusals (bad ref, near-duplicate, machinery
words); 5 focus routing (cap, origin, keep-pending: Hub half in services/orion-hub/tests/test_curiosity_focus.py);
6 far memory never serves a superseded memory; 8 the retired producers are gone (static).
"""

from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

NOW = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]


def seeds():
    return importlib.import_module("app.reverie_seeds")


def rev():
    return importlib.import_module("app.reverie")


def gate(**kw):
    s = seeds()
    base = dict(now=NOW, arousal_level="idle", last_winner_at=NOW - timedelta(minutes=20),
                latest_tick_at=NOW - timedelta(seconds=20), rows_since_stretch=0, rows_last_24h=0)
    base.update(kw)
    return s.quiet_gate(s.QuietGateInputs(**base), min_calm_sec=600, max_per_day=8)


# --- 2. the quiet gate -----------------------------------------------------------------------------


def test_gate_opens_when_idle_and_calm_long_enough():
    d = gate()
    assert d.open and d.reason == "open" and d.calm_sec == 1200
    assert d.stretch_start == NOW - timedelta(minutes=20)


def test_gate_shut_when_engaged_even_if_calm():
    assert gate(arousal_level="engaged").reason == "arousal_not_idle"
    assert gate(arousal_level="strained").reason == "arousal_not_idle"


def test_gate_shut_when_arousal_unknown():
    assert gate(arousal_level=None).reason == "arousal_unknown"
    assert gate(arousal_level="unknown").reason == "arousal_unknown"


def test_gate_shut_when_idle_but_something_won_attention_recently():
    d = gate(last_winner_at=NOW - timedelta(seconds=30))
    assert not d.open and d.reason == "calm_too_short"


def test_gate_shut_for_a_short_calm_stretch():
    d = gate(last_winner_at=NOW - timedelta(minutes=9, seconds=59))
    assert not d.open and d.reason == "calm_too_short"


def test_gate_shut_when_the_broadcast_is_dead_not_calm():
    assert gate(latest_tick_at=NOW - timedelta(minutes=6)).reason == "broadcast_stale"
    assert gate(latest_tick_at=None).reason == "broadcast_stale"


def test_one_reverie_per_stretch_and_daily_cap_and_off_switch():
    assert gate(rows_since_stretch=1).reason == "stretch_spent"
    assert gate(rows_last_24h=8).reason == "daily_cap"
    s = seeds()
    off = s.quiet_gate(s.QuietGateInputs(now=NOW, arousal_level="idle", last_winner_at=None,
                                         latest_tick_at=NOW, rows_since_stretch=0, rows_last_24h=0),
                       min_calm_sec=600, max_per_day=0)
    assert off.reason == "disabled"


def test_three_lane_refusals_give_up_the_stretch():
    assert gate(lane_refusals_this_stretch=2).open
    assert gate(lane_refusals_this_stretch=3).reason == "lane_refused_stretch"


def test_quiet_gate_ignores_waiting_count():
    """Backlog pause is seed-scoped in the worker; the pure gate stays open on a full waiting list."""
    s = seeds()
    base = dict(now=NOW, arousal_level="idle", last_winner_at=NOW - timedelta(minutes=20),
                latest_tick_at=NOW - timedelta(seconds=20), rows_since_stretch=0, rows_last_24h=0,
                waiting_count=3)
    open_full = s.quiet_gate(s.QuietGateInputs(**base), min_calm_sec=600, max_per_day=8, max_waiting=3)
    assert open_full.open
    open_zero = s.quiet_gate(s.QuietGateInputs(**base), min_calm_sec=600, max_per_day=8, max_waiting=0)
    assert open_zero.open


def test_no_winner_in_a_day_starts_the_stretch_at_the_lookback_edge():
    d = gate(last_winner_at=None)
    assert d.open and d.stretch_start == NOW - seeds().STRETCH_LOOKBACK


# --- 3. seed readers from fixtures -----------------------------------------------------------------


def _miss(eid, seen, label="Neighbor A"):
    start = datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc)  # 07:00 Denver
    return {"expectation_id": eid, "stream_id": "walkway", "subject_key": f"individual:{eid}", "label": label,
            "day_kind": "weekday", "window_start": start, "window_end": start + timedelta(hours=1),
            "support_days": 14, "persons_seen": seen}


def test_absence_clean_and_unrecognised_are_worded_apart():
    out = seeds().absence_seeds([_miss("e1", 0), _miss("e2", 5)], tz_name="America/Denver", spent_refs=set())
    clean, unrec = out
    assert clean.evidence == "clean" and clean.refs == ["vision_percept_expectation:e1"]
    assert "between 07:00 and 08:00 on weekdays (14 days of support)" in clean.material
    assert "nobody passed" in clean.material
    assert unrec.evidence == "unrecognised"
    assert "detected a person in 5 frame(s)" in unrec.material and "Whether Neighbor A came is unknown" in unrec.material
    # Never phrased as an absence: no "did not come", "didn't come", "nobody passed".
    for words in ("did not come", "didn't come", "nobody passed", "no person at all"):
        assert words not in unrec.material
    assert clean.thread_key == "absence:individual:e1"


def test_absence_skips_spent_refs_and_unnamed_rows():
    out = seeds().absence_seeds([_miss("e1", 0), _miss("e2", 0, label="  ")], tz_name="America/Denver",
                                spent_refs={"vision_percept_expectation:e1"})
    assert out == []


def _bin(faculty, b, n, p, rate):
    return {"faculty": faculty, "bin": b, "n": n, "mean_p": p, "rate": rate}


def test_lost_bet_only_real_calibration_gaps():
    rows = [
        _bin("more_steps_than_usual", 1, 60, 0.15, 0.37),  # gap 0.22, se ~0.046 -> gap
        _bin("more_steps_than_usual", 8, 60, 0.84, 0.54),  # gap 0.30 -> gap
        _bin("more_steps_than_usual", 5, 60, 0.55, 0.58),  # calibrated
        _bin("asks_a_question", 1, 19, 0.15, 0.60),  # n < 20: one bad roll is not a gap
        _bin("asks_a_question", 3, 400, 0.35, 0.45),  # gap 0.10 < 0.15
    ]
    out = seeds().lost_bet_seeds(rows, spent_refs=set())
    assert [s.refs[0] for s in out] == ["self_bet_bin:more_steps_than_usual:0.8-0.9",
                                        "self_bet_bin:more_steps_than_usual:0.1-0.2"]
    top = out[0]
    assert "stated 0.8-0.9 (on average 0.84): it happened 54% of the time, n=60" in top.material
    assert "0.1-0.2" in top.material  # the faculty's other bins are shown
    spent = seeds().lost_bet_seeds(rows, spent_refs={"self_bet_bin:more_steps_than_usual:0.8-0.9"})
    assert [s.refs[0] for s in spent] == ["self_bet_bin:more_steps_than_usual:0.1-0.2"]


def test_lost_bet_gap_must_beat_two_standard_errors():
    # gap 0.16 but n=20 at p=0.5: se = 0.112, 2 se = 0.224 > 0.16 -> noise.
    assert seeds().lost_bet_seeds([_bin("f", 5, 20, 0.5, 0.66)], spent_refs=set()) == []


# --- 6. far memory: centered cosine, band, live records only ---------------------------------------


def _far_fixture():
    s = seeds()
    day = datetime(2026, 1, 1, tzinfo=timezone.utc)
    docs, vectors = {}, {}
    # anchor: newest record. Others: decreasing similarity along one axis, plus noise dims.
    docs["episode_memory:anchor"] = s.LivedDoc("episode_memory:anchor", "the newest memory", day + timedelta(days=300),
                                               day + timedelta(days=300))
    vectors["episode_memory:anchor"] = [1.0, 0.0, 0.0]
    for i in range(1, 31):
        did = f"episode_memory:m{i:02d}"
        docs[did] = s.LivedDoc(did, f"memory {i}", day + timedelta(days=i), day + timedelta(days=i))
        vectors[did] = [1.0 - i / 31.0, (i % 3) / 10.0, i / 31.0]
    return docs, vectors


def test_centered_cosine_ranks_nearest_first():
    docs, vectors = _far_fixture()
    ranked = seeds().centered_cosine_ranks("episode_memory:anchor", vectors)
    assert len(ranked) == 30 and "episode_memory:anchor" not in [d for d, _ in ranked]
    assert all(ranked[i][1] >= ranked[i + 1][1] for i in range(len(ranked) - 1))


def test_far_memory_seed_takes_the_band_and_the_oldest_in_it():
    docs, vectors = _far_fixture()
    seed = seeds().far_memory_seed(docs, vectors, band=(5, 25), spent_refs=set())
    ranked = [d for d, _ in seeds().centered_cosine_ranks("episode_memory:anchor", vectors)]
    band = ranked[4:25]
    assert seed.refs[0] == "episode_memory:anchor" and seed.refs[1] in band
    assert seed.refs[1] == min(band, key=lambda d: docs[d].occurred_at)
    assert "related to it but not the same" in seed.material


def test_far_memory_never_serves_a_superseded_memory():
    """A vector whose doc is not in the live snapshot (superseded, rejected, expired, removed) is dropped
    before ranking: it can never be the partner, even when it sits right in the band."""
    docs, vectors = _far_fixture()
    s = seeds()
    first = s.far_memory_seed(docs, vectors, band=(5, 25), spent_refs=set())
    superseded = first.refs[1]
    live = {k: v for k, v in docs.items() if k != superseded}  # the serving gate dropped it
    for _ in range(25):
        seed = s.far_memory_seed(live, vectors, band=(5, 25), spent_refs=set())
        if seed is None:
            break
        assert superseded not in seed.refs
        live = {k: v for k, v in live.items() if k != seed.refs[1]}
    # And an anchor that is not live is never used either.
    no_anchor = {k: v for k, v in docs.items() if k != "episode_memory:anchor"}
    seed = s.far_memory_seed(no_anchor, vectors, band=(5, 25), spent_refs=set())
    assert seed is None or "episode_memory:anchor" not in seed.refs


def test_far_memory_live_read_goes_through_the_recall_serving_gate():
    src = (SERVICE / "app" / "store.py").read_text()
    assert "from orion.memory.lived_memory import fetch_live_records" in src
    rsrc = (SERVICE / "app" / "reverie.py").read_text()
    assert "load_live_lived_memory()" in rsrc and "docs = {r.doc_id" in rsrc


# --- the picker --------------------------------------------------------------------------------------


def test_picker_takes_the_least_recently_used_kind_with_material():
    s = seeds()
    a = s.absence_seeds([_miss("e1", 0)], tz_name="America/Denver", spent_refs=set())
    b = s.lost_bet_seeds([_bin("f", 1, 60, 0.15, 0.40)], spent_refs=set())
    last = {"absence": NOW - timedelta(hours=1), "lost_bet": NOW - timedelta(days=2), "far_memory": NOW}
    assert s.pick_seed({"absence": a, "lost_bet": b}, last).kind == "lost_bet"
    assert s.pick_seed({"absence": a, "lost_bet": []}, last).kind == "absence"
    assert s.pick_seed({}, last) is None
    assert s.kinds_by_least_recent({})[0] == "absence"  # never used first, fixed order on ties


def test_lazy_picker_reads_a_kind_only_when_needed_and_survives_a_failing_reader():
    s, r = seeds(), rev()
    calls = []

    async def boom(spent):
        calls.append("absence")
        raise RuntimeError("db down")

    async def bets(spent):
        calls.append("lost_bet")
        return s.lost_bet_seeds([_bin("f", 1, 60, 0.15, 0.40)], spent_refs=spent)

    async def far(spent):
        calls.append("far_memory")
        return []

    seed = asyncio.run(r.pick_seed_lazily(s.kinds_by_least_recent({}), {"absence": boom, "lost_bet": bets, "far_memory": far}, set()))
    assert seed.kind == "lost_bet" and calls == ["absence", "lost_bet"]


# --- 4. refusals ---------------------------------------------------------------------------------------


def _seed():
    return seeds().lost_bet_seeds([_bin("more_steps_than_usual", 1, 60, 0.15, 0.37)], spent_refs=set())[0]


REF = "self_bet_bin:more_steps_than_usual:0.1-0.2"


def check(answer, **kw):
    kw.setdefault("open_texts", [])
    return rev().check_question(answer, seed=_seed(), **kw)


def test_an_answer_naming_its_seed_ref_passes():
    out = check({"question": "Which kinds of turns do I call short that run long?", "why": "my bets miss",
                 "refs": [REF], "cites": [], "none_reason": None})
    assert out["refused_reason"] is None and out["refs"] == [REF]


def test_a_ref_not_in_the_seed_is_refused():
    out = check({"question": "Why?", "refs": [REF, "episode_memory:x"]})
    assert out["refused_reason"] == "ref_not_in_seed" and "episode_memory:x" in out["refused_detail"]
    assert check({"question": "Why?", "refs": []})["refused_reason"] == "no_refs"


def test_a_near_duplicate_of_an_open_question_is_refused():
    open_texts = ["Which kinds of turns do I call short that actually run long?"]
    out = check({"question": "Which kinds of turns do I call short that run long?", "refs": [REF]},
                open_texts=open_texts)
    assert out["refused_reason"] == "near_duplicate"
    assert check({"question": "What changed in the walkway camera's angle last week?", "refs": [REF]},
                 open_texts=open_texts)["refused_reason"] is None


def test_machinery_words_are_refused():
    out = check({"question": "Why does the coalition keep winning the substrate?", "refs": [REF]})
    assert out["refused_reason"] == "machinery_words"


def test_too_long_unparseable_and_none_reason():
    assert check({"question": "x" * 301, "refs": [REF]})["refused_reason"] == "too_long"
    assert rev().check_question(None, seed=_seed(), open_texts=[])["refused_reason"] == "unparseable"
    assert check({"question": None, "none_reason": None})["refused_reason"] == "unparseable"
    none = check({"question": None, "none_reason": "Too few bets to tell."})
    assert none["refused_reason"] is None and none["none_reason"] == "Too few bets to tell."


def test_cites_are_only_shown_experience_ids():
    out = check({"question": "Q about my bets?", "refs": [REF], "cites": ["experience:a", "experience:zzz"]},
                now_event_ids=["a", "b"])
    assert out["cites"] == ["a"]


def test_parse_model_answer_reads_json_inside_text():
    r = rev()
    assert r.parse_model_answer('noise {"question": "q", "refs": []} trailing') == {"question": "q", "refs": []}
    assert r.parse_model_answer("no json") is None
    assert r.parse_model_answer({"a": 1}) == {"a": 1}


# --- the question call --------------------------------------------------------------------------------


def test_plan_request_is_the_reverie_question_verb_on_the_agent_lane_with_seed_and_now_only():
    r = rev()
    req = r.build_question_plan_request(_seed(), correlation_id="c1", orion_now="[experience:a] x")
    assert req.plan.verb_name == "reverie_question"
    assert req.args.extra["llm_route"] == "agent" and req.args.extra["execution_lane"] == "agent"
    assert set(req.context) == {"seed_kind", "seed_material", "seed_refs", "seed_evidence", "user_message",
                                "mode", "orion_now", "chat_template_kwargs", "structured_output_method", "max_tokens"}
    assert req.plan.metadata["recall_enabled_default"] == "false"


def test_question_call_turns_thinking_off_and_leaves_room_for_the_json():
    """Regression (live 2026-11-24): the agent lane thinks by default; at the gateway's 512-token default every
    reverie call ran out mid-reasoning and 7 of 8 were stored as unparseable."""
    r = rev()
    req = r.build_question_plan_request(_seed(), correlation_id="c1")
    assert req.context["chat_template_kwargs"] == {"enable_thinking": False}
    assert req.context["max_tokens"] >= 1024


def test_prompt_renders_the_seed_and_warns_on_unrecognised():
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(str(REPO / "orion" / "cognition" / "prompts")))
    s = seeds().absence_seeds([_miss("e2", 3)], tz_name="America/Denver", spent_refs=set())[0]
    text = env.get_template("reverie_question.j2").render(seed_kind=s.kind, seed_material=s.material,
                                                          seed_refs=s.refs, seed_evidence=s.evidence)
    assert "vision_percept_expectation:e2" in text and "Do not say they did not come" in text
    assert '"none_reason"' in text and "orion_now" not in text


# --- one poll, end to end with fakes --------------------------------------------------------------------


class Fake:
    def __init__(self, *, level="idle", ask_raises=None, answer=None, routes=0, now_seed=None,
                 threads_enabled=False, route_result=None, routes_raise=None):
        self.level, self.ask_raises, self.routes = level, ask_raises, routes
        self.now_seed, self.now_refs = dict(now_seed or {}), None
        self.threads_enabled = threads_enabled
        self.route_result = route_result
        self.routes_raise = routes_raise
        self.answer = answer if answer is not None else {
            "question": "Which kinds of turns do I call short that run long?", "why": "bets miss",
            "refs": [REF], "cites": ["experience:e1"], "none_reason": None}
        self.persisted, self.routed, self.updates, self.uses, self.asked = [], [], [], [], 0

    def deps(self):
        r = rev()

        async def arousal():
            return self.level

        async def gate_rows():
            return {"last_winner_at": NOW - timedelta(minutes=30), "latest_tick_at": NOW,
                    "rows_since_stretch": len(self.persisted), "rows_last_24h": len(self.persisted),
                    "waiting_count": int(getattr(self, "waiting_count", 0) or 0)}

        async def state():
            return {"last_used": {}, "spent_refs": set(), "threads": {}}

        async def bets(spent):
            return [_seed()]

        async def empty(spent):
            return []

        async def open_texts():
            return []

        async def now_cue(corr, run_ref, refs=()):
            self.now_refs = tuple(refs)
            return r.NowCue(now_block="[experience:e1] x", shown_id="s1", shown_event_ids=("e1",),
                            seed_refs_by_event=self.now_seed)

        async def ask(seed, corr, now_block, thread=None):
            self.asked += 1
            if self.ask_raises:
                raise self.ask_raises
            return self.answer, "model-x"

        async def persist(q):
            self.persisted.append(q)
            return True

        async def routes():
            if self.routes_raise:
                raise self.routes_raise
            return self.routes

        async def route(q):
            self.routed.append(q)
            if self.route_result is not None:
                return self.route_result
            return "focus:f1", "queued"

        async def update(qid, to, note, offer_status=None):
            self.updates.append((qid, to, note, offer_status))
            return True

        async def use(cue, q):
            self.uses.append((cue.shown_id, q.cites))

        return r.ReverieDeps(read_arousal=arousal, gate_rows=gate_rows, seed_state=state,
                             seed_readers={"absence": empty, "lost_bet": bets, "far_memory": empty},
                             open_texts=open_texts, now_cue=now_cue, ask=ask, persist=persist,
                             focus_routes_24h=routes, route=route, update_route=update, record_use=use,
                             now=lambda: NOW, threads_enabled=self.threads_enabled)


@pytest.fixture
def clean_state():
    r = rev()
    r._STRETCH_REFUSALS.clear()
    r._STRETCH_NO_MATERIAL.clear()
    yield r


def test_a_quiet_poll_writes_one_question_routes_it_and_records_the_cites(clean_state):
    f = Fake()
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.accepted and q.seed_kind == "lost_bet" and q.routed_to == "focus:f1" and q.cites == ["e1"]
    assert len(f.persisted) == 1 and f.updates == [(q.question_id, "focus:f1", "queued", "sent")]
    assert f.uses == [("s1", ["e1"])]
    # The stretch is spent: the next poll writes nothing.
    assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None and len(f.persisted) == 1


def test_the_poll_holds_the_seed_refs_and_cites_the_shown_row_it_grew_from(clean_state):
    """Rate finding on #3429: the model named no cite, but the shown row e1 is about the seed's ref and the
    question names that ref, so the stored row and the close both carry e1."""
    answer = {"question": "Which kinds of turns do I call short that run long?", "why": "bets miss",
              "refs": [REF], "cites": [], "none_reason": None}
    f = Fake(answer=answer, now_seed={"e1": (REF,)})
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert f.now_refs == (REF,)
    assert q.cites == ["e1"] and f.persisted[0].cites == ["e1"] and f.uses == [("s1", ["e1"])]
    assert f.persisted[0].seed_cites == ["e1"]  # code wrote it; the model named none


def test_a_failed_persist_posts_only_the_models_cites(clean_state):
    """#4090 review: a code cite must point at a stored row, so a question that failed to save posts none."""
    answer = {"question": "Which kinds of turns do I call short that run long?", "why": "bets miss",
              "refs": [REF], "cites": [], "none_reason": None}
    f = Fake(answer=answer, now_seed={"e1": (REF,)})
    deps = f.deps()

    async def fail(q):
        return False

    deps.persist = fail
    assert asyncio.run(clean_state.run_reverie_once(deps)) is None
    assert f.uses == [("s1", [])]


def test_engaged_arousal_writes_nothing(clean_state):
    f = Fake(level="engaged")
    assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None and f.asked == 0


def test_waiting_backlog_pauses_focus_mint_with_no_model_call(clean_state, monkeypatch):
    """Poll choke: focus waiting ≥ max pauses focus seeds (Fake has only lost_bet) -> asked stays 0."""
    monkeypatch.setattr(clean_state.settings, "reverie_waiting_backlog_max", 3)
    f = Fake(threads_enabled=True)
    f.waiting_count = 3
    assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None and f.asked == 0
    assert clean_state.REVERIE_SKIP_COUNTS.get("backlog_waiting", 0) >= 1
    f.waiting_count = 2
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q is not None and f.asked == 1


def test_waiting_backlog_still_mints_pool_kinds(clean_state, monkeypatch):
    """Focus waiting jam must not kill body_change / contradiction (they never use the slot)."""
    monkeypatch.setattr(clean_state.settings, "reverie_waiting_backlog_max", 3)
    body_ref = "commit:abcdef1234567890abcdef1234567890abcdef12"
    answer = {"question": "Did this change what I attend to?", "why": "code moved",
              "refs": [body_ref], "cites": ["experience:e1"], "none_reason": None}
    f = Fake(answer=answer, threads_enabled=True)
    f.waiting_count = 3
    deps = f.deps()
    s = seeds()

    async def bodies(spent):
        return s.body_change_seeds(
            [s.BodyCommit(body_ref.split(":", 1)[1], "2026-12-06", "fix gate", ("orion/foo.py",))],
            spent_refs=spent,
        )

    async def empty(spent):
        return []

    deps.seed_readers = {
        "absence": empty, "lost_bet": empty, "far_memory": empty,
        "rehearse": empty, "body_change": bodies, "contradiction": empty,
    }

    async def fake_self_route(question):
        return "self_question:anatomy.reverie.body_change.x", "minted"

    monkeypatch.setattr(clean_state, "route_to_self_question", fake_self_route)
    q = asyncio.run(clean_state.run_reverie_once(deps))
    assert q is not None and q.seed_kind == "body_change" and f.asked == 1


def test_waiting_backlog_still_continues_pool_kind_thread(clean_state, monkeypatch):
    """Focus waiting jam must not halt a body_change/contradiction continuation (pool route)."""
    import dataclasses

    from app.reverie_threads import ThreadContinuation

    monkeypatch.setattr(clean_state.settings, "reverie_waiting_backlog_max", 3)
    body_ref = "commit:abcdef1234567890abcdef1234567890abcdef12"
    answer = {"question": "Did the next dig change what I attend to?", "why": "follow the dig",
              "refs": [body_ref], "cites": ["experience:e1"], "none_reason": None}
    f = Fake(answer=answer, threads_enabled=True)
    f.waiting_count = 3
    cont = ThreadContinuation(
        thread_id="pool-T", thread_key=f"body_change:{body_ref}", seed_kind="body_change",
        seed_refs=(body_ref,), seed_material="sandbox commit touched the quiet gate",
        earlier_question="Did this change what I attend to?", dig_found="the dig left a trail",
        still_open="does the next path still matter?", dug_question_id="q-prev", dug_at=NOW,
    )

    async def thread_rows():
        return [], {}

    async def empty(spent):
        return []

    async def fake_self_route(question):
        return "self_question:anatomy.reverie.body_change.x", "minted"

    async def read_threads_stub(deps):
        book = clean_state.ThreadBook(continuations=[cont])
        return book

    monkeypatch.setattr(clean_state, "read_threads", read_threads_stub)
    monkeypatch.setattr(clean_state, "route_to_self_question", fake_self_route)
    deps = dataclasses.replace(
        f.deps(), threads_enabled=True, thread_rows=thread_rows,
        seed_readers={
            "absence": empty, "lost_bet": empty, "far_memory": empty,
            "rehearse": empty, "body_change": empty, "contradiction": empty,
        },
    )
    q = asyncio.run(clean_state.run_reverie_once(deps))
    assert q is not None and q.seed_kind == "body_change" and q.thread_id == "pool-T" and f.asked == 1


def test_waiting_backlog_halts_focus_kind_continuation(clean_state, monkeypatch):
    """Focus waiting jam must still skip a lost_bet (focus) continuation."""
    import dataclasses

    from app.reverie_threads import ThreadContinuation

    monkeypatch.setattr(clean_state.settings, "reverie_waiting_backlog_max", 3)
    f = Fake()
    f.waiting_count = 3
    cont = ThreadContinuation(
        thread_id="focus-T", thread_key="lost_bet:x", seed_kind="lost_bet",
        seed_refs=(REF,), seed_material="a bet I keep losing",
        earlier_question="Which fetches did I bet on and skip?", dig_found="missed again",
        still_open="is the next fetch the same miss?", dug_question_id="q-prev", dug_at=NOW,
    )

    async def thread_rows():
        return [], {}

    async def empty(spent):
        return []

    async def read_threads_stub(deps):
        return clean_state.ThreadBook(continuations=[cont])

    monkeypatch.setattr(clean_state, "read_threads", read_threads_stub)
    deps = dataclasses.replace(
        f.deps(), threads_enabled=True, thread_rows=thread_rows,
        seed_readers={
            "absence": empty, "lost_bet": empty, "far_memory": empty,
            "rehearse": empty, "body_change": empty, "contradiction": empty,
        },
    )
    assert asyncio.run(clean_state.run_reverie_once(deps)) is None and f.asked == 0
    assert clean_state.REVERIE_SKIP_COUNTS.get("backlog_waiting", 0) >= 1


def test_body_change_poll_routes_to_self_question_not_focus(clean_state, monkeypatch):
    """Poll choke point: accepted body_change mints self_question:* and never calls deps.route."""
    body_ref = "commit:abcdef1234567890abcdef1234567890abcdef12"
    sha = body_ref.split(":", 1)[1]
    answer = {"question": "Did this change what I attend to?", "why": "code moved",
              "refs": [body_ref], "cites": ["experience:e1"], "none_reason": None}
    f = Fake(answer=answer)
    deps = f.deps()
    s = seeds()

    async def bodies(spent):
        return s.body_change_seeds(
            [s.BodyCommit(sha, "2026-12-06", "fix gate", ("orion/foo.py",))], spent_refs=spent,
        )

    async def empty(spent):
        return []

    deps.seed_readers = {
        "absence": empty, "lost_bet": empty, "far_memory": empty,
        "rehearse": empty, "body_change": bodies, "contradiction": empty,
    }

    async def fake_self_route(question):
        f.self_routed = question
        return "self_question:anatomy.reverie.body_change.x", "minted"

    monkeypatch.setattr(clean_state, "route_to_self_question", fake_self_route)
    q = asyncio.run(clean_state.run_reverie_once(deps))
    assert q is not None and q.seed_kind == "body_change"
    assert q.routed_to.startswith("self_question:") and f.routed == []  # focus route unused


def test_a_refused_lane_writes_no_row_and_three_refusals_give_up_the_stretch(clean_state):
    f = Fake(ask_raises=clean_state.ReverieLlmUnavailable("gpu_pool_unavailable:shed:cabinet_hot"))
    for _ in range(5):
        assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None
    assert f.persisted == [] and f.asked == 3
    assert clean_state.REVERIE_SKIP_COUNTS["lane_refused_stretch"] >= 1


def test_a_refused_lane_never_closes_the_now_read(clean_state):
    """#3498: the model never saw the now, so the read stays open and the next reverie is offered it again."""
    f = Fake(ask_raises=clean_state.ReverieLlmUnavailable("timeout"))
    assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None
    assert f.asked == 1 and f.uses == []


def test_a_model_answer_with_no_cites_still_closes_the_read(clean_state):
    """#3498: the model ran and cited nothing: the read is closed with no cites ("read, cited nothing")."""
    f = Fake(answer={"question": "Why does the substrate keep winning?", "refs": [REF]})
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.cites == [] and f.uses == [("s1", [])]


def test_a_persist_failure_after_the_answer_still_closes_the_read(clean_state):
    f = Fake()

    async def no_persist(q):
        return False

    import dataclasses

    deps = dataclasses.replace(f.deps(), persist=no_persist)
    assert asyncio.run(clean_state.run_reverie_once(deps)) is None
    assert f.uses == [("s1", ["e1"])]


def test_record_reverie_now_use_posts_an_empty_close(clean_state, monkeypatch):
    from orion.schemas.reverie import ReverieQuestionV1

    import app.temporal_self_cue as cue_mod

    posted = []

    async def fake_post(shown_id, cites, citing_ref, timeout_sec, *, correlation_id=""):
        posted.append((shown_id, cites, citing_ref))
        return {"uses": []}

    monkeypatch.setattr(cue_mod, "post_now_use", fake_post)
    q = ReverieQuestionV1(question_id="q1", thread_id="t", thread_key="k", seed_kind="lost_bet", none_reason="x")
    asyncio.run(clean_state.record_reverie_now_use(clean_state.NowCue(shown_id="s9"), q))
    asyncio.run(clean_state.record_reverie_now_use(clean_state.NowCue(reason="timeout"), q))  # never read: no post
    assert posted == [("s9", [], "reverie_question:q1")]


def test_the_focus_cap_keeps_the_question_but_does_not_route_it(clean_state, monkeypatch):
    monkeypatch.setattr(clean_state.settings, "reverie_focus_max_per_day", 3)
    f = Fake(routes=3)
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.accepted and q.routed_to == "none" and "cap reached (3 of 3" in q.route_note and f.routed == []
    assert f.updates[-1][3] is None


def test_with_threads_on_a_cap_hit_waits(clean_state, monkeypatch):
    monkeypatch.setattr(clean_state.settings, "reverie_focus_max_per_day", 3)
    f = Fake(routes=3, threads_enabled=True)
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.accepted and q.routed_to == "none" and f.routed == []
    assert f.updates[-1][3] == "waiting"
    assert q.route_note == "waiting to be offered again: the daily cap is reached"


def test_an_unreadable_focus_count_does_not_route_or_wait(clean_state, monkeypatch):
    monkeypatch.setattr(clean_state.settings, "reverie_focus_max_per_day", 3)
    for threads in (False, True):
        f = Fake(threads_enabled=threads, routes_raise=RuntimeError("count failed"))
        q = asyncio.run(clean_state.run_reverie_once(f.deps()))
        assert q.accepted and q.routed_to == "none" and f.routed == []
        assert q.route_note == "focus count unreadable, not routed"
        assert f.updates[-1][3] is None
        clean_state._STRETCH_REFUSALS.clear()
        clean_state._STRETCH_NO_MATERIAL.clear()


def test_routing_off_does_not_wait(clean_state, monkeypatch):
    monkeypatch.setattr(clean_state.settings, "reverie_focus_max_per_day", 0)
    f = Fake(threads_enabled=True)
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.accepted and q.routed_to == "none" and f.routed == []
    assert "routing off" in q.route_note and f.updates[-1][3] is None


def test_threads_off_and_three_waiting_still_mints_a_focus_question(clean_state, monkeypatch):
    monkeypatch.setattr(clean_state.settings, "reverie_waiting_backlog_max", 3)
    f = Fake()
    f.waiting_count = 3
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q is not None and f.asked == 1


def test_a_refused_question_is_stored_and_never_routed(clean_state):
    f = Fake(answer={"question": "Why does the substrate keep winning?", "refs": [REF]})
    q = asyncio.run(clean_state.run_reverie_once(f.deps()))
    assert q.refused_reason == "machinery_words" and not q.accepted and f.routed == [] and len(f.persisted) == 1


def test_focus_why_names_the_seed_and_refs():
    r = rev()
    from orion.schemas.reverie import ReverieQuestionV1

    asked = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
    q = ReverieQuestionV1(question_id="q1", thread_id="t", thread_key="k", seed_kind="lost_bet", question="Q?",
                          why="bets miss", refs=[REF], created_at=asked)
    words = f"bets miss (reverie lost_bet; asked 2026-11-24 15:00 UTC; reverie_question:q1; refs: {REF})"
    assert r.focus_why(q) == words
    rebuilt = r._question_from_row({
        "question_id": "q1", "thread_id": "t", "thread_key": "k", "seed_kind": "lost_bet",
        "seed_refs": [REF], "seed_material": "m", "question": "Q?", "why": "bets miss",
        "refs": [REF], "cites": [], "correlation_id": "c", "model_id": "m", "created_at": asked,
    })
    assert r.focus_why(rebuilt) == words


# --- 8. the retired producers are gone ---------------------------------------------------------------


def test_the_narration_chain_is_retired():
    app = SERVICE / "app"
    for gone in ("chain.py", "resonance_monitor.py", "reverie_health_monitor.py", "grounding.py",
                 "broadcast_reader.py", "vision_reader.py"):
        assert not (app / gone).exists(), gone
    for verb in ("reverie_narrate", "reverie_expectation_judge"):
        assert not (REPO / "orion" / "cognition" / "verbs" / f"{verb}.yaml").exists()
    src = "\n".join(p.read_text() for p in app.glob("*.py"))
    for word in ("reverie.chain.v1", "persist_reverie_thought", "expectation_verdict", '"reverie_narrate"',
                 "substrate_reverie_refractory", "persist_reverie_chain", "run_reverie_chain"):
        assert word not in src, word


def test_settings_ship_on_with_the_spec_defaults(monkeypatch):
    for key in ("ORION_REVERIE_ENABLED", "ORION_REVERIE_INTERVAL_SEC", "ORION_REVERIE_QUIET_MIN_CALM_SEC",
                "ORION_REVERIE_MAX_PER_DAY", "ORION_REVERIE_FOCUS_MAX_PER_DAY", "ORION_REVERIE_FAR_MEMORY_BAND",
                "ORION_REVERIE_THREAD_LAPSE_DAYS", "ORION_REVERIE_WAITING_BACKLOG_MAX",
                "ORION_REVERIE_REHEARSE_ENABLED", "ORION_REVERIE_BODY_CHANGE_ENABLED",
                "ORION_REVERIE_CONTRADICTION_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    from app.settings import ThoughtSettings

    s = ThoughtSettings(_env_file=None)
    assert s.reverie_enabled is True and s.reverie_interval_sec == 60 and s.reverie_quiet_min_calm_sec == 600
    assert s.reverie_max_per_day == 8 and s.reverie_focus_max_per_day == 3
    assert s.reverie_far_memory_band_ranks == (5, 25) and s.reverie_thread_lapse_days == 14
    assert s.reverie_waiting_backlog_max == 3
    # body_change stays off until the thought container has git + sandbox bind.
    assert s.reverie_rehearse_enabled and not s.reverie_body_change_enabled and s.reverie_contradiction_enabled
    assert s.reverie_sandbox_repo == "/mnt/orion-fcc/repo"


# --- Patch 2 seeds: rehearse, body_change, contradiction -------------------------------------------


def test_rehearse_seed_from_last_turn_only():
    """Issue #4598: rehearse keeps Juniper's last turn and does not take the open-promise list."""
    s = seeds()
    out = s.rehearse_seeds(
        {"correlation_id": "c9", "created_at": NOW, "prompt": "did the mail come?"},
        spent_refs=set(),
    )
    assert len(out) == 1 and out[0].kind == "rehearse"
    assert out[0].refs == ["chat_turn:c9"]
    assert "mail come" in out[0].material
    assert "Juniper's last turn is below" in out[0].material
    assert "Open promise" not in out[0].material
    assert "promise:" not in "".join(out[0].refs)
    # Spent last turn drops the seed
    assert s.rehearse_seeds(
        {"correlation_id": "c9", "prompt": "y"}, spent_refs={"chat_turn:c9"}
    ) == []
    # No last turn -> no seed. Promises are not a fallback.
    assert s.rehearse_seeds(None, spent_refs=set()) == []
    assert s.rehearse_seeds({"correlation_id": "", "prompt": "hi"}, spent_refs=set()) == []


def _rehearse_with_open_promise(monkeypatch, last_turn_rows):
    """Run the live reader with a database where a promise is open. Returns (seeds, every SQL it ran).

    Faked at the engines, below every loader: a promise read fails these tests whichever function makes it."""
    from contextlib import nullcontext

    from app import store
    from orion.grammar import promise_view

    r, s = rev(), seeds()
    monkeypatch.setattr(r.settings, "reverie_rehearse_enabled", True)
    ran: list[str] = []

    class Result(list):
        def mappings(self):
            return self

        def all(self):
            return list(self)

        def first(self):
            return self[0] if self else None

    class Conn:
        def execute(self, sql, params=None):
            q = str(sql)
            ran.append(q)
            if "harness_turn_trace" in q and "promises_made" in q:
                return Result([{"correlation_id": "t1", "made": [{"quote": "I'll dig the walkway miss", "offer": False}]}])
            if "grammar_acts" in q:
                return Result([{"act_id": "act_1", "test_before": "harness_turn_trace:t1#promises_made[0]",
                                "opened_at": NOW}])
            return Result(last_turn_rows if q == s.REHEARSE_LAST_TURN_SQL else [])

    class Engine:
        def connect(self):
            return nullcontext(Conn())

        begin = connect

    monkeypatch.setattr(store, "_get_engine", lambda: Engine())
    monkeypatch.setattr(promise_view, "_engine", lambda: Engine())
    return asyncio.run(r.rehearse_reader(set())), ran


def test_rehearse_reader_reads_only_her_last_turn(monkeypatch):
    """Issue #4598: with a promise open, the reader runs one query (her last turn) and shows nothing else."""
    s = seeds()
    out, ran = _rehearse_with_open_promise(
        monkeypatch, [{"correlation_id": "c1", "prompt": "hi", "created_at": NOW}])
    assert ran == [s.REHEARSE_LAST_TURN_SQL]
    assert [x.refs for x in out] == [["chat_turn:c1"]] and out[0].thread_key == "rehearse:chat_turn:c1"
    assert "walkway" not in out[0].material


def test_rehearse_reader_empty_without_last_turn_even_if_promises_exist(monkeypatch):
    """A promise alone used to mint a rehearse seed. After the narrow it must not."""
    s = seeds()
    out, ran = _rehearse_with_open_promise(monkeypatch, [])
    assert out == [] and ran == [s.REHEARSE_LAST_TURN_SQL]


def test_body_change_seed_uses_sha_and_paths_only():
    s = seeds()
    commits = [
        s.BodyCommit("abcdef1234567890", "2026-12-06", "fix quiet gate",
                     ("orion/foo.py", "services/orion-thought/app/reverie.py", "README.md")),
    ]
    out = s.body_change_seeds(commits, spent_refs=set())
    assert len(out) == 1 and out[0].kind == "body_change"
    assert out[0].refs[0] == "commit:abcdef1234567890"
    assert "path:orion/foo.py" in out[0].refs
    assert "path:services/orion-thought/app/reverie.py" in out[0].refs
    assert not any("body_atlas" in r for r in out[0].refs)
    assert "README.md" not in out[0].material  # only orion/ and services/ paths kept
    assert s.body_change_seeds(commits, spent_refs={"commit:abcdef1234567890"}) == []


def test_parse_body_change_git_log_keeps_sha_apart_from_paths():
    """Regression: %x00-before-paths mixed the next commit's SHA into the previous path list."""
    s = seeds()
    text = (
        "COMMIT abcdef1234567890abcdef1234567890abcdef12\n"
        "DATE 2026-12-06\n"
        "SUBJ fix quiet gate\n"
        "\n"
        "orion/foo.py\n"
        "services/orion-thought/app/reverie.py\n"
        "README.md\n"
        "COMMIT fedcba0987654321fedcba0987654321fedcba09\n"
        "DATE 2026-12-05\n"
        "SUBJ other\n"
        "\n"
        "orion/bar.py\n"
    )
    commits = s.parse_body_change_git_log(text)
    assert [c.sha for c in commits] == [
        "abcdef1234567890abcdef1234567890abcdef12",
        "fedcba0987654321fedcba0987654321fedcba09",
    ]
    assert commits[0].paths == ("orion/foo.py", "services/orion-thought/app/reverie.py")
    assert commits[1].paths == ("orion/bar.py",)


def test_body_change_lookback_filters_by_author_date_not_committer_since():
    """Sandbox reset rewrites committer dates; lookback must use author DATE from the log."""
    s = seeds()
    commits = [
        s.BodyCommit("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "2026-12-06", "new", ("orion/a.py",)),
        s.BodyCommit("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "2026-11-01", "old", ("orion/b.py",)),
    ]
    kept = s.filter_body_commits_by_author_lookback(commits, days=3, today="2026-12-06")
    assert [c.sha for c in kept] == ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
    assert s.filter_body_commits_by_author_lookback(commits, days=0, today="2026-12-06") == [
        commits[0]
    ]


def test_contradiction_seed_needs_definition_and_track_record():
    s = seeds()
    definition = {"entry_id": "e1", "version": 12, "content": "I am a careful digger of my own misses."}
    track = "My walkway journal runs failed 22 of 28 tries in 7 days."
    out = s.contradiction_seeds(definition, track, spent_refs=set())
    assert len(out) == 1 and out[0].kind == "contradiction"
    assert out[0].refs == ["self_definition:e1"]
    assert "careful digger" in out[0].material and "22 of 28" in out[0].material
    assert s.contradiction_seeds(definition, "", spent_refs=set()) == []
    assert s.contradiction_seeds(None, track, spent_refs=set()) == []
    assert s.contradiction_seeds(definition, track, spent_refs={"self_definition:e1"}) == []
    # Same words in both voices -> restatement, not a contradiction.
    same = "I am careful and I keep my promises to Juniper every day."
    assert s.contradiction_seeds(
        {"entry_id": "e2", "version": 2, "content": same}, same, spent_refs=set()
    ) == []
    # Short cue wholly inside a long definition (Jaccard ~0.18) still counts as restatement.
    long_def = " ".join(f"word{i}" for i in range(171))
    short_cue = " ".join(f"word{i}" for i in range(30))
    assert s.is_near_duplicate(long_def, short_cue)
    assert s.contradiction_seeds(
        {"entry_id": "e3", "version": 3, "content": long_def}, short_cue, spent_refs=set()
    ) == []


def test_self_question_id_and_routed_words_for_patch2():
    from orion.reverie.questions import routed_words, SEED_WORDS
    from orion.schemas.reverie import ReverieQuestionV1, SELF_QUESTION_SEED_KINDS, FOCUS_SEED_KINDS

    from orion.schemas.reverie import REVERIE_SEED_KINDS

    assert "rehearse" in SEED_WORDS and "body_change" in SEED_WORDS and "contradiction" in SEED_WORDS
    assert SEED_WORDS["rehearse"] == "Juniper's last turn"
    assert routed_words({"routed_to": "self_question:anatomy.reverie.body_change.x"}) == "sent to self-inquiry"
    assert "body_change" in SELF_QUESTION_SEED_KINDS and "rehearse" in FOCUS_SEED_KINDS
    # Partition: every seed kind is in exactly one of the two route sets (FOCUS_SEED_KINDS is live).
    assert FOCUS_SEED_KINDS.isdisjoint(SELF_QUESTION_SEED_KINDS)
    assert FOCUS_SEED_KINDS | SELF_QUESTION_SEED_KINDS == frozenset(REVERIE_SEED_KINDS)
    q = ReverieQuestionV1(
        question_id="q1", thread_id="t", thread_key="body_change:abc", seed_kind="body_change",
        question="Did this change what I attend to?", refs=["commit:abcdef1234567890"],
    )
    qid = rev().self_question_id_for(q)
    assert qid.startswith("anatomy.reverie.body_change.") and len(qid) <= 120


def test_far_memory_anchor_prefers_orions_own_memories():
    s = seeds()
    day = datetime(2026, 1, 1, tzinfo=timezone.utc)
    docs = {
        "person_fact:p": s.LivedDoc("person_fact:p", "a fact", day + timedelta(days=9), day + timedelta(days=9)),
        "episode_memory:e": s.LivedDoc("episode_memory:e", "mine", day, day),
    }
    assert s.pick_anchor(docs, set(docs)).doc_id == "episode_memory:e"
    assert s.pick_anchor({"person_fact:p": docs["person_fact:p"]}, {"person_fact:p"}).doc_id == "person_fact:p"


# --- review of #3814: stable stretches, the gate clock, every exec failure is a refusal ---------------


class Clock:
    def __init__(self, at):
        self.at = at

    def __call__(self):
        return self.at


def test_no_winner_in_a_day_gives_a_stable_stretch_and_gives_up_after_three_refusals(clean_state):
    """No attention winner in 24 h: the stretch is keyed by the oldest broadcast row, not by now - 24 h, so
    the 3-refusal limit holds while the clock moves on every poll."""
    f = Fake(ask_raises=clean_state.ReverieLlmUnavailable("gpu_pool_unavailable:shed:cabinet_hot"))
    clock = Clock(NOW)
    deps = f.deps()
    oldest = NOW - timedelta(days=3)

    async def gate_rows():
        return {"last_winner_at": None, "oldest_tick_at": oldest, "latest_tick_at": clock.at,
                "rows_since_stretch": 0, "rows_last_24h": 0}

    deps.gate_rows, deps.now = gate_rows, clock
    for _ in range(6):
        assert asyncio.run(clean_state.run_reverie_once(deps)) is None
        clock.at += timedelta(minutes=1)
    assert f.asked == 3 and f.persisted == []


def test_stretch_start_falls_back_to_the_oldest_tick_not_the_moving_lookback():
    s = seeds()
    oldest = NOW - timedelta(days=3)
    assert s.stretch_start_for(NOW, None, oldest) == oldest
    assert s.stretch_start_for(NOW + timedelta(minutes=5), None, oldest) == oldest
    assert s.stretch_start_for(NOW, NOW - timedelta(minutes=20), oldest) == NOW - timedelta(minutes=20)


def test_a_winner_during_a_slow_call_does_not_spend_the_next_stretch(clean_state):
    """The row is stamped with the gate's clock. A winner that lands while the model thinks starts a new
    stretch; the row belongs to the old one, so the new stretch is still open once it is calm enough."""
    f = Fake()
    clock = Clock(NOW)
    deps = f.deps()
    state = {"winner": NOW - timedelta(minutes=30)}

    async def gate_rows():
        since = sum(1 for q in f.persisted if q.created_at >= state["winner"])
        return {"last_winner_at": state["winner"], "latest_tick_at": clock.at,
                "rows_since_stretch": since, "rows_last_24h": len(f.persisted)}

    slow_ask = deps.ask

    async def ask(seed, corr, now_block, thread=None):
        clock.at += timedelta(minutes=5)  # the model thinks for 5 minutes...
        state["winner"] = clock.at - timedelta(minutes=2)  # ...and something won attention meanwhile
        return await slow_ask(seed, corr, now_block)

    deps.gate_rows, deps.now, deps.ask = gate_rows, clock, ask
    first = asyncio.run(clean_state.run_reverie_once(deps))
    assert first is not None and first.created_at == NOW  # the gate's clock, not the clock after the call
    clock.at += timedelta(minutes=11)  # the new stretch has been calm for 13 minutes
    second = asyncio.run(clean_state.run_reverie_once(deps))
    assert second is not None and len(f.persisted) == 2


class _Client:
    def __init__(self, result=None, raises=None):
        self.result, self.raises = result, raises

    async def execute_plan(self, **kw):
        if self.raises:
            raise self.raises
        return self.result


@pytest.mark.parametrize("result,reason_part", [
    ({"status": "fail", "error": "gateway_capacity_rejected:capacity_wait_budget_exhausted"}, "gateway_capacity_rejected"),
    ({"status": "fail", "error": "upstream HTTP 500"}, "upstream HTTP 500"),
    ({"status": "fail", "steps": [{"status": "fail", "error": "step blew up"}]}, "step blew up"),
    ({"status": "fail"}, "exec_status:fail"),
    ({"status": "fail", "error": "gpu_pool_unavailable:shed:cabinet_hot"}, "gpu_pool_unavailable"),
])
def test_every_non_success_plan_is_a_lane_refusal_not_an_unparseable_row(result, reason_part):
    r = rev()
    with pytest.raises(r.ReverieLlmUnavailable) as err:
        asyncio.run(r.ask_model(object(), _seed(), correlation_id="c", orion_now="", client=_Client(result)))
    assert reason_part in err.value.reason


def test_a_thrown_exec_rpc_error_is_a_lane_refusal():
    r = rev()
    with pytest.raises(r.ReverieLlmUnavailable) as err:
        asyncio.run(r.ask_model(object(), _seed(), correlation_id="c", orion_now="",
                                client=_Client(raises=RuntimeError("Exec RPC failed: boom"))))
    assert err.value.reason.startswith("exec_rpc")


def test_a_failed_plan_counts_toward_the_three_refusals_and_writes_no_row(clean_state):
    f = Fake(ask_raises=clean_state.ReverieLlmUnavailable("exec_failed:upstream HTTP 500"))
    for _ in range(4):
        assert asyncio.run(clean_state.run_reverie_once(f.deps())) is None
    assert f.asked == 3 and f.persisted == []
