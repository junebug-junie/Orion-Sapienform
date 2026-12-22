"""Reverie questions cite the experiences they grew from (Juniper, 2026-12-01; rate finding on #3429).

Live 11-25..12-01: reverie read the now ~8 times a day, closed every read, and 5 of 56 reads carried a cite. The
now never knew what the reverie was about: it showed the most salient rows of other organs, and the seed's own
experience (the ``memory_episode`` row of the memory the reverie turns over, the self-monitor's status change of
the faculty whose bet it lost) only reached it by chance. The read now holds the seed's refs (``held=``, exact id
match on the server, #3783), and code cites a shown row the server matched to a ref the question names.
"""
from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timedelta, timezone

import httpx

from orion.schemas.temporal_self import TemporalNowV1

AT = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
MEM_A = "episode_memory:d7bfe389-d6ed-587f-a8fe-fd6319e8607b"
MEM_B = "episode_memory:1d59f832-84c7-5558-a6c8-45f27e732fb5"
BET = "self_bet_bin:turn.self.fetches_outside:0.8-0.9"


def rev():
    return importlib.import_module("app.reverie")


def seeds():
    return importlib.import_module("app.reverie_seeds")


def _far_seed():
    return seeds().ReverieSeedV1(kind="far_memory", material="two memories", refs=[MEM_A, MEM_B],
                                 thread_key=f"far_memory:{MEM_A}:{MEM_B}")


def chk(answer, **kw):
    kw.setdefault("open_texts", [])
    return rev().check_question(answer, **kw)


def _q(refs, cites=()):
    return {"question": "Does the intake fix change how the hub loader keeps state?", "why": "two memories meet",
            "refs": list(refs), "cites": list(cites), "none_reason": None}


# --- the held refs ------------------------------------------------------------------------------------


def test_seed_held_refs_hold_each_ref_and_nothing_derived():
    """Orion's review of #4090: a lost bet's faculty is not held (any status change of the faculty would match)."""
    held = rev().seed_held_refs([MEM_A, BET, " ", MEM_A])
    assert held == {MEM_A: MEM_A, BET: BET}


# --- check_question: grounded cites only ---------------------------------------------------------------


def test_a_question_built_from_a_shown_now_item_cites_it():
    """The server matched shown row m1 to MEM_A; the question names MEM_A; the model cited nothing."""
    out = chk(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m1", "x2"],
                               now_seed_refs={"m1": (MEM_A,)})
    assert out["refused_reason"] is None and out["cites"] == ["m1"] and out["seed_cites"] == ["m1"]


def test_an_id_not_shown_is_rejected():
    out = chk(_q([MEM_A], cites=["experience:ghost"]), seed=_far_seed(), now_event_ids=["x2"],
                               now_seed_refs={"m1": (MEM_A,)})
    assert out["cites"] == []


def test_a_question_with_no_grounding_produces_no_cite():
    r = rev()
    # Names a ref, but nothing shown is about it and the model named nothing.
    assert chk(_q([MEM_A]), seed=_far_seed(), now_event_ids=["x2"], now_seed_refs={})["cites"] == []
    # The shown row is about the OTHER seed ref, which the question does not name.
    assert chk(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m2"],
                            now_seed_refs={"m2": (MEM_B,)})["cites"] == []
    # No question (a none_reason, a refusal before the ref check): no seed-grounded cite.
    none = chk({"question": None, "none_reason": "thin material"}, seed=_far_seed(),
                            now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)})
    assert none["cites"] == []
    # A refused question (never asked) gets no seed-grounded cite either.
    refused = chk({**_q([MEM_A]), "question": "Why does the coalition keep winning the substrate?"},
                               seed=_far_seed(), now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)})
    assert refused["refused_reason"] == "machinery_words" and refused["cites"] == []
    unchecked = chk(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)},
                                 open_texts=None)
    assert unchecked["refused_reason"] == "open_texts_unreadable" and unchecked["cites"] == []
    stray = chk(_q([MEM_A, "episode_memory:elsewhere"]), seed=_far_seed(), now_event_ids=["m1"],
                             now_seed_refs={"m1": (MEM_A,)})
    assert stray["refused_reason"] == "ref_not_in_seed" and stray["cites"] == []


def test_the_models_cites_come_first_and_code_cites_fill_what_is_left(caplog):
    """#4090 review round 2: a cite the model named is never pushed out of the 3 slots by one code wrote."""
    import logging

    # The model named 3: they keep all 3 slots; code's m2 is dropped, and the drop is logged.
    with caplog.at_level(logging.INFO, logger="orion-thought.reverie"):
        out = chk(_q([MEM_A, MEM_B], cites=["experience:c1", "experience:m1", "experience:c2"]),
                  seed=_far_seed(), now_event_ids=["m1", "m2", "c1", "c2"],
                  now_seed_refs={"m1": (MEM_A,), "m2": (MEM_B,)})
    assert out["cites"] == ["c1", "m1", "c2"] and out["seed_cites"] == []
    assert "reverie_seed_cites_capped" in caplog.text and "dropped_seed=m2" in caplog.text
    # The model named 1: code fills the rest, in shown order; m1 named by both counts as the model's.
    out = chk(_q([MEM_A, MEM_B], cites=["experience:m1"]), seed=_far_seed(), now_event_ids=["m1", "m2", "m3"],
              now_seed_refs={"m1": (MEM_A,), "m2": (MEM_B,), "m3": (MEM_A,)})
    assert out["cites"] == ["m1", "m2", "m3"] and out["seed_cites"] == ["m2", "m3"]


# --- the read: held refs go out, held_refs come back mapped to seed refs ------------------------------------


def _now_body(items):
    return TemporalNowV1.model_validate({
        "shown_id": "shown-9", "reader_organ": "reverie", "since": (AT - timedelta(hours=1)).isoformat(),
        "as_of": AT.isoformat(), "items": items}).model_dump(mode="json")


def _wire(monkeypatch, *, held_enabled=True):
    from app import temporal_self_cue as cue

    r = rev()
    monkeypatch.setattr(r.settings, "reverie_now_enabled", True)
    monkeypatch.setattr(r.settings, "reverie_now_held_enabled", held_enabled)
    seen: list[httpx.Request] = []
    body = _now_body([
        {"event_id": "memory_episode:d7bfe389-d6ed-587f-a8fe-fd6319e8607b", "organ": "memory",
         "source_kind": "memory_episode", "label": "kept a memory", "occurred_at": AT.isoformat(),
         "held_refs": [MEM_A]},
        {"event_id": "faculty_status_changed:turn.self.fetches_outside:x", "organ": "self_monitor",
         "source_kind": "faculty_status_changed", "label": "miscalibrated", "occurred_at": AT.isoformat(),
         "held_refs": ["faculty:turn.self.fetches_outside"]},
        {"event_id": "gpu_wait:1", "organ": "body", "source_kind": "gpu_wait", "label": "waited",
         "occurred_at": AT.isoformat()},
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    monkeypatch.setattr(cue, "_transport", lambda: httpx.MockTransport(handler))
    return r, seen


def test_the_read_holds_the_seed_refs_and_maps_matches_back(monkeypatch):
    r, seen = _wire(monkeypatch)
    cue = asyncio.run(r.build_reverie_now_cue("c1", run_ref="reverie_question:q1", seed_refs=[MEM_A, BET]))
    assert seen and seen[0].url.params.get_list("held") == [MEM_A, BET]
    # A held_refs value reverie never held (the server's business, not ours) maps to nothing.
    assert cue.seed_refs_by_event == {"memory_episode:d7bfe389-d6ed-587f-a8fe-fd6319e8607b": (MEM_A,)}
    assert f"(about: {MEM_A})" in cue.now_block and "gpu_wait:1] waited" in cue.now_block


def test_held_switch_off_reads_the_old_now(monkeypatch):
    r, seen = _wire(monkeypatch, held_enabled=False)
    cue = asyncio.run(r.build_reverie_now_cue("c1", run_ref="reverie_question:q1", seed_refs=[MEM_A]))
    assert seen[0].url.params.get_list("held") == [] and cue.seed_refs_by_event == {}


def test_the_prompt_explains_the_about_marker():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[3] / "orion/cognition/prompts/reverie_question.j2").read_text()
    assert '"(about: <ref>)"' in text
    # No promise of free cites: refs are named for what the question is about, never to earn a cite (#4090 review).
    assert "code cites it for you" not in text


def test_open_texts_is_required():
    import pytest

    with pytest.raises(TypeError):
        rev().check_question(_q([MEM_A]), seed=_far_seed())


def test_the_close_posts_model_cites_then_code_cites_with_a_seed_mark(monkeypatch):
    from app import temporal_self_cue as cue_mod

    r = rev()
    posts = []

    async def fake_post(shown_id, cites, citing_ref, timeout_sec, *, correlation_id=""):
        posts.append((shown_id, list(cites), citing_ref))
        return {"uses": [{"event_id": c} for c in cites]}

    monkeypatch.setattr(cue_mod, "post_now_use", fake_post)
    seed = _far_seed()
    fields = chk(_q([MEM_A], cites=["experience:c1"]), seed=seed, now_event_ids=["m1", "c1"],
                 now_seed_refs={"m1": (MEM_A,)})
    q = r.ReverieQuestionV1(question_id="q1", thread_id="t", thread_key=seed.thread_key, seed_kind="far_memory",
                            seed_refs=list(seed.refs), **fields)
    cue = r.NowCue(shown_id="s1", shown_event_ids=("m1", "c1"), seed_refs_by_event={"m1": (MEM_A,)})
    asyncio.run(r.record_reverie_now_use(cue, q))
    assert q.seed_cites == ["m1"] and "seed_cites" in q.model_dump()
    assert posts == [("s1", ["c1"], "reverie_question:q1"), ("s1", ["m1"], f"reverie_question:q1|seed:{MEM_A}")]


def test_invalid_now_item_does_not_blank_the_read(monkeypatch):
    """One unknown source kind is dropped. The other item still comes through."""
    from app import temporal_self_cue as cue

    good = {
        "event_id": "gpu_wait:1", "organ": "body", "source_kind": "gpu_wait",
        "label": "waited", "occurred_at": AT.isoformat(),
    }
    bad = {
        "event_id": "not_a_kind:1", "organ": "body", "source_kind": "not_a_kind",
        "label": "nope", "occurred_at": AT.isoformat(),
    }
    body = {
        "shown_id": "shown-9", "reader_organ": "reverie",
        "since": (AT - timedelta(hours=1)).isoformat(), "as_of": AT.isoformat(),
        "items": [bad, good],
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    monkeypatch.setattr(cue, "_transport", lambda: httpx.MockTransport(handler))
    read = asyncio.run(cue._get_now("http://durable-runs", 2.0, "reverie", None))
    assert read.reason == "ok" and read.now is not None
    assert [item.event_id for item in read.now.items] == ["gpu_wait:1"]

    def broken(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"not": "a now"})

    monkeypatch.setattr(cue, "_transport", lambda: httpx.MockTransport(broken))
    blank = asyncio.run(cue._get_now("http://durable-runs", 2.0, "reverie", None))
    assert blank.reason == "invalid" and blank.now is None
