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


def _q(refs, cites=()):
    return {"question": "Does the intake fix change how the hub loader keeps state?", "why": "two memories meet",
            "refs": list(refs), "cites": list(cites), "none_reason": None}


# --- the held refs ------------------------------------------------------------------------------------


def test_seed_held_refs_hold_each_ref_and_a_lost_bets_faculty():
    held = rev().seed_held_refs([MEM_A, BET, " ", MEM_A])
    assert held == {MEM_A: MEM_A, BET: BET, "faculty:turn.self.fetches_outside": BET}
    # A faculty name that itself carries ":" keeps it; only the span is cut.
    retro = "self_bet_bin:body.retro:zelda.engage:0.8-0.9"
    assert rev().seed_held_refs([retro])["faculty:body.retro:zelda.engage"] == retro


def test_a_bet_ref_without_a_span_holds_only_itself():
    assert rev().seed_held_refs(["self_bet_bin:oddref"]) == {"self_bet_bin:oddref": "self_bet_bin:oddref"}


# --- check_question: grounded cites only ---------------------------------------------------------------


def test_a_question_built_from_a_shown_now_item_cites_it():
    """The server matched shown row m1 to MEM_A; the question names MEM_A; the model cited nothing."""
    out = rev().check_question(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m1", "x2"],
                               now_seed_refs={"m1": (MEM_A,)})
    assert out["refused_reason"] is None and out["cites"] == ["m1"]


def test_an_id_not_shown_is_rejected():
    out = rev().check_question(_q([MEM_A], cites=["experience:ghost"]), seed=_far_seed(), now_event_ids=["x2"],
                               now_seed_refs={"m1": (MEM_A,)})
    assert out["cites"] == []


def test_a_question_with_no_grounding_produces_no_cite():
    r = rev()
    # Names a ref, but nothing shown is about it and the model named nothing.
    assert r.check_question(_q([MEM_A]), seed=_far_seed(), now_event_ids=["x2"], now_seed_refs={})["cites"] == []
    # The shown row is about the OTHER seed ref, which the question does not name.
    assert r.check_question(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m2"],
                            now_seed_refs={"m2": (MEM_B,)})["cites"] == []
    # No question (a none_reason, a refusal before the ref check): no seed-grounded cite.
    none = r.check_question({"question": None, "none_reason": "thin material"}, seed=_far_seed(),
                            now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)})
    assert none["cites"] == []
    # A refused question (never asked) gets no seed-grounded cite either.
    refused = r.check_question({**_q([MEM_A]), "question": "Why does the coalition keep winning the substrate?"},
                               seed=_far_seed(), now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)})
    assert refused["refused_reason"] == "machinery_words" and refused["cites"] == []
    unchecked = r.check_question(_q([MEM_A]), seed=_far_seed(), now_event_ids=["m1"], now_seed_refs={"m1": (MEM_A,)},
                                 open_texts=None)
    assert unchecked["refused_reason"] == "near_duplicate" and unchecked["cites"] == []
    stray = r.check_question(_q([MEM_A, "episode_memory:elsewhere"]), seed=_far_seed(), now_event_ids=["m1"],
                             now_seed_refs={"m1": (MEM_A,)})
    assert stray["refused_reason"] == "ref_not_in_seed" and stray["cites"] == []


def test_seed_grounded_cites_come_first_then_the_models_capped_at_three():
    out = rev().check_question(_q([MEM_A, MEM_B], cites=["experience:c1", "experience:m1", "experience:c2"]),
                               seed=_far_seed(), now_event_ids=["m1", "m2", "c1", "c2"],
                               now_seed_refs={"m1": (MEM_A,), "m2": (MEM_B,)})
    assert out["cites"] == ["m1", "m2", "c1"]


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
    assert seen and seen[0].url.params.get_list("held") == [MEM_A, BET, "faculty:turn.self.fetches_outside"]
    assert cue.seed_refs_by_event == {"memory_episode:d7bfe389-d6ed-587f-a8fe-fd6319e8607b": (MEM_A,),
                                      "faculty_status_changed:turn.self.fetches_outside:x": (BET,)}
    assert f"(about: {MEM_A})" in cue.now_block and "gpu_wait:1] waited" in cue.now_block


def test_held_switch_off_reads_the_old_now(monkeypatch):
    r, seen = _wire(monkeypatch, held_enabled=False)
    cue = asyncio.run(r.build_reverie_now_cue("c1", run_ref="reverie_question:q1", seed_refs=[MEM_A]))
    assert seen[0].url.params.get_list("held") == [] and cue.seed_refs_by_event == {}


def test_the_prompt_explains_the_about_marker():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[3] / "orion/cognition/prompts/reverie_question.j2").read_text()
    assert '"(about: <ref>)"' in text
