"""Integration patch 7d: the pure half of the chat stance's arc use (orion/temporal_self/now.py arc_events,
record_arc_use), the ArcCitesV1 / ArcUseResultV1 contract, and the step-3 replay rule
(orion/temporal_self/evals/run_arc_use_replay.py judge / simulate_uses).

Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from orion.schemas.registry import resolve
from orion.schemas.temporal_self import ARC_USE_MAX_EVENTS, ArcCitesV1, ArcUseResultV1
from orion.temporal_self.now import arc_events, record_arc_use, record_use

T = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _replay():
    spec = importlib.util.spec_from_file_location("run_arc_use_replay",
                                                  REPO / "orion/temporal_self/evals/run_arc_use_replay.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_arc_use_replay"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ev(n: int, table: str = "chat_history_log", hours: float = 0.0) -> tuple[str, tuple[str, datetime]]:
    return f"{table}:{n}", (f"ev{table[:4]}{n}", T + timedelta(hours=hours))


# --------------------------------------------------------------------------- arc_events


def test_evidence_refs_map_to_events_exactly_and_other_refs_are_ignored():
    events = dict([_ev(1), _ev(2, hours=1)])
    ae = arc_events([("a1", ["chat_history_log:1", "chat_history_log:2", "physiology:cpu:keepalive:x",
                             "substrate_attention_broadcast_log:9", "chat_history_log:1x", "chat_history_log"])],
                    events)
    assert ae.event_ids == ["evchat2", "evchat1"]  # newest first; near-miss refs never match
    assert ae.without_events == []


def test_round_robin_across_arcs_in_cite_order_newest_first_shared_event_once():
    events = dict([_ev(1, hours=0), _ev(2, hours=1), _ev(3, hours=2), _ev(9, "dream_cycle", hours=5)])
    ae = arc_events([("a", ["chat_history_log:1", "chat_history_log:2", "chat_history_log:3"]),
                     ("b", ["chat_history_log:3", "dream_cycle:9"]),
                     ("c", ["physiology:x"])], events)
    # a gives its newest (3); b's newest (9) is next; then a's 2, then a's 1. b's 3 is already taken.
    assert ae.order == [("evchat3", "a"), ("evdrea9", "b"), ("evchat2", "a"), ("evchat1", "a")]
    assert ae.without_events == ["c"]


def test_record_arc_use_stops_at_twelve_and_counts_the_rest():
    events = dict(_ev(i, hours=i) for i in range(20))
    ae = arc_events([("a", [f"chat_history_log:{i}" for i in range(20)])], events)
    r = record_arc_use(shown_id="s", reader_organ="chat", shown_event_ids=ae.event_ids, cited=ae,
                       decision_ref="thought_decision:c1", cited_at=T)
    assert ARC_USE_MAX_EVENTS == 12 and len(r.uses) == 12 and len(r.rejected_over_cap) == 8
    assert [u.event_id for u in r.uses] == [f"evchat{i}" for i in range(19, 7, -1)]
    assert {u.citing_ref for u in r.uses} == {"thought_decision:c1|arc:a"}
    assert {u.citing_organ for u in r.uses} == {"chat"} and r.shown_events == 20


def test_record_arc_use_cap_holds_across_calls_and_only_shown_ids_count():
    events = dict(_ev(i, hours=i) for i in range(4))
    ae = arc_events([("a", [f"chat_history_log:{i}" for i in range(4)])], events)
    shown = ae.event_ids[:3]
    r = record_arc_use(shown_id="s", reader_organ="chat", shown_event_ids=shown, cited=ae,
                       decision_ref="thought_decision:c1", cited_at=T, already_used=shown[:1], max_events=2)
    assert [u.event_id for u in r.uses] == [shown[1]]  # one already stored counts against the cap of 2
    assert r.rejected_over_cap == [shown[2]] and r.rejected_not_shown == [ae.event_ids[3]]


def test_record_use_keeps_its_three_cite_rule():
    r = record_use(shown_id="s", reader_organ="prime", shown_event_ids=list("abcde"), cites=list("abcde") + ["z"],
                   citing_ref="r", cited_at=T)
    assert [u.event_id for u in r.uses] == list("abc") and r.rejected_over_cap == ["d", "e"]
    assert r.rejected_not_shown == ["z"]


# --------------------------------------------------------------------------- the contract


def test_arc_cites_refuse_a_cited_arc_that_was_not_shown_and_normalize_ids():
    ok = ArcCitesV1.model_validate({"reader_run_ref": "thought_decision:c", "shown_arc_ids": ["arc:aa", "bb", "aa"],
                                    "cited_arc_ids": ["arc:bb"]})
    assert ok.shown_arc_ids == ["aa", "bb"] and ok.cited_arc_ids == ["bb"] and ok.reader_organ == "chat"
    ref = "thought_decision:c"
    with pytest.raises(ValidationError, match="not shown"):
        ArcCitesV1.model_validate({"reader_run_ref": ref, "shown_arc_ids": ["aa"], "cited_arc_ids": ["cc"]})
    with pytest.raises(ValidationError, match="reader_organ"):  # only chat, for now
        ArcCitesV1.model_validate({"reader_organ": "prime", "reader_run_ref": ref, "shown_arc_ids": ["aa"]})
    with pytest.raises(ValidationError, match="shown_arc_ids"):  # nothing shown: nothing to record
        ArcCitesV1.model_validate({"reader_run_ref": ref, "shown_arc_ids": []})
    # the run ref names a stance decision: that prefix is how the coverage report tells an arc read from a now read
    with pytest.raises(ValidationError, match="reader_run_ref"):
        ArcCitesV1.model_validate({"reader_run_ref": "reverie:1", "shown_arc_ids": ["aa"]})


def test_arc_use_models_are_registered_and_cap_uses_at_twelve():
    assert resolve("ArcCitesV1") is ArcCitesV1 and resolve("ArcUseResultV1") is ArcUseResultV1
    row = {"use_id": "u", "event_id": "e", "citing_organ": "chat", "citing_ref": "r", "shown_id": "s", "cited_at": T}
    with pytest.raises(ValidationError):
        ArcUseResultV1(shown_id="s", citing_organ="chat", uses=[row] * 13)


# --------------------------------------------------------------------------- the step-3 replay rule


def _act(mod, i, actor="thought.painting", used=True, event=None, start_h=0.0, closed=True):
    return mod.Act(act_id=f"act{i}", actor=actor, started_at=T + timedelta(hours=start_h),
                   window_end=T + timedelta(hours=start_h + 72), window_closed=closed, used=used,
                   output_event=event if event is not None else f"e{i}", output_at=T + timedelta(hours=start_h))


def test_replay_passes_when_chat_uses_reproduce_the_old_measure():
    mod = _replay()
    acts = [_act(mod, i) for i in range(25)] + [_act(mod, 99, used=False)]
    uses = [(f"e{i}", T + timedelta(hours=1)) for i in range(25)]
    v = mod.judge(acts, uses, shown=[(T + timedelta(hours=1), [f"e{i}" for i in range(25)])])
    assert v.status == "pass" and v.jaccard == 1.0 and len(v.a) == 25


def test_replay_a_use_before_the_act_or_after_its_window_does_not_count():
    mod = _replay()
    acts = [_act(mod, i, start_h=10) for i in range(25)]
    uses = [(f"e{i}", T + timedelta(hours=5)) for i in range(12)] + \
           [(f"e{i}", T + timedelta(hours=10 + 73)) for i in range(12, 25)]
    v = mod.judge(acts, uses, shown=[])
    assert v.b == [] and v.status == "fail"


def test_replay_a_cap_loss_is_not_explained_but_an_arc_rewrite_is():
    mod = _replay()
    acts = [_act(mod, i) for i in range(30)]
    uses = [(f"e{i}", T + timedelta(hours=1)) for i in range(28)]
    # act28's event was never behind a shown arc (the arc gained it later): explained.
    # act29's event was shown but not used (lost to the cap): not explained -> fail.
    shown = [(T + timedelta(hours=1), [f"e{i}" for i in range(28)] + ["e29"])]
    v = mod.judge(acts, uses, shown=shown)
    by = {d["act_id"]: d["explained"] for d in v.a_minus_b}
    assert by == {"act28": True, "act29": False}
    assert v.checks["jaccard_at_least_0_90"] and v.checks["diffs_explained"] is False and v.status == "fail"


def test_replay_is_not_ready_on_a_quiet_week_or_an_open_window():
    mod = _replay()
    quiet = mod.judge([_act(mod, i) for i in range(5)], [(f"e{i}", T) for i in range(5)], shown=[])
    assert quiet.status == "not_ready"
    open_ = mod.judge([_act(mod, i) for i in range(25)] + [_act(mod, 77, closed=False)],
                      [(f"e{i}", T) for i in range(25)], shown=[(T, [f"e{i}" for i in range(25)])])
    assert open_.status == "not_ready" and open_.open_windows == 1


def test_replay_per_family_loss_of_two_fails_even_with_a_high_jaccard():
    mod = _replay()
    acts = [_act(mod, i, actor="hub.chat_reply") for i in range(40)] + \
           [_act(mod, 100 + i, actor="hub.retro_leisure") for i in range(2)]
    uses = [(f"e{i}", T + timedelta(hours=1)) for i in range(40)]
    v = mod.judge(acts, uses, shown=None)
    assert v.jaccard >= 0.9 and v.checks["families_within_one"] is False and v.status == "fail"


def test_simulate_uses_runs_the_routes_code_with_the_cap():
    mod = _replay()
    arcs = {"a": [f"chat_history_log:{i}" for i in range(20)], "b": ["physiology:x"]}
    events = dict(_ev(i, hours=i) for i in range(20))
    uses = mod.simulate_uses([("c1", T.replace(tzinfo=None), ["arc:a", "arc:b"])], arcs, events, cap=6)
    assert [e for e, _ in uses] == [f"evchat{i}" for i in range(19, 13, -1)]
    assert all(at.tzinfo is not None for _, at in uses)
    # cap 0: no cap (the spec's "none" row), past the route's 12 without a schema error
    assert len(mod.simulate_uses([("c1", T, ["a"])], arcs, events, cap=0)) == 20
