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
from orion.temporal_self.now import arc_events, arc_shown_id, parse_organs, record_arc_use, record_use, stance_reader_organ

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
    ref = "thought_decision:c"
    ok = ArcCitesV1.model_validate({"turn_workflow": "chat", "reader_run_ref": ref,
                                    "shown_arc_ids": ["arc:aa", "bb", "aa"], "cited_arc_ids": ["arc:bb"]})
    assert ok.shown_arc_ids == ["aa", "bb"] and ok.cited_arc_ids == ["bb"] and ok.turn_workflow == "chat"
    base = {"turn_workflow": "chat", "reader_run_ref": ref}
    with pytest.raises(ValidationError, match="not shown"):
        ArcCitesV1.model_validate(base | {"shown_arc_ids": ["aa"], "cited_arc_ids": ["cc"]})
    with pytest.raises(ValidationError, match="turn_workflow"):  # no turn label: refused, never guessed as chat
        ArcCitesV1.model_validate({"reader_run_ref": ref, "shown_arc_ids": ["aa"]})
    with pytest.raises(ValidationError, match="reader_organ"):  # the organ is the server's call, from the workflow
        ArcCitesV1.model_validate(base | {"reader_organ": "chat", "shown_arc_ids": ["aa"]})
    with pytest.raises(ValidationError, match="shown_arc_ids"):  # nothing shown: nothing to record
        ArcCitesV1.model_validate(base | {"shown_arc_ids": []})
    # the run ref names a stance decision: that prefix is how the coverage report tells an arc read from a now read
    with pytest.raises(ValidationError, match="reader_run_ref"):
        ArcCitesV1.model_validate(base | {"reader_run_ref": "reverie:1", "shown_arc_ids": ["aa"]})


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


# --------------------------------------------------------------------------- the citing organ (Orion's review q6)

# Every harness_turn_trace.workflow label of a stance decision, live 2026-11-24..12-01 (1,677 decisions).
LIVE_LABELS = {
    "chat": "chat", "consult_orion_turn:t1": "chat", "consult_orion_turn:t3": "chat",
    "session_roundup:session-roundup-20261126T0600": "chat", "endogenous_outreach": "chat",
    "world_pulse_read": "reading", "world_pulse_read_stage2": "reading", "reading": "reading",
    "curiosity_self_sense_eval": "metacognition", "curiosity_investigation": "curiosity",
    "curiosity_self_inquiry": "curiosity", "curiosity_self_fit": "curiosity", "curiosity_outreach": "curiosity",
    "pr_field_note": "memory", "reminiscence_what_it_was": "memory", "reminiscence_where_im_going": "memory",
    "dream_day": "dream", "orion_day_letter": "day_letter", "retro_commentary": "play",
    "intention_carry:957439267b40ecae": "intention",
}


def test_every_live_turn_workflow_maps_to_its_own_registered_organ():
    from orion.integration.organs import load_organs

    reg = load_organs()
    assert set(reg.stance_workflow_organ.values()) <= set(reg.organs)
    got = {label: stance_reader_organ(label, reg.stance_workflow_organ) for label in LIVE_LABELS}
    assert got == LIVE_LABELS


def test_an_unknown_or_missing_workflow_is_not_guessed():
    from orion.integration.organs import load_organs

    m = load_organs().stance_workflow_organ
    assert stance_reader_organ(None, m) is None and stance_reader_organ("", m) is None
    assert stance_reader_organ("external_room", m) is None and stance_reader_organ("chatty", m) is None


def test_a_stance_workflow_belongs_to_one_organ_and_lives_in_the_registry():
    doc = {"organs": {"a": {"stance_workflows": ["x"]}, "b": {"stance_workflows": ["x"]}}}
    with pytest.raises(ValueError, match="claimed by both"):
        parse_organs(doc)
    with pytest.raises(ValueError, match="stance_workflows must be a list"):
        parse_organs({"organs": {"a": {"stance_workflows": "x"}}})
    reg = parse_organs({"organs": {"a": {"stance_workflows": ["x", "x_y"]}, "b": {"stance_workflows": ["x_y_z"]}}})
    assert stance_reader_organ("x_y_z_w", reg.stance_workflow_organ) == "b"  # longest key wins


def test_one_shown_row_per_decision_whatever_organ_it_is_filed_under():
    # Orion round 2: a workflow re-attributed between a post and its retry must not make a second shown row.
    assert arc_shown_id("thought_decision:c1") == arc_shown_id("thought_decision:c1")
    assert arc_shown_id("thought_decision:c1") != arc_shown_id("thought_decision:c2")


# --------------------------------------------------------------------------- the markers readers branch on (q3)


def test_the_arc_markers_are_the_ones_every_reader_matches():
    """An arc read's run ref starts with ARC_RUN_REF_PREFIX and an arc use's citing_ref holds ARC_CITE_MARK. Five
    readers branch on those strings in SQL; a change to either constant must fail here, not drift silently."""
    from orion.integration.coverage import ARC_READS_SQL, NOW_READS_SQL, VIA_ARC_SQL
    from orion.schemas.temporal_self import ARC_CITE_MARK, ARC_RUN_REF_PREFIX

    assert (ARC_RUN_REF_PREFIX, ARC_CITE_MARK) == ("thought_decision:", "|arc:")
    events = dict(_ev(i, hours=i) for i in range(2))
    ae = arc_events([("a", ["chat_history_log:0", "chat_history_log:1"])], events)
    r = record_arc_use(shown_id="s", reader_organ="chat", shown_event_ids=ae.event_ids, cited=ae,
                       decision_ref=f"{ARC_RUN_REF_PREFIX}c1", cited_at=T)
    assert all(u.citing_ref == f"{ARC_RUN_REF_PREFIX}c1{ARC_CITE_MARK}a" for u in r.uses)
    # #4120: Prime hunger + headline rate refuse every CODE_CITE_MARKS entry; output_used refuses seed only (arc counts).
    from orion.prime.hunger import HUNGER_USED_SQL
    from orion.schemas.temporal_self import CODE_CITE_MARKS, SEED_CITE_MARK, sql_model_cite, sql_not_seed_cite

    assert ARC_CITE_MARK in CODE_CITE_MARKS
    assert f"position('{ARC_CITE_MARK}' IN u.citing_ref) = 0" in sql_model_cite("u.citing_ref")
    assert f"position('{SEED_CITE_MARK}' IN COALESCE(eu.citing_ref, '')) = 0" in sql_not_seed_cite(
        "COALESCE(eu.citing_ref, '')")
    assert f"position('{ARC_CITE_MARK}' IN COALESCE(eu.citing_ref, '')) = 0" not in sql_not_seed_cite(
        "COALESCE(eu.citing_ref, '')")
    hunger = (REPO / "services/orion-durable-runs/app/temporal_self_store.py").read_text()
    assert "AND {HUNGER_USED_SQL})" in hunger and HUNGER_USED_SQL == sql_model_cite("u.citing_ref")
    output_used = (REPO / "orion/grammar/output_used.py").read_text()
    assert """sql_not_seed_cite("COALESCE(eu.citing_ref, '')")""" in output_used
    assert """sql_model_cite("COALESCE(eu.citing_ref, '')")""" not in output_used
    assert f"position('{ARC_CITE_MARK}' IN citing_ref) > 0" in VIA_ARC_SQL
    assert f"COALESCE(s.reader_run_ref, '') NOT LIKE '{ARC_RUN_REF_PREFIX}%%'" in NOW_READS_SQL
    assert f"COALESCE(s.reader_run_ref, '') LIKE '{ARC_RUN_REF_PREFIX}%%'" in ARC_READS_SQL
    replay = (REPO / "orion/temporal_self/evals/run_arc_use_replay.py").read_text()
    assert f"citing_ref LIKE '{ARC_RUN_REF_PREFIX}%%{ARC_CITE_MARK}%%'" in replay
    assert f"reader_run_ref LIKE '{ARC_RUN_REF_PREFIX}%%'" in replay
