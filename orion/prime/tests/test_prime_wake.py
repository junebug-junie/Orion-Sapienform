"""Why Prime woke, as data (orion/prime/wake.py, issue #5156)."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from orion.prime.state import MAX_PENDING_CHANGES, PrimeStateV1, note_change
from orion.prime.wake import CHANGE_CODES, WAKE_DATA_CAP, WAKE_MARK, change, split_wake, wake_fields, wake_note
from orion.temporal_self.sources import prime_thought

ROOT = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


def need(name, ref):
    return SimpleNamespace(name=name, ref=ref, key=f"{name}:{ref}")


def test_every_place_that_records_a_change_passes_a_listed_code_a_ref_and_a_time():
    calls, used = 0, set()
    for base in ("orion/prime", "services/orion-mind/app"):
        for path in sorted((ROOT / base).rglob("*.py")):
            if {"tests", "evals"} & set(path.parts):
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                name = getattr(getattr(node, "func", None), "id", None) or getattr(getattr(node, "func", None), "attr", None)
                if not isinstance(node, ast.Call) or name not in ("note_change", "note_outcome"):
                    continue
                kw = {k.arg: k.value for k in node.keywords}
                where = f"{path.relative_to(ROOT)}:{node.lineno}"
                assert {"code", "ref", "at"} <= set(kw), f"{where} records a change with no code, ref or time"
                if path.name == "state.py" and isinstance(kw["code"], ast.Name):
                    continue  # note_outcome handing its own arguments on
                assert isinstance(kw["code"], ast.Constant) and kw["code"].value in CHANGE_CODES, where
                calls, used = calls + 1, used | {kw["code"].value}
    assert calls >= 19 and used == CHANGE_CODES  # no code in the list that nothing writes


def test_a_state_saved_with_plain_sentences_still_loads():
    state = PrimeStateV1.model_validate({"pending_changes": ["concern faded: 'x'"]})
    (c,) = state.pending_changes
    assert (c.text, c.code, c.ref, c.at) == ("concern faded: 'x'", "unlisted", None, None)
    assert PrimeStateV1.model_validate_json(state.model_dump_json()) == state


def test_the_full_list_drops_the_oldest_and_counts_it():
    state = PrimeStateV1()
    assert "pending_dropped" not in state.model_dump()
    for i in range(MAX_PENDING_CHANGES + 3):
        state = note_change(state, f"c{i}", code="act_settled", ref=f"act:{i}", at=NOW)
    assert len(state.pending_changes) == MAX_PENDING_CHANGES and state.pending_changes[0].text == "c3"
    assert state.pending_dropped == 3


def test_hunger_goes_first_then_the_oldest_change_and_the_rest_is_kept():
    two = [change("a", code="concern_answered", ref="prime_concern:1", at=NOW, detail="curiosity"),
           change("b", code="project_step", ref="project:2", at=NOW)]
    s, h = need("surprise", "experience:9"), need("horizon", "prime_concern:1")
    f = wake_fields(two, woke_need=s, needs=[s, h])
    assert (f["wake_road"], f["wake_reason"], f["wake_ref"]) == ("hunger", "need:surprise", "experience:9")
    assert [a["reason"] for a in f["wake_also"]] == ["concern_answered", "project_step", "need:horizon"]
    f = wake_fields(two, needs=[h])
    assert (f["wake_road"], f["wake_reason"], f["wake_detail"]) == ("change", "concern_answered", "curiosity")
    assert [a["reason"] for a in f["wake_also"]] == ["project_step", "need:horizon"]
    assert wake_fields([], needs=[]) is None and wake_note(None) == ""


def test_a_reason_outside_the_list_is_stored_as_unlisted():
    f = wake_fields([change("x", code="made_up", ref=None, at=NOW)])
    assert (f["wake_road"], f["wake_reason"]) == ("change", "unlisted")


def test_the_fields_reach_the_thoughts_temporal_self_row_and_leave_its_label():
    fields = wake_fields([change("a", code="question_settled", ref="curiosity_run:7", at=NOW, detail="answered")], dropped=2)
    note = "woke: my question settled | did nothing | shown_episodes: a, b" + wake_note(fields)
    row = {"act_id": "act_1", "object_ref": "prime_thought:t", "opened_at": NOW, "closed_at": NOW, "outcome_note": note}
    ev = prime_thought(row)
    assert {k: v for k, v in ev.payload.items() if k.startswith("wake_")} == fields
    assert "wake_data" not in ev.label and ev.label.startswith("woke: my question settled")
    # A permission answer ("yes (once) curiosity") and an older thought carry no wake: they are in no count.
    plain = prime_thought({**row, "outcome_note": "yes (once) curiosity"})
    assert not [k for k in plain.payload if k.startswith("wake_")] and plain.label == "yes (once) curiosity"


def test_a_long_list_is_cut_by_whole_entries_and_says_so():
    many = [change("x", code="concern_answered", ref="prime_concern:" + "f" * 180, at=NOW) for _ in range(20)]
    note = wake_note(wake_fields(many))
    assert len(note) <= len(WAKE_MARK) + WAKE_DATA_CAP
    _head, f = split_wake("n" + note)
    assert len(f["wake_also"]) + f["wake_also_cut"] == 19 and f["wake_also_cut"] > 0


def test_a_reason_that_was_lost_never_looks_like_no_reason():
    for tail in ('{"wake_road":"change"', '{"wake_road":"made_up"}', "[]"):  # cut on the way, or a road nobody knows
        assert split_wake("n" + WAKE_MARK + tail) == ("n", {"wake_unreadable": True})
    assert split_wake("woke: an older thought") == ("woke: an older thought", {})
    row = {"act_id": "a", "opened_at": NOW, "closed_at": NOW, "outcome_note": "woke: x" + WAKE_MARK + '{"wake_ro'}
    assert prime_thought(row).payload["wake_unreadable"] is True
    nasty = wake_fields([], woke_need=need("surprise", "\x00" * 5000))  # each of these is six characters in JSON
    assert split_wake("n" + wake_note(nasty))[1]["wake_reason"] == "need:surprise"
    f = split_wake("n" + wake_note({"wake_road": "hunger", "wake_reason": "need:surprise", "wake_ref": "x" * 9000, "wake_also": [1]}))[1]
    assert (f["wake_road"], f["wake_reason"], f["wake_also_cut"]) == ("hunger", "need:surprise", 1)


def test_the_other_readers_of_a_close_note_read_it_the_same_with_and_without_wake_data():
    from orion.dig.organs import wake_reason
    from orion.grammar.promise_acts import is_void_note, promise_close_kind
    from orion.prime.evals.run_prime_hunger_replay import PULL_SQL, _held_after
    from orion.prime.evals.run_prime_report import thoughts
    from orion.refs import _render_act
    from orion.self_monitor.adapters import act_outcome
    from orion.self_monitor.replay import _outcome_word

    tail = wake_note(wake_fields([change("a", code="question_settled", ref="curiosity_run:7", at=NOW)], dropped=3))
    notes = ["woke: need:surprise experience:9 | concerns +1 -0 kept 2", "woke: a concern faded | did nothing", "quiet: nothing",
             "preempted by a turn", "failed: no seat", "raised: x", "abandoned", "no_planner_decisions", "the worker died",
             "void:host_resting x"]
    for note in notes:
        for value in (0.0, 1.0):
            row = {"act_id": "a", "verb": "infer", "closed_at": NOW, "outcome_source": "producer", "outcome_value": value}
            bare, full = {**row, "outcome_note": note}, {**row, "outcome_note": note + tail}
            for read in (act_outcome, _outcome_word, lambda r: thoughts([r]), lambda r: wake_reason(r["outcome_note"]),
                         lambda r: _held_after(r["outcome_note"], 4), lambda r: is_void_note(r["outcome_note"]),
                         lambda r: promise_close_kind("producer", r["outcome_note"], True)):
                assert read(full) == read(bare), note
            shown = _render_act(full)
            assert [x for x in shown if not x.startswith("why it woke")] == _render_act(bare)
            assert "why it woke: change, question_settled (curiosity_run:7); 0 other reasons waited, 3 were dropped for room" in shown
    assert f"'{WAKE_MARK}'" in PULL_SQL["thoughts"]  # the replay takes the note before it
