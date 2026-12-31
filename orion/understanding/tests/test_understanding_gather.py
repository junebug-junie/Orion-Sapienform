from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.integration.organs import load_organs
import re

from orion.understanding import gather as gather_module
from orion.understanding.gather import READER_ORGAN, gather, with_reader
from orion.understanding.verify import EVIDENCE_MAX_AGE
from orion.understanding.sql import BODY_SQL, WINDOW_EVENTS_SQL, WINDOW_ROWS_PER_KIND, bodies_by_event, body_params

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
UUID = "cd239b59-1fd0-5ec2-bc17-a61fdc05ea5c"


def ev(event_id, kind="prime_thought", label="the fan order is late again", minutes=60, **extra):
    return {"event_id": event_id, "source_kind": kind, "occurred_at": NOW - timedelta(minutes=minutes), "label": label,
            "verdict": None, "payload_json": {}, "source_ref": event_id, "correlation_id": None, "subject_ref": None,
            "related_refs": [], "salience": None, "surprise_nats": None, **extra}


def run(rows, bodies=None, **kw):
    return gather(rows, bodies or {}, since=NOW - timedelta(days=1), as_of=NOW, run_ref="r1", registry=load_organs(), **kw)


def test_unreadable_and_excluded_rows_take_no_seat():
    rows = [ev("newest", "chat_turn", "", minutes=1), ev("older", "chat_turn", "", minutes=9), ev("gpu", "gpu_wait", "waited"),
            ev("window", "consolidation_window_close", "memory window closed")]
    got = run(rows, {"older": {"prompt": "is the fan here?", "response": "not yet"}})
    assert [e.event_id for e in got.events] == ["older"] and "is the fan here?" in got.events[0].text
    assert got.seen_by_kind == {"chat_turn": 2, "consolidation_window_close": 1}
    assert got.unreadable_by_kind == {"chat_turn": 1, "consolidation_window_close": 1}
    assert got.gathered_by_kind == {"chat_turn": 1}


def test_a_busy_kind_cannot_fill_the_picture():
    rows = [ev(f"f{i}", "prediction_surprise", f"cabinet forecast number {i}", minutes=i) for i in range(50)]
    got = run([*rows, ev("thought"), ev("dream", "dream_day", "a quiet workshop")])
    assert got.gathered_by_kind == {"prediction_surprise": 2, "prime_thought": 1, "dream_day": 1}


def test_a_name_juniper_called_wrong_is_no_evidence_and_her_correction_is():
    told = ev("told", "name_told", "Orion was told a name: Ana at the door", minutes=30)
    fix = ev("fix", "name_correction", "Juniper said a name Orion was told was wrong", minutes=5, payload_json={"told_event_id": "told"})
    assert [e.event_id for e in run([told]).events] == ["told"]
    got = run([told, fix])
    assert [e.event_id for e in got.events] == ["fix"] and got.unreadable_by_kind == {"name_told": 1}
    fix["payload_json"] = {"told_event_id": "told", "withdrawn_at": "2026-12-30T00:00:00+00:00"}      # she took it back: the name stands
    assert [e.event_id for e in run([told, fix]).events] == ["told"]
    # Corrected while the telling turn still ran: no link, but the same visit and name.
    told["payload_json"], fix["payload_json"] = {"visit_id": "v1", "said_label": "Ana"}, {"visit_id": "v1", "said_label": "Ana", "told_event_id": None}
    assert [e.event_id for e in run([told, fix]).events] == ["fix"]
    told["payload_json"]["visit_id"] = "v2"          # another visit of theirs is not in doubt
    assert {e.event_id for e in run([told, fix]).events} == {"told", "fix"}


def test_camera_presses_take_one_seat_and_the_newest_press_has_it():
    """None of these rows is scored, so all stand at 0.5 and the kind with fewer rows goes first (now._fair_order): one press
    takes a seat a frame would have had. A second press takes none while another camera kind has a row (seen in a replay
    of 2026-12-24, 09:19 to 11:48 UTC)."""
    press = [ev(f"press_{state}", "camera_switch", f"The laptop camera was turned {state}", minutes=m,
                payload_json={"stream_id": "carbon", "state": state}) for state, m in (("on", 22), ("off", 21))]
    frames = [ev(f"frame{i}", "vision_percept", "", minutes=i, payload_json={"entities": ["chair"]}) for i in range(5)]
    assert [e.event_id for e in run([*press, *frames]).events] == ["press_off", "frame0"]
    rooms = [ev(f"room{i}", "presence_transition", "home", minutes=90 + i, payload_json={"from_state": "absent", "to_state": "home"})
             for i in range(3)]
    assert {e.event_id for e in run([*press, *frames, *rooms]).events} == {"press_off", "room0"}


def test_an_event_about_a_held_concern_comes_first():
    rows = [ev("fresh", "dream_day", "a quiet workshop", minutes=1), ev("old", minutes=600)]
    got = run(rows, held=["old"])
    assert got.events[0].event_id == "old" and got.events[0].held_refs == ("old",)


def test_an_event_on_a_held_arcs_subject_comes_first():
    rows = [ev("fresh", "dream_day", "a quiet workshop", minutes=1), ev("old", minutes=600, subject_ref="subject:fan")]
    assert run(rows, held=["arc:a1"]).events[0].event_id == "fresh"
    assert run(rows, held=["arc:a1"], arc_subjects={"a1": "subject:fan"}).events[0].held_refs == ("arc:a1",)


def test_the_seat_limit_holds_and_only_the_last_review_round_of_a_pull_request_is_offered():
    rounds = [ev(f"round{n}", "body_change_review", f"round {n} on the fan change", minutes=60 - n,
                 payload_json={"pr_number": 7, "round_index": n}) for n in (1, 2)]
    assert [e.event_id for e in run(rounds).events] == ["round2"]
    assert len(run([*rounds, ev("thought"), ev("dream", "dream_day", "a quiet workshop")], max_events=2).events) == 2


def test_a_pinned_event_keeps_its_seat_when_newer_ones_of_its_organ_would_take_it():
    newer = [ev(f"a{i}", "arousal_transition", "engaged", minutes=i) for i in range(1, 9)]
    rows = [*newer, ev("opened", "arousal_transition", "strained", minutes=400), ev("thought")]
    assert "opened" not in [e.event_id for e in run(rows).events]
    got = [e.event_id for e in run(rows, pinned=["opened"]).events]
    assert got[0] == "opened" and got.count("opened") == 1 and "thought" in got
    assert len(run(rows, pinned=["opened"], max_events=2).events) == 2
    old = run([*newer, ev("opened", "arousal_transition", "strained", minutes=EVIDENCE_MAX_AGE.total_seconds() / 60 + 1)], pinned=["opened"])
    assert "opened" not in [e.event_id for e in old.events]  # too old to cite is too old to pin


def test_a_run_looks_at_24_events_unless_told_otherwise(monkeypatch):
    asked = []
    real = gather_module.build_now
    monkeypatch.setattr(gather_module, "build_now", lambda **kw: asked.append(kw["max_items"]) or real(**kw))
    run([ev("thought")])
    run([ev("thought")], max_events=5)
    assert asked == [24, 5]


def test_the_statements_read_what_the_rules_need():
    """No database in CI, so the text is checked: each body column evidence.py reads, and the window's two ends."""
    for kind, columns in {"chat_turn": ("prompt", "response"), "memory_episode": ("statement", "invalid_at"),
                          "curiosity_run": ("per_prior",), "reading_turn": ("body",)}.items():
        selected = BODY_SQL[kind][1].split("FROM")[0]
        assert "AS ref" in selected or "r.ref" in selected
        for column in columns:
            assert re.search(rf"\b{column}\b", selected), (kind, column)
    assert set(BODY_SQL) == {"chat_turn", "memory_episode", "curiosity_run", "reading_turn"}
    # a row stored exactly at the last run's end belongs to that run, and one stored exactly now belongs to this one
    assert "ingested_at > %(since)s AND ingested_at <= %(as_of)s" in WINDOW_EVENTS_SQL


def test_an_event_too_old_to_cite_takes_no_seat_and_a_late_one_does():
    got = run([ev("late", minutes=11 * 1440), ev("ancient", minutes=181 * 1440)])
    assert [e.event_id for e in got.events] == ["late"]
    assert (got.too_old_by_kind, got.unreadable_by_kind) == ({"prime_thought": 1}, {})
    assert len(run([ev("edge", minutes=180 * 1440)]).events) == 1  # exactly 180 days old can still be cited


def test_the_window_is_cut_per_kind_and_still_counts_every_row():
    for part in (f"kind_rank <= {WINDOW_ROWS_PER_KIND}", "count(*) OVER (PARTITION BY source_kind) AS kind_total",
                 "row_number() OVER (PARTITION BY source_kind ORDER BY ingested_at DESC, event_id) AS kind_rank"):
        assert part in WINDOW_EVENTS_SQL
    got = run([ev("a", kind_total=4000), ev("b", kind_total=4000)])
    assert (got.seen_by_kind, got.read_by_kind) == ({"prime_thought": 4000}, {"prime_thought": 2})


def test_a_lost_label_is_reported_and_a_window_with_nothing_is_empty():
    assert run([ev("blank", label="")]).label_lost_by_kind == {"prime_thought": 1}
    assert run([]).events == ()


def test_the_reader_is_added_to_a_copy_and_hides_no_kind():
    registry = load_organs()
    copy = with_reader(registry)
    assert READER_ORGAN in copy.organs and copy.organ_of == registry.organ_of
    assert with_reader(copy) is copy


def test_bodies_are_found_by_each_kinds_own_ref():
    rows = [ev("m", "memory_episode", source_ref=UUID), ev("bad", "memory_episode", source_ref="not-a-uuid"),
            ev("r", "reading_turn", source_ref="act_1", correlation_id="corr-1"), ev("c", "chat_turn", source_ref="t1")]
    assert body_params("memory_episode", rows) == {"refs": [UUID, "not-a-uuid"], "uuids": [UUID]}
    assert body_params("reading_turn", rows)["refs"] == ["corr-1"]
    got = bodies_by_event(rows, {"memory_episode": [{"ref": UUID, "statement": "s"}], "reading_turn": [{"ref": "corr-1", "body": "b"}]})
    assert sorted(got) == ["m", "r"] and got["r"]["body"] == "b"
