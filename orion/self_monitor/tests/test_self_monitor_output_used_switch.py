"""Act consequence bets, Patch 1b: the series break holds each switched faculty's grade until 30 graded answers.

The replay tool (orion.self_monitor.series_replay) reads stored bets and cannot simulate a switch that has not
happened, so this drives the real adapter (adapters.grammar_act) and the real reducer (record.reduce_bets) with
rows shaped like the ledger's: old artifact_produced producer closes, then output_used closes (resolver used,
expired unused, producer no_output, void unobservable) for every actor in config/grammar/output_used_families.yaml.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.grammar.output_used import NO_OUTPUT_NOTE, UNOBSERVABLE_NOTE, UNUSED_NOTE, USED_NOTE
from orion.grammar.output_used_families import load_output_used_actors
from orion.self_monitor import adapters
from orion.self_monitor.record import SERIES_CUTOVER, reduce_bets

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
VERB = {"thought.painting": "make", "hub.world_pulse_read": "look", "hub.retro_watch": "look", "dream.cycle": "make"}
REF = {"thought.painting": "durable_run:3f1c2a9e-0000", "hub.world_pulse_read": "https://example.org/a",
       "hub.retro_watch": "retro_sitting:S1", "dream.cycle": "dream_cycle:c1"}


def _row(actor, i, signal, value, source, note, age_h):
    closed = NOW - timedelta(hours=age_h)
    return {"act_id": f"{actor}:{signal}:{i}", "actor": actor, "verb": VERB[actor], "signal_id": signal,
            "object_ref": REF[actor], "predicted": 0.5, "opened_at": closed - timedelta(minutes=20),
            "closed_at": closed, "outcome_value": value, "outcome_source": source, "outcome_note": note}


def _old(actor, n=40):
    return [_row(actor, i, "artifact_produced", 1.0 if i % 10 else 0.0, "producer", "ok" if i % 10 else "", 100 + i)
            for i in range(n)]


def _new(actor, n_graded, start=0):
    """n_graded graded output_used closes (1 in 5 used), each followed by a void one that must not count."""
    rows = []
    for i in range(n_graded):
        if i % 5 == 0:
            rows.append(_row(actor, start + i, "output_used", 1.0, "resolver", USED_NOTE, 1 + i * 0.5))
        elif i % 5 == 1:
            rows.append(_row(actor, start + i, "output_used", 0.0, "producer", NO_OUTPUT_NOTE, 1 + i * 0.5))
        else:
            rows.append(_row(actor, start + i, "output_used", 0.0, "expired", UNUSED_NOTE, 1 + i * 0.5))
        rows.append(_row(actor, 1000 + start + i, "output_used", 0.0, "expired", UNOBSERVABLE_NOTE, 1 + i * 0.5))
    return rows


def _record(actor, rows):
    bets = [b for b in (adapters.grammar_act(r) for r in rows) if isinstance(b, adapters.SettledBetV1)]
    recs = [r for r in reduce_bets(bets, now=NOW) if r.faculty.startswith(f"act.{actor}.{VERB[actor]}")]
    assert len(recs) == 1, [r.faculty for r in recs]
    return recs[0]


@pytest.mark.parametrize("actor", sorted(load_output_used_actors()))
def test_switched_faculty_keeps_its_old_grade_until_30_graded_answers(actor):
    assert actor in VERB, f"add {actor} to VERB/REF"
    old = _old(actor)
    base = _record(actor, old)
    for n in (1, 15, SERIES_CUTOVER - 1):
        rec = _record(actor, old + _new(actor, n))
        assert rec.candidate_status == base.candidate_status, (actor, n, rec.reasons)
        assert rec.reliability == base.reliability and rec.n_graded == base.n_graded, (actor, n)
        assert any(r.startswith("series break:") and f"{n}/{SERIES_CUTOVER}" in r for r in rec.reasons), rec.reasons
    cut = _record(actor, old + _new(actor, SERIES_CUTOVER))
    assert cut.n_graded == SERIES_CUTOVER, cut.reasons      # the void (unobservable) closes never count
    assert cut.reliability < 0.5 < base.reliability
    assert any("grading new key only" in r for r in cut.reasons), cut.reasons
