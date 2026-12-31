"""The weekly measure: controls first, the score only after they pass, every way it can refuse, and the row's own rules.

Made-up rows only. The controls are stood in for by a record that passed or failed: running 100 of each takes hours.
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import date, datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from orion.schemas.integration_measure import (
    IntegrationMeasureRunBriefV1, IntegrationMeasureV1, measure_label, run_id_for, window_bounds,
)
from orion.substrate import integration_measure as im
from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_controls as ic
from orion.substrate import integration_rung_load as load

END = date(2026, 12, 28)
KINDS = {p: ks[0] for p, ks in ir.PARTS.items()}


def controls(**over) -> dict:
    seen = {ir.HEADLINE: {"strength": 0.4, "bits_per_step": 0.03}}
    return {"passed": True, "failures": [], "not_tested": ["8 pair prime+seeing: the cause never shows"], "passes_not_measured": {},
            "2_one_system": {"one_system": {"what_this_test_can_see": seen}, "strict_pass_finds_it_when_own_jobs_fill_the_queue": 0.2},
            "5_outage": {"short_unmarked": {ir.HEADLINE: {"above": 0.03}}}} | over


class Db:
    """Answers each query from made-up rows, and keeps what was asked."""

    def __init__(self, *, linked=0.0, extra=(), census=None, seed=3):
        rng = np.random.default_rng(seed)
        drive = np.zeros(ir.WINDOW_HOURS)
        rows = []
        for t in range(1, ir.WINDOW_HOURS):
            now = np.zeros(4)
            for i, (part, m) in enumerate(zip(KINDS, (2, 3, 2, 9))):
                now[i] = rng.poisson(m * np.exp(linked * drive[t - 1]) * rng.gamma(3) / 3)
                rows += [[KINDS[part], str(t + rng.random()), f"{part}-{t}-{j}", "", "", "", "", "f", "f"] for j in range(int(now[i]))]
            drive[t] = np.clip((now.sum() - 16) / 8, -1.5, 1.5)
        self.rows = rows + list(extra)
        self.census = census or {**{k: 500 for k in KINDS.values()}, "gpu_wait": 200, "hub_browse": 7, "metacog_observation": 5000}
        self.asked: list[str] = []

    def __call__(self, q: str):
        self.asked.append(q)
        if "bus_traffic_rollup_5m" in q:
            return [[str(h), "b", " ".join(f"{s}=30" for s in load.NEEDED)] for h in range(ir.WINDOW_HOURS)]
        if "floor(" in q:
            return [[str(h), "5"] for h in range(ir.WINDOW_HOURS) if h not in (100, 101)]
        if "waited_ms" in q:
            return [[str(t + 0.5), "900", "cortex-exec", ""] for t in range(0, ir.WINDOW_HOURS, 3)]
        if "WITH ids" in q:
            return [["metacog_observation", "5000", "32", "9"]]
        if "orion_metacog" in q:
            return [["transport", "whole route", "2000"], ["chat_turn", "", "9"]]
        if "source_ref" in q:
            return self.rows
        return [[k, str(n)] for k, n in self.census.items()]


def run(db, monkeypatch, record=None, end=END):
    ran = []
    monkeypatch.setattr(ic, "run_controls", lambda world, run, runs: ran.append(runs) or copy.deepcopy(record or controls()))
    out = im.measure(db, end, runner=lambda w: None)
    out["_controls_ran"] = ran
    return out


def as_row(out: dict, end=END) -> IntegrationMeasureV1:
    a, b = window_bounds(end)
    return IntegrationMeasureV1(run_id=run_id_for(end), window_start=a, window_end=b, finished_at=datetime(2026, 12, 28, 15, tzinfo=timezone.utc),
                                **{k: v for k, v in out.items() if k != "_controls_ran"})


def test_a_window_that_passes_its_controls_gets_a_whole_row(monkeypatch):
    out = run(Db(), monkeypatch)
    row = as_row(out)
    assert out["_controls_ran"] == [100] and row.outcome != "could_not_measure" and row.why is None
    assert row.size_low < row.size_bits_per_step < row.size_high
    assert row.parts_used == list(ir.PARTS) and row.missing_hours == 2 and set(row.passes) == set(ir.PASSES)
    assert row.hours_checked + row.hours_checked_in_part + row.hours_not_checkable == ir.WINDOW_HOURS
    assert row.controls_not_tested == ["8 pair prime+seeing: the cause never shows"] and row.controls_failures == []
    assert row.passes[ir.HEADLINE]["distinct_null_draws"] == 840 and row.passes[ir.HEADLINE]["bits_per_step"] == round(row.size_bits_per_step, 5)
    assert (row.strict_pass_finds_rate, row.outage_reads_rate, row.controls_runs) == (0.2, 0.03, 100)
    assert "not two independent results" in row.sentence  # 27 days, moved on by 7: 20 are shared
    assert "The version with outreach was not run." in row.sentence and "printed beside it" not in row.sentence
    assert "Noticing: 5,000 rows, 2,000 summed over whole routes, 32 sharing" in row.sentence
    assert {k.kind: k.rows for k in row.left_out_kinds} == {"gpu_wait": 200, "hub_browse": 7, "metacog_observation": 5000}
    label = measure_label(row)
    assert len(label) <= 300 and "2026-12-01 to 2026-12-28" in label and f"{row.size_bits_per_step:.4f}" in label and "by 1.5" in label


def test_a_week_that_reports_a_link_says_how_many_shared_cause_checks_say_nothing(monkeypatch):
    """Orion, review 3 of PR #5852: the row listed them and the sentence said the number was not known."""
    real, linked = ir.run_passes, lambda s: dataclasses.replace(s, size=0.05, p_real=0.999)
    monkeypatch.setattr(ir, "run_passes", lambda *a, **k: {name: linked(s) for name, s in real(*a, **k).items()})
    row = as_row(run(Db(), monkeypatch))
    assert row.outcome == "above" and len(row.controls_not_tested) == 1
    assert " 1 checks for a shared cause say nothing" in row.sentence and "is not known" not in row.sentence


def test_the_interval_is_about_the_printed_size():
    grid = ir.window_grid(1.0)
    rng = np.random.default_rng(0)
    counts = rng.poisson(4, size=(grid.n, 4)).astype(float)
    prep = ir.prepare(counts, grid)
    score = ir.score(prep, ir.part_names(), n_null=20, rng=np.random.default_rng(1))
    cost = ir.step_costs(prep, score.partitions[score.cut])
    assert np.nanmean(cost) == pytest.approx(score.size)  # the interval is about the number that is printed
    low, high = im.size_interval(prep, score, seed=1)
    assert low < score.size < high


@pytest.mark.parametrize("record,why", [
    (controls(passed=False, failures=["4 juniper: leaks"]), "controls failed: 4 juniper: leaks"),
    (controls(passes_not_measured={ir.HEADLINE: "needs a link of strength 2"}), "the main pass is blind here"),
])
def test_nothing_real_is_scored_unless_the_controls_pass(monkeypatch, record, why):
    monkeypatch.setattr(ir, "run_passes", lambda *a, **k: pytest.fail("scored the real rows"))
    out = run(Db(), monkeypatch, record)
    row = as_row(out)
    assert row.outcome == "could_not_measure" and why in row.why and row.size_bits_per_step is None
    assert row.outage_reads_rate == 0.03 and row.parts_used and why.split(":")[0] in measure_label(row)


def test_a_kind_nobody_placed_stops_the_run_with_its_name(monkeypatch):
    db = Db(census={"prime_thought": 9, "chore": 3, "brand_new_kind": 1, "newer_kind": 1})
    row = as_row(run(db, monkeypatch))
    assert row.outcome == "could_not_measure" and "brand_new_kind, newer_kind" in row.why and "chore" not in row.why and len(db.asked) == 1


def test_a_dropped_part_is_named_with_its_rows_and_reason(monkeypatch):
    db = Db()
    db.rows = [r for r in db.rows if r[0] != "prime_thought" or float(r[1]) < 100]
    row = as_row(run(db, monkeypatch))
    assert row.outcome == "could_not_measure" and row.controls_runs is None
    [part] = row.dropped_parts
    assert part.part == "prime" and part.rows == row.rows_by_part["prime"] > 0 and "of hours" in part.reason
    assert row.parts_used == ["inquiry", "imagining", "seeing"]


def test_missing_records_are_a_reason(monkeypatch):
    db = Db()
    read = lambda q: [] if "floor(" in q and "bus_traffic" not in q else db(q)  # noqa: E731
    row = as_row(run(read, monkeypatch))
    assert row.outcome == "could_not_measure" and "100% of hours" in row.why


def test_it_never_measures_itself(monkeypatch):
    """Not in a part, and a row that names a measurement is dropped and counted (acceptance 9)."""
    assert all(ir.MEASURE_KIND not in ks for ks in ir.PARTS.values()) and ir.MEASURE_KIND in ir.LEFT_OUT
    plain = as_row(run(Db(), monkeypatch))
    naming = [["prime_thought", str(300 + i / 50), f"n{i}", "", "integration_measure:integration-measure-20270104", "", "", "f", "f"] for i in range(40)]
    row = as_row(run(Db(extra=naming, census={**Db().census, "integration_measure": 1}), monkeypatch))
    assert row.rows_dropped == {"names_an_integration_measure": 40}
    assert (row.rows_by_part, row.size_bits_per_step) == (plain.rows_by_part, plain.size_bits_per_step)
    assert [k.kind for k in row.left_out_kinds if k.kind == "integration_measure"]
    monkeypatch.setattr(ir, "names_a_measure", lambda r: False)  # the guard off: the rows get in, so the test above means something
    assert as_row(run(Db(extra=naming), monkeypatch)).rows_by_part["prime"] == plain.rows_by_part["prime"] + 40


@pytest.mark.parametrize("name,ours", [
    ("experience:integration_measure:integration-measure-20270104", True), ("integration_measure:integration-measure-20270104", True),
    ("integration-measure-20270104", True), ("durable_run:integration-measure-20270104", True),
    ("experience:action_outcome:160856", False), ("concern:integration", False), ("", False),
])
def test_a_row_that_names_a_measure_in_any_form_is_known(name, ours):
    assert ir.names_a_measure(ir.Row(kind="prime_thought", at=1.0, names=("experience:x:1", name))) is ours


def test_the_fixed_window_and_a_short_controls_run_are_refused():
    read = lambda q: pytest.fail("read the database before refusing")  # noqa: E731
    with pytest.raises(ValueError, match="scored once"):
        im.measure(read, date(2026, 12, 22), runner=None)
    with pytest.raises(ValueError, match="at least 100"):
        im.measure(read, END, runner=None, runs=5)
    for end in ("2026-12-22", "2026-12-01"):
        with pytest.raises(ValidationError, match="scored once"):
            IntegrationMeasureRunBriefV1(integration_measure="integration.measure", window_end=end)
    assert IntegrationMeasureRunBriefV1(integration_measure="integration.measure", window_end="2026-12-28").window_end == date(2026, 12, 28)


def test_a_failed_read_raises_and_is_never_a_row():
    def read(q):
        raise RuntimeError("permission denied for table bus_traffic_rollup_5m")
    with pytest.raises(RuntimeError, match="permission denied"):
        im.measure(read, END, runner=None)


@pytest.mark.parametrize("change", [
    {"why": "x"}, {"size_low": None}, {"p_real": None}, {"detectable": None}, {"parts_used": []}, {"controls_runs": 5},
    {"controls_failures": ["x"]}, {"size_bits_per_step": float("nan")}, {"run_id": "integration-measure-20270101"},
    {"window_start": datetime(2026, 12, 2, tzinfo=timezone.utc)}, {"outcome": "could_not_measure"},
])
def test_a_half_filled_row_is_refused(monkeypatch, change):
    good = as_row(run(Db(), monkeypatch)).model_dump() if not hasattr(test_a_half_filled_row_is_refused, "good") else test_a_half_filled_row_is_refused.good
    test_a_half_filled_row_is_refused.good = good
    IntegrationMeasureV1.model_validate(good)
    with pytest.raises(ValidationError):
        IntegrationMeasureV1.model_validate({**good, **change})


def test_the_label_is_never_over_the_limit(monkeypatch):
    long = controls(passed=False, failures=["a very long reason " * 40])
    label = measure_label(as_row(run(Db(), monkeypatch, long)))
    assert len(label) <= 300 and label.endswith("...")


def test_the_pool_runs_every_job_once_in_order(monkeypatch):
    """Two real worker processes, a stand-in job."""
    monkeypatch.setattr(ic, "one_run", lambda world, spec, seed: (world, spec, seed))
    jobs = [("a", s) for s in range(11)]
    assert load.pool_runner("w", 2, nice=1)(jobs) == [("w", "a", s) for s in range(11)]


def test_the_code_revision_changes_with_the_code(monkeypatch, tmp_path):
    before = im.code_revision()
    other = tmp_path / "integration_rung.py"
    other.write_bytes(open(ir.__file__, "rb").read() + b"\n# changed\n")
    monkeypatch.setattr(im, "CODE_FILES", (str(other), *im.CODE_FILES[1:]))
    assert im.code_revision() != before
