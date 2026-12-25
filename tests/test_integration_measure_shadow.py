"""The weekly integration measure stays out of Orion's now while an attention winner test is open (issue #3296, patch 3).

The same surfaces as tests/test_feeling_shadow_isolation.py, plus Prime's frame itself: identical with and without the
row. It must still show on Inner Sky, with a way back to its row.
"""
from __future__ import annotations

import ast
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

from orion.dig import organs as roundup
from orion.temporal_self import catchup
from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS

REPO = Path(__file__).resolve().parents[1]
KIND = "integration_measure"


def explorer_skips() -> set[str]:
    tree = ast.parse((REPO / "services/orion-explorer/app/readers.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SKIP_KINDS" for t in node.targets):
            return set(ast.literal_eval(node.value.args[0]))
    raise AssertionError("SKIP_KINDS not found")


def test_every_shadow_surface_agrees_while_the_attention_test_is_open():
    """When the test closes, take the kind off all of them in one change. This fails if one is forgotten. The test's id may
    change (it went from 2026-12-d to 2026-12-f on 2026-12-24): what counts is that one is open."""
    test = json.loads((REPO / "config/attention_win_test.json").read_text(encoding="utf-8"))
    surfaces = {"the now": KIND in SHADOW_NOW_EXCLUDED_KINDS, "Prime's catch-up": KIND in catchup.EXCLUDED_KINDS, "the explorers": KIND in explorer_skips(),
                "the letter and the day dream": KIND in roundup.EXCLUDED_KINDS}
    assert len(set(surfaces.values())) == 1, f"out of step: {surfaces}"
    assert surfaces["the now"] or not test["open"], f"attention test {test['test_id']} is open, so the kind stays in shadow"
    rhythm = yaml.safe_load((REPO / "config/integration/organs.yaml").read_text(encoding="utf-8"))["organs"]["rhythm"]
    assert KIND in rhythm["temporal_sources"] and rhythm["exempt_read"] and KIND not in (rhythm.get("salience_magnitude") or {})


def measure_row() -> dict:
    from orion.schemas.integration_measure import IntegrationMeasureV1, run_id_for, window_bounds

    end = date(2026, 12, 28)
    a, b = window_bounds(end)
    row = IntegrationMeasureV1(
        run_id=run_id_for(end), window_start=a, window_end=b, finished_at=datetime(2026, 12, 28, 14, tzinfo=timezone.utc),
        outcome="none_seen", sentence="No integration seen, down to the strength this test can detect: made up.", size_bits_per_step=0.0021,
        size_low=-0.001, size_high=0.0052, weakest_cut="prime | inquiry+imagining+seeing", p_real=0.61, detectable="made up",
        detectable_multiplier=1.4918, detectable_bits_per_step=0.031, parts_used=["prime", "inquiry", "imagining", "seeing"],
        controls_runs=100, passes={"3a_others_waits": {"null_lowest_cut_raw": {"mean": -0.03, "p5": -0.05, "p50": -0.03, "p95": -0.01}}}, spec_revision="rev", parts_hash="h", code_revision="sha256:x")
    return {**row.model_dump(), "stored_at": datetime(2026, 12, 28, 14, 5, tzinfo=timezone.utc)}


def test_the_event_names_window_size_and_strength_and_carries_the_numbers():
    from orion.temporal_self import sources
    from orion.temporal_self.arcs import event_available_at

    event = sources.ADAPTERS[KIND](measure_row(), "America/Denver")
    assert event.event_id == "integration_measure:integration-measure-20261228" and event.source_table == KIND
    for part in ("2026-12-01 to 2026-12-28", "0.0021", "95% -0.0010 to 0.0052", "multiplies a part's next step by 1.5"):
        assert part in event.label
    assert event.verdict == "none_seen" and event.payload["sentence"].startswith("No integration seen")
    assert event.payload["parts_used"] == ["prime", "inquiry", "imagining", "seeing"] and event.payload["p_real"] == 0.61
    assert event.payload["null_lowest_cut_raw"]["p50"] == -0.03 and "passes" not in event.payload
    assert event_available_at(event) == datetime(2026, 12, 28, 14, 5, tzinfo=timezone.utc)
    # After the attention test the now shows it, cut at 200 characters: the numbers must be inside the cut.
    from orion.temporal_self.now import now_label

    shown = now_label(KIND, event.label, event.verdict, event.payload)
    assert len(shown) <= 200 and all(p in shown for p in ("2026-12-01 to 2026-12-28", "0.0021", "multiplies a part's next step by 1.5")), shown
    broken = {**measure_row(), "size_low": None}
    assert sources.ADAPTERS[KIND](broken, "America/Denver") is None  # logged, and no half-true event


def test_the_roundup_behind_the_letter_and_the_day_dream_is_the_same_with_and_without_the_row():
    from orion.integration.organs import load_organs
    from orion.temporal_self import sources
    from orion.temporal_self.now import parse_organs

    registry = parse_organs(yaml.safe_load((REPO / "config/integration/organs.yaml").read_text(encoding="utf-8")))
    assert load_organs()  # the file the letter reads
    event = sources.ADAPTERS[KIND](measure_row(), "America/Denver")
    at = "2026-12-28 14:00:00+00"
    other = {"event_id": "rhythm_measure:1", "source_kind": "rhythm_measure", "source_table": "x", "source_ref": "1", "label": "3 of 4 clocks",
             "verdict": "", "salience": "", "occurred_at": at, "payload": "{}"}
    mine = {**other, "event_id": event.event_id, "source_kind": KIND, "label": event.label}
    plain = {"kinds": [{"source_kind": "rhythm_measure", "n": "1"}], "top": [other], "history": [], "cited": []}
    added = {"kinds": plain["kinds"] + [{"source_kind": KIND, "n": "1"}], "top": [mine, other],
             "history": [{"source_kind": KIND, "day": "2026-12-21", "n": "1"}], "cited": [{**mine, "citing_organ": "prime", "citing_ref": "thought:1"}]}
    day = date(2026, 12, 28)
    a, b = roundup.build(day, plain, registry), roundup.build(day, added, registry)
    assert a.lines == b.lines and any("3 of 4 clocks" in line for line in a.lines)


def test_inner_sky_opens_the_event_back_to_its_row():
    from orion.sky_trail.hops import GENERIC_OK, uncovered_kinds
    from orion.temporal_self import sources

    assert KIND in GENERIC_OK and KIND not in uncovered_kinds()
    assert KIND in sources.EXPERIENCE_ONLY_KINDS and KIND in sources.EXPERIENCE_ONLY_TABLES  # never evidence for an arc


# Everything that may name the measure. A reward, goal, gate or attention file that starts to read it fails here.
MAY_NAME_IT = {
    "orion/cognition/skill_markers.py", "orion/cognition/skills_manifest.py", "services/orion-cortex-exec/app/actions_skill_registry.py",
    "services/orion-cortex-exec/app/verb_adapters.py",                                                    # the verb
    "orion/schemas/durable_run.py", "orion/schemas/integration_measure.py", "orion/schemas/registry.py", "orion/schemas/temporal_self.py",
    "orion/dig/organs.py", "orion/sky_trail/hops.py", "orion/temporal_self/arcs.py", "orion/temporal_self/catchup.py", "orion/temporal_self/now.py",
    "orion/temporal_self/sources.py", "orion/understanding/evidence.py", "services/orion-explorer/app/readers.py",  # the event, and who skips it
    "orion/substrate/integration_measure.py", "orion/substrate/integration_rung.py",                    # the sums; the rung lists it as left out
    "scripts/check_orion_readonly_blind_live.py",
    "orion/blind_registry.py",                                                                           # says its random draws are no experiment
    *(f"services/orion-durable-runs/app/{n}.py" for n in (
        "admission_runtime", "integration_measure_child", "integration_measure_clock", "integration_measure_graph", "integration_measure_store",
        "main", "settings", "temporal_self_sources")),
    # Lists that name it. None hands the number to anything: the instrument board asks whether a row exists, how many and when, never what it says.
    "orion/cognition/verbs/skills.integration.measure.v1.yaml", "orion/sentience_striving_program/instruments.yaml",
    "config/integration/organs.yaml", "config/integration/postgres_table_writers.yaml", "config/rhythm/clocks.yaml",
}


def names_it(root: Path) -> set[str]:
    words = ("integration_measure", "IntegrationMeasure", "integration.measure")
    out = set()
    for top in ("orion", "services", "scripts", "config"):
        for path in (p for ext in ("*.py", "*.yaml", "*.yml") for p in (root / top).rglob(ext)):
            if "tests" not in path.parts and not path.name.startswith("test_") and any(w in path.read_text(encoding="utf-8", errors="replace") for w in words):
                out.add(path.relative_to(root).as_posix())
    return out


def test_nothing_else_reads_the_number(tmp_path):
    assert names_it(REPO) == MAY_NAME_IT
    (tmp_path / "orion/attention").mkdir(parents=True)
    (tmp_path / "orion/attention/weights.py").write_text("w = row['integration_measure']\n")
    (tmp_path / "orion/attention/needs.yaml").write_text("need: {from: integration_measure}\n")
    assert names_it(tmp_path) == {"orion/attention/weights.py", "orion/attention/needs.yaml"}  # and they would be seen
