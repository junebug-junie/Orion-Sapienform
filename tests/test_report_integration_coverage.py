"""The live coverage report's pure half (scripts/report_integration_coverage.py build_report / render)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("report_integration_coverage", REPO / "scripts/report_integration_coverage.py")
rep_mod = importlib.util.module_from_spec(_spec)
sys.modules["report_integration_coverage"] = rep_mod
_spec.loader.exec_module(rep_mod)

from orion.integration.organs import load_organs  # noqa: E402

HI = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
LO = HI - timedelta(hours=24)


def test_a_cite_by_another_organ_closes_one_by_its_own_organ_does_not():
    rep = rep_mod.build_report(
        kind_counts={"reading_turn": 4, "gpu_wait": 2, "immune_finding": 1},
        uses=[("reading_turn:a", "reading_turn", "prime"), ("gpu_wait:b", "gpu_wait", "body")],
        cites_made={"prime": 1, "body": 1}, reads={"prime": (3, 2)}, lo=LO, hi=HI, registry=load_organs(),
        missing_tables=[])
    by = {o["organ"]: o for o in rep["organs"]}
    assert by["reading"]["closed"] and by["reading"]["cites_received"] == 1
    assert not by["body"]["closed"] and by["body"]["cites_received"] == 0
    assert by["prime"]["now_reads"] == 3 and by["prime"]["reads_no_cite"] == 2 and by["prime"]["cites_made"] == 1
    assert rep["closed_organs"] == ["reading"] and rep["used_by_other"] == 1 and rep["experiences"] == 6
    assert rep["unregistered_kinds"] == {"immune_finding": 1}
    text = rep_mod.render(rep)
    assert "experience use rate: 1 / 6 = 16.67% (cited by another organ within 24 h). " \
           "Cited at least once: 1 of" in text
    assert ("this window has 6 registered rows, under 10, so the cut of "
            "1 in 10 of this window's registered rows is not applied.") in text
    assert "flood," not in text and "withheld" not in text
    assert "Read at 2026-11-15T12:00:00+00:00." in text
    assert "unregistered kinds (no organ claims them): {'immune_finding': 1}" in text


def test_missing_tables_are_named_and_read_as_zero():
    rep = rep_mod.build_report(kind_counts={"reading_turn": 2}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                               registry=load_organs(), missing_tables=["experience_shown", "experience_use"])
    assert rep["experience_use_rate"] == 0.0 and rep["closed_count"] == 0
    assert "missing tables (migration manual_migration_experience_now_v1.sql not applied): experience_shown, " \
           "experience_use" in rep_mod.render(rep)


def test_reads_split_closed_with_no_cite_from_never_closed():
    """#3498: "read and cited nothing" (closed, no use) is not "never closed" (the model never saw the read)."""
    rep = rep_mod.build_report(kind_counts={"reading_turn": 2}, uses=[], cites_made={},
                               reads={"reverie": (5, 2, 3)}, lo=LO, hi=HI, registry=load_organs(), missing_tables=[])
    by = {o["organ"]: o for o in rep["organs"]}
    assert (by["reverie"]["now_reads"], by["reverie"]["reads_no_cite"], by["reverie"]["reads_unclosed"]) == (5, 2, 3)
    assert by["prime"]["reads_unclosed"] == 0
    line = next(ln for ln in rep_mod.render(rep).splitlines() if ln.startswith("reverie"))
    assert line.split()[1:5] == ["0", "5", "2", "3"]
    assert "unclosed" in rep_mod.render(rep).splitlines()[1]


def test_code_written_seed_cites_get_their_own_line_never_the_cites_column():
    rep = rep_mod.build_report(kind_counts={"reading_turn": 2}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                               registry=load_organs(), missing_tables=[], via_seed={"reverie": (4, 3, 2)})
    text = rep_mod.render(rep)
    assert ("via seed (code-written, not in the rate or the cites column): "
            "reverie 4 cites of 2 experiences in 3 runs") in text
    assert rep["via_seed"] == {"reverie": [4, 3, 2]}


def test_via_arc_is_its_own_line_so_one_arc_cite_reads_as_one_decision():
    """Integration patch 7d / #4242: chat's arc-expanded uses count uses, decisions, arcs, and experiences."""
    rep = rep_mod.build_report(kind_counts={"reading_turn": 2}, uses=[], cites_made={"chat": 12}, reads={},
                               lo=LO, hi=HI, registry=load_organs(), missing_tables=[],
                               via_arc={"chat": (12, 1, 2, 5)},
                               arc_reads={"chat": (40, 39, 1)}, stance=[("chat", False, True, 37), ("chat", True, True, 3), ("chat", False, False, 5)])
    assert rep["via_arc"] == [{"organ": "chat", "uses": 12, "decisions": 1, "arcs": 2, "experiences": 5,
                               "arc_reads": 40, "arc_reads_no_use": 39, "arc_reads_capped": 1}]
    text = rep_mod.render(rep)
    assert ("via arc (code-written, not in the rate or the cites column): "
            "chat 12 uses of 5 experiences from 1 decisions citing 2 arcs") in text
    assert "40 arc reads, 39 with no use, 1 reached the 12-use cap (not now reads)" in text
    assert "not that the reply used each experience" in text
    assert "stance: 45 decisions shown arcs (3 cited one); 40 arc reads stored" in text
    assert "BROKEN" not in text
    by = {o["organ"]: o for o in rep["organs"]}
    assert by["chat"]["now_reads"] == 0  # chat does not read the now
    plain = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                                 registry=load_organs(), missing_tables=[])
    assert plain["via_arc"] == [] and "via arc" not in rep_mod.render(plain)


def test_via_arc_sql_counts_only_arc_cites():
    from orion.integration.coverage import ARC_READS_SQL, NOW_READS_SQL, VIA_ARC_SQL, VIA_SEED_SQL

    assert "position('|arc:' IN citing_ref) > 0" in VIA_ARC_SQL
    assert "count(DISTINCT event_id) AS experiences" in VIA_ARC_SQL
    assert "count(DISTINCT u.event_id) AS experiences" in VIA_SEED_SQL
    # the chat stance's arc reads are not now reads (they run against real Postgres in
    # services/orion-durable-runs/tests/test_arc_use_postgres.py)
    assert "COALESCE(s.reader_run_ref, '') NOT LIKE 'thought_decision:%%'" in NOW_READS_SQL
    assert "COALESCE(s.reader_run_ref, '') LIKE 'thought_decision:%%'" in ARC_READS_SQL


def test_decisions_that_saw_arcs_with_nothing_stored_read_as_broken_not_quiet():
    """Orion's review q9: a failing post (durable-runs not deployed, 404s) must not look like a quiet week."""
    broken = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                                  registry=load_organs(), missing_tables=[], stance=[("chat", True, False, 9), ("reading", False, False, 111)])
    assert "stance: 120 decisions shown arcs (9 cited one); 0 arc reads stored -- BROKEN?" in rep_mod.render(broken)
    quiet = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                                 registry=load_organs(), missing_tables=[], stance=[])
    assert "BROKEN" not in rep_mod.render(quiet)
    # shown only arcs with no experience behind them, none cited: nothing to store, not broken
    empty = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                                 registry=load_organs(), missing_tables=[], stance=[("reading", False, False, 80)])
    assert "BROKEN" not in rep_mod.render(empty)
    unreadable = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI,
                                      registry=load_organs(), missing_tables=[], stance=None)
    assert "stance:" not in rep_mod.render(unreadable)


def test_stance_line_splits_by_organ_lists_refusals_and_flags_a_silent_organ():
    """Orion round 2 of #4097: a whole organ silently missing, or a label the map does not know, must show."""
    rows = [("chat", True, True, 4), ("world_pulse_read_stage2", True, False, 3), ("world_pulse_read", False, False, 50),
            (None, True, False, 2), ("brand_new_turn", True, False, 1), ("curiosity_self_sense_eval", False, True, 6)]
    rep = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI, registry=load_organs(),
                               missing_tables=[], arc_reads={"chat": (4, 0, 0), "metacognition": (6, 6, 0)}, stance=rows)
    sc = rep["stance_cue"]
    assert sc["organs"]["reading"] == {"decisions": 53, "citing": 3, "stored": 0, "citing_stored": 0}
    assert sc["organs"]["metacognition"]["stored"] == 6
    assert sc["missing_organs"] == ["reading"]
    assert sc["refused_no_label"] == {"decisions": 2, "citing": 2} and sc["refused_unmapped"] == {"brand_new_turn": 1}
    text = rep_mod.render(rep)
    assert "  stance reading: 53 decisions shown arcs, 3 cited, 0 arc reads stored" in text
    assert "MISSING? citing decisions stored nothing for: reading" in text
    assert "refused by the route: 2 with no turn label (2 cited); unmapped labels" in text and "brand_new_turn" in text


def test_an_empty_read_counts_only_as_empty():
    """#4191: a now read that showed nothing has nothing to cite: neither "cited nothing" nor "never closed"."""
    from orion.integration.coverage import NOW_READS_SQL

    assert "COALESCE(cardinality(s.event_ids), 0) = 0) AS reads_empty" in NOW_READS_SQL
    assert NOW_READS_SQL.count("COALESCE(cardinality(s.event_ids), 0) > 0") == 2  # no-cite and unclosed both skip it
    rep = rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={"dream": (3, 1, 0, 2)}, lo=LO, hi=HI,
                               registry=load_organs(), missing_tables=[])
    by = {o["organ"]: o for o in rep["organs"]}
    assert (by["dream"]["reads_no_cite"], by["dream"]["reads_unclosed"], by["dream"]["reads_empty"]) == (1, 0, 2)
    line = next(ln for ln in rep_mod.render(rep).splitlines() if ln.startswith("dream"))
    assert line.split()[1:6] == ["0", "3", "1", "0", "2"]


# --- who uses whose work (epic #5159) ---------------------------------------------------------------------------------


def _who(rows):
    return rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI, registry=load_organs(),
                                missing_tables=[], who_uses=rows)


def test_who_uses_table_always_prints_used_beside_offered_and_no_rate_under_200():
    rep = _who([("inquiry", "prime", "reading_turn", 150, 2), ("inquiry", "prime", "curiosity_run", 50, 3),
                ("imagining", "prime", "dream_cycle", 199, 60)])
    pair = {(p["made_by"], p["offered_to"]): p for p in rep["who_uses"]["pairs"]}
    whole, short = pair["inquiry", "prime"], pair["imagining", "prime"]
    assert (whole["offered"], whole["used"], whole["rate"], whole["too_few"]) == (200, 5, 0.025, False)
    assert (short["offered"], short["used"], short["rate"], short["too_few"]) == (199, 60, None, True)
    text = rep_mod.render(rep)
    assert "5 of 200 (2.5%)" in text and "60 of 199 (too few)" in text
    assert "reading_turn" not in text
    split = rep_mod.render(rep, by_kind=True)
    assert "  reading_turn          2 of 150 (too few)" in split and "  curiosity_run         3 of 50 (too few)" in split


def test_who_uses_table_lists_every_camera_kind_even_when_never_offered_and_leaves_out_a_part_with_itself():
    rep = _who([("seeing", "prime", "vision_percept", 700, 1)])
    pairs = rep["who_uses"]["pairs"]
    assert len(pairs) == 9 and all(p["made_by"] != p["offered_to"] for p in pairs)
    assert not any(p["offered_to"] == "seeing" for p in pairs)  # the cameras are shown nothing
    seen = next(p for p in pairs if (p["made_by"], p["offered_to"]) == ("seeing", "prime"))
    assert {k: c["offered"] for k, c in seen["kinds"].items()} == {
        "vision_percept": 700, "presence_transition": 0, "street_event": 0, "office_session": 0, "camera_answer": 0}


def test_what_prime_asked_a_camera_for_never_moves_the_old_number():
    rows = [("seeing", "prime", "vision_percept", 788, 2)]
    asked = [("seeing", "prime", "camera_answer", 300, 150)]
    for text in (rep_mod.render(_who(rows)), rep_mod.render(_who(rows + asked)), rep_mod.render(_who(rows + asked), by_kind=True)):
        assert "  nobody asked for      2 of 788 (0.3%)" in text
    assert "  camera_answer         150 of 300 (50.0%)" in text and "vision_percept" not in rep_mod.render(_who(rows + asked))


def test_an_answer_prime_asked_for_and_was_never_shown_is_said():
    def text(asked):
        return rep_mod.render(rep_mod.build_report(kind_counts={}, uses=[], cites_made={}, reads={}, lo=LO, hi=HI, registry=load_organs(),
                                                   missing_tables=[], who_uses=[], asked_for=asked))
    assert "camera_answer, asked for by prime: 12 stored, 3 of them not offered to prime so far" in text({"camera_answer": (12, 3)})
    assert "camera_answer, asked for by prime: 0 stored, 0 of them" in text({}) and "asked for by" not in text(None)


def test_who_uses_table_is_left_out_when_the_tables_are_missing():
    rep = _who(None)
    assert rep["who_uses"] is None and "who uses whose work" not in rep_mod.render(rep)


def test_part_membership_is_the_published_one_and_every_member_is_registered():
    """The published counts used the lists in used_by_part.sql. If PARTS moves, later counts are not comparable: say so
    where they are printed, then change this test. ``camera_answer`` came later (2026-12-25, Prime can look). No row of it is
    older than its switch, so the published window counts the same with it as without."""
    import re

    from orion.integration.coverage import PARTS

    sql = (REPO / "docs/superpowers/evidence/2026-12-24-integration-pairs-probe/used_by_part.sql").read_text()
    sql = "\n".join(ln for ln in sql.splitlines() if not ln.startswith("--")).split(";")[0]
    published: dict[str, dict[str, set[str]]] = {}
    for column, one, many, part in re.findall(
            r"WHEN (\S+) (?:= '(\w+)'|IN \(([^)]*)\))\s+THEN '(\w+)'", sql):
        member = "readers" if column == "s.reader_organ" else "kinds"
        names = {one} if one else {n.strip().strip("'") for n in many.split(",")}
        published.setdefault(part, {"readers": set(), "kinds": set()})[member] |= names
    assert "camera_answer" not in sql
    published["seeing"]["kinds"].add("camera_answer")
    assert published == {p: {m: set(v) for m, v in d.items()} for p, d in PARTS.items()}
    registry = load_organs()
    known = {k for organ in registry.organs for k in registry.kinds_of(organ)}
    assert {k for p in PARTS.values() for k in p["kinds"]} <= known
    # prime_catchup is a reader key of Prime's, not an organ
    assert {r for p in PARTS.values() for r in p["readers"]} - {"prime_catchup"} <= set(registry.organs)


def test_fixed_window_needs_a_time_zone_and_an_order(monkeypatch, capsys):
    import pytest

    seen = {}
    monkeypatch.setattr(rep_mod, "read_live", lambda dsn, hours, now=None: seen.update(hours=hours, now=now) or _who([]))
    assert rep_mod.main(["--dsn", "x", "--since", "2026-11-27T00:00:00+00:00", "--until", "2026-11-28T12:00:00Z"]) == 0
    assert seen == {"hours": 36.0, "now": datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)}
    assert "who uses whose work" in capsys.readouterr().out
    for bad in (["--since", "2026-11-27"], ["--since", "2026-11-28T00:00:00Z", "--until", "2026-11-27T00:00:00Z"]):
        with pytest.raises(SystemExit):
            rep_mod.main(["--dsn", "x", *bad])
