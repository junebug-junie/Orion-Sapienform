"""scripts/check_lived_block_health.py counting rules (PR #4326 review, Q2 and Q4). No database."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_lived_block_health.py"
_spec = importlib.util.spec_from_file_location("check_lived_block_health", _PATH)
health = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(health)


OWN = {"own_pronouns": "in_prompt"}


def _gist(entry: str, answer: str) -> dict:
    return {"entry_id": entry, "evidence_refs": [f"self_concept_history:{answer}"]}


def test_current_gists_below_five_of_seven_fail() -> None:
    qids = [f"lived.q{i}" for i in range(7)]
    newest = {f"self:lived:{q}": {"entry_id": f"a-{q}"} for q in qids}
    for q in qids[:5]:
        newest[f"self:lived_gist:{q}"] = _gist(f"g-{q}", f"a-{q}")
    ok = health.count_current(qids, newest)
    assert ok["current"] == 5 and ok["pass"]
    newest[f"self:lived:{qids[0]}"] = {"entry_id": "a-newer"}  # a re-answer makes its gist stale
    decayed = health.count_current(qids, newest)
    assert decayed["current"] == 4 and not decayed["pass"]
    assert decayed["not_current"][qids[0]] == "stale" and decayed["not_current"][qids[6]] == "missing"


def test_skew_and_an_unreporting_governor_fail() -> None:
    healthy = health.tally_turns([(7, {**OWN, "block_in_prompt": True, "skew": False}),
                                  (0, {**OWN, "block_in_prompt": False})])
    assert healthy["pass"] and healthy["block_in_prompt"] == 1
    skewed = health.tally_turns([(7, {**OWN, "block_in_prompt": False, "skew": True})])
    assert skewed["skew"] == 1 and not skewed["pass"]
    # A run record without lived_block is an old governor image: fails.
    old_image = health.tally_turns([(7, None, True)])
    assert old_image["unreported"] == 1 and not old_image["pass"]
    assert health.tally_turns([(0, None)])["unreported"] == 0  # nothing sent, nothing to report
    # The gist report failed and the pronoun report did not: still no gist report.
    half = health.tally_turns([(7, OWN, True)])
    assert half["unreported"] == 1 and not half["pass"]


def test_a_prompt_without_orions_own_pronouns_fails() -> None:
    """PR #5260, Orion's review Q4: a lost line must show somewhere other than one log line."""
    base = {"block_in_prompt": True, "skew": False}
    ok = health.tally_turns([(7, {**base, "own_pronouns": "in_prompt"}), (0, {**base, "own_pronouns": "no_identity_block"})])
    assert ok["pass"] and ok["own_pronouns_in_prompt"] == 1 and ok["own_pronouns_missing"] == 0
    lost = health.tally_turns([(7, {**base, "own_pronouns": "missing"})])
    assert lost["own_pronouns_missing"] == 1 and not lost["pass"]
    # A sentence of the right shape that code did not build is not the line.
    other = health.tally_turns([(7, {**base, "own_pronouns": "in_prompt"}), (7, {**base, "own_pronouns": "another_line"})])
    assert other["own_pronouns_another_line"] == 1 and not other["pass"]
    # Nothing false, but nothing proven: no turns, or none with an identity block.
    assert not health.tally_turns([])["pass"]
    blank = health.tally_turns([(0, {**base, "own_pronouns": "no_identity_block"})])
    assert blank["own_pronouns_no_identity_block"] == 1 and not blank["pass"]
    # A record without the field is a governor image from before it: that is not a pass either.
    old_image = health.tally_turns([(7, base)])
    assert old_image["own_pronouns_unreported"] == 1 and not old_image["pass"]


def test_untraced_turns_are_a_join_gap_with_a_tolerance() -> None:
    """PR #4326 Orion round 2, Q2: a turn with no run record at all is not counted as a drop
    (issue #4373). It fails only above MAX_UNTRACED_SHARE."""
    ok = {**OWN, "block_in_prompt": True, "skew": False}
    rows = [(7, ok, True)] * 94 + [(7, None, False)] * 6
    report = health.tally_turns(rows)
    assert report["untraced"] == 6 and report["unreported"] == 0 and report["pass"]
    many = health.tally_turns([(7, ok, True)] * 5 + [(7, None, False)] * 5)
    assert many["untraced_share"] == 0.5 and not many["pass"]


def test_a_pick_switched_off_by_its_own_guard_fails_the_check() -> None:
    """PR #4348 review, Q3 and Q10: the fail-closed states are counted, not only logged."""
    fine = health.tally_pick([("chosen", None), ("not_human_turn", None), ("below_threshold", None)])
    assert fine["pass"] and fine["reasons"]["chosen"] == 1
    for reason in ("center_out_of_band", "center_stale"):
        off = health.tally_pick([("chosen", None), (reason, None)])
        assert off["pick_off"] == 1 and not off["pass"]
    failed = health.tally_pick([("center_warming", "candidate_embed")])
    assert failed["warm_failed"] == 1 and not failed["pass"]


def test_a_missing_lived_reason_fails_the_pick_check() -> None:
    """PR #4348 round 2, Q3: no reason must not read green (old image dropping lived)."""
    missing = health.tally_pick([(None, None)])
    assert missing["missing_reason"] == 1 and missing["reasons"] == {"-": 1} and not missing["pass"]


def test_a_persistent_embed_unavailable_rate_fails_the_pick_check() -> None:
    """PR #4348 round 3, Q2: vector-host down forever must not look like healthy gists-only."""
    # One blip among many scored turns: still green.
    ok = health.tally_pick([("chosen", None)] * 10 + [("embed_unavailable", None)])
    assert ok["embed_unavailable"] == 1 and ok["embed_unavailable_share"] <= 0.15 and ok["pass"]
    # Persistent outage: share above the band.
    dead = health.tally_pick([("embed_unavailable", None)] * 4 + [("below_threshold", None)])
    assert dead["embed_unavailable_share"] == 0.8 and not dead["pass"]


def test_a_citation_whose_row_is_gone_or_changed_fails() -> None:
    """PR #5260 round 3, Q3: the line is baked into the images, so it outlives the row it cites."""
    from orion.person_model.person import load_people, own_words_evidence

    ev = own_words_evidence(load_people())[0]
    row = {"id": ev.source_ref.split(":", 1)[1], "source": "hub_orion", "response": f"So: {ev.quote}",
           "created_at": f"{ev.stated_on.isoformat()}T18:35:39"}
    assert health.citation_report(lambda _sql: [row])["pass"]
    for rows in ([], [{**row, "response": "something else"}]):
        report = health.citation_report(lambda _sql, rows=rows: rows)
        assert not report["pass"] and report["problems"]


def test_definition_tally_fails_on_a_failed_read_and_on_an_empty_window_but_not_on_an_old_one():
    """Issue #5600."""
    # The third turn timed out before a capsule was built: counted, not a failed read.
    healthy = [(True, None, None, True, "proceed", True, False), (True, "old", None, True, "proceed", False, False),
               (False, None, None, False, "stance_timeout", False, False)]
    out = health.tally_definition(healthy)
    assert out["pass"] and out["degraded"] == 0 and out["statuses"] == {"old": 1} and out["with_definition"] == 2
    assert out["no_capsule"] == 1 and out["unexplained"] == 0
    assert out["answered"] == {"turns": 1, "with_definition": 1, "degraded": 0, "unexplained": 0, "not_recorded": 0}
    out = health.tally_definition(healthy + [(False, "read_failed", "unreachable", True, "proceed", True, False),
                                             (True, "cached_after_read_failure", None, True, "proceed", False, False)])
    assert not out["pass"] and out["degraded"] == 2 and out["read_errors"] == {"unreachable": 1, "-": 1}
    assert out["answered"] == {"turns": 2, "with_definition": 1, "degraded": 1, "unexplained": 0, "not_recorded": 0}
    # A capsule with no definition and no status: the lane came back empty and nothing said why.
    out = health.tally_definition(healthy + [(False, None, None, True, "proceed", True, False)])
    assert not out["pass"] and out["unexplained"] == 1 and out["answered"]["unexplained"] == 1
    assert not health.tally_definition([(False, None, None, False, "defer", False, False)])["pass"]
    assert not health.tally_definition([])["pass"]
    # Two capsules in one turn: the first one's status is read, so the other could hide a failed read.
    out = health.tally_definition(healthy + [(True, None, None, 2, "proceed", False, False)])
    assert out["ambiguous"] == 1 and out["unexplained"] == 0 and not out["pass"]


def test_a_turn_that_answered_without_a_capsule_or_lost_its_definition_later_fails():
    """Code review of PR #5692: both read as healthy when only the capsule was asked."""
    fine = (True, None, None, True, "proceed", True, False)
    for no_capsule in ((False, None, None, False, "proceed", False, False), (False, None, None, False, None, True, False)):
        out = health.tally_definition([fine, no_capsule])
        assert out["unexplained"] == 1 and out["no_capsule"] == 1 and not out["pass"]
    # The capsule had the definition, and a service after it dropped the entry.
    out = health.tally_definition([fine, (True, None, None, True, "proceed", True, True)])
    assert out["unexplained"] == 0 and out["answered"]["not_recorded"] == 1 and not out["pass"]
