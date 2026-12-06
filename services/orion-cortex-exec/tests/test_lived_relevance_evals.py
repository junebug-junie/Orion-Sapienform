"""Fast checks for the lived relevance eval scripts (spec checks 13-15). No network, no database."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parent.parent / "evals"


def _load(name: str):
    if str(EVALS) not in sys.path:
        sys.path.insert(0, str(EVALS))
    spec = importlib.util.spec_from_file_location(name, EVALS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("run_lived_relevance_eval")
replay = _load("run_lived_block_replay_eval")
budget = _load("run_lived_budget_check")


def test_committed_fixtures_have_the_right_shape_and_avoiding_probes_share_no_word() -> None:
    assert ev.check_fixtures(ev.load_fixtures(), ev.pinned_questions()) == []


def test_fixture_check_catches_a_shared_word() -> None:
    fx = ev.load_fixtures()
    fx["related_avoiding"]["lived.care"][0] = "What do you care about?"
    errors = ev.check_fixtures(fx, ev.pinned_questions())
    assert any("lived.care" in e and "care" in e for e in errors)


def test_sign_test_p() -> None:
    assert replay.sign_test_p([1.0] * 4) == pytest.approx(1 / 16)  # 4 picked turns can never reach p < 0.05
    assert replay.sign_test_p([1.0] * 5) == pytest.approx(1 / 32)
    assert replay.sign_test_p([]) == 1.0
    assert replay.summarize([0.1] * 6, [0.9], [0.92])["use_pass"] is True
    assert replay.summarize([0.1, -0.1, 0.1, -0.1], [], [])["use_pass"] is False


def test_replay_arms_strip_old_lines_and_insert_before_the_authored_bullets() -> None:
    prompt = "\n".join([
        "SYSTEM", "WHO YOU ARE",
        "- In my own words (lived / alive, v11, 2026-11-29): old long line",
        "- In my own words, written during my own self-inquiry (v118): self-definition",
        "How I came to be, in my own words (page:origin v3):", "origin text",
        "- Orion is an ongoing presence.", "RELATIONSHIP", "rel",
    ])
    stripped, n = replay.strip_old_lived_lines(prompt)
    assert n == 1 and "lived / alive" not in stripped
    out, found = replay.insert_lived_block(stripped, ["LIVED BLOCK", "- alive: gist"])
    lines = out.split("\n")
    assert found and lines.index("LIVED BLOCK") == lines.index("- Orion is an ongoing presence.") - 2
    assert lines.index("LIVED BLOCK") > lines.index("origin text")
    assert replay.insert_lived_block("no anchor here", ["X"]) == ("no anchor here", False)


def test_replay_request_validates_against_the_cortex_contract() -> None:
    req = replay.build_request("prompt", "hi", corr="c1")
    assert req.verb == replay.REPLY_VERB and req.recall.enabled is False
    assert [m.role for m in req.context.messages] == ["system", "user"]


def test_worst_case_block_fits_3000() -> None:
    """Includes the near-tie header + margin (Orion PR #4348 round 3, Q4)."""
    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_FULL_NEAR_TIE_HEADER

    n = budget.worst_case_block_chars()
    assert n <= budget.BLOCK_MAX
    # The fixture must exercise the longer header, not the clear-pick one.
    from orion.substrate.relational.adapters.self_definition_ctx import lived_gist_lines

    gists = [{"question_id": q, "gist": ("x" * 199) + ".", "written_at": "2026-12-03T00:00:00+00:00"}
             for q in budget.QIDS]
    full = {"question_id": "lived.becoming", "text": "y" * 1200, "written_at": "2026-12-03T00:00:00+00:00",
            "margin": 0.01, "full_cut": False}
    assert lived_gist_lines(gists, full)[-2].startswith(LIVED_FULL_NEAR_TIE_HEADER)
    assert n == len("\n".join(lived_gist_lines(gists, full))) + 1


def test_model_windows_use_the_smallest_per_slot_window() -> None:
    profiles = {
        "a": {"llamacpp": {"model": "m1.gguf", "ctx_size": 262144, "n_parallel": 4}},
        "b": {"strata": {"model_id": "m1", "ctx_size": 131072}},
        "c": {"llamacpp": {"model": "other.gguf", "ctx_size": 1000}},
    }
    assert budget.model_windows_chars({"m1"}, profiles) == {"m1": 65536 * 4}
    per = budget.tally([("m1", 200_000), (None, 10), ("m1", 100)], {"m1": 262144}, 3000)
    assert per["m1"]["over_80pct"] == 0 and per["m1"]["rows"] == 2
    assert per["no trace row"]["window_chars"] == 262144
    assert budget.tally([("m1", 208_000)], {"m1": 262144}, 3000)["m1"]["over_80pct"] == 1


def test_fire_rates_report_a_disjoint_forward_window_and_gate_on_it() -> None:
    """Orion's review of PR #4348, Q2: the newer half is scored against a center built from the
    older half only, and that number gates the eval with the in-sample one."""
    cand = [[1.0, 0.0, 0.0, 0.0]]
    hit, miss = [0.9, 0.1, 0.0, 0.4], [0.0, 0.0, 1.0, 0.0]
    newer = [hit] * 3 + [miss] * 297
    older = [miss] * 300
    mean = ev.mean_vector(newer + older)
    out = ev.fire_rates(newer + older, cand, mean, 0.3)
    assert out["n_newer"] == 300 and out["n_older"] == 300
    assert "oos_forward_older_center_newer_msgs" in out and "oos_backward_newer_center_older_msgs" in out
    assert out["pass"] == (ev.in_band(out["in_sample_all"]) and ev.in_band(out["oos_forward_older_center_newer_msgs"]))
    no_older = ev.fire_rates(newer, cand, ev.mean_vector(newer), 0.3)
    assert no_older["pass"] is False  # no disjoint window: the eval cannot pass


def test_margin_report_counts_turns_that_survive_each_margin() -> None:
    fired = [{"best": "lived.care", "score": 0.41, "margin": 0.12},
             {"best": "lived.alive", "score": 0.33, "margin": 0.03},
             {"best": "lived.becoming", "score": 0.31, "margin": 0.01}]
    out = replay.margin_report(fired)
    assert out["survive_min_margin"] == {"0.02": 2, "0.05": 1, "0.1": 1}
    assert out["turns"][0]["best"] == "lived.care" and out["margin_p50"] == 0.03
