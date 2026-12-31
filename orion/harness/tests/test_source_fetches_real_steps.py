"""Issue #4506 / PR #4665 Orion r1: replay real stored step shapes.

Fixture rows are cockpit_turn_sighting ``raw->'step'`` values (stage
motor_hop). Two are real turns; one is derived from a real step's shape.
"""
# Example text: the pet names in this file are made up.
import json
from pathlib import Path

from orion.harness.reading_receipts import ReadingReceiptTracker

FIXTURE = Path(__file__).parent / "fixtures" / "source_fetches_real_steps_4506.jsonl"


def _case(name):
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["case"] == name:
            tracker.observe(row["step"])
    return tracker.source_fetches()


def test_real_multi_psql_bash_yields_one_row_per_psql_site():
    rows = _case("multi_psql_809d4803")
    assert [(r.kind, r.tool_use_id, r.invocation_index) for r in rows] == [
        ("self_model", "call_a513828021fd48fdb6750ad0", i) for i in range(4)
    ]
    tables = ["curiosity_finding_register", "curiosity_finding_register", "grammar_acts",
              "personality_disposition"]
    for row, table in zip(rows, tables):
        assert row.url.startswith("psql '$ORION_CURIOSITY_PG_DSN' -Atc")
        assert table in row.url
        assert row.content_chars == 0
    # Multi-line SQL keeps its newlines as spaces, no inserted ';' (issue #4663).
    assert all(" ;" not in r.url for r in rows)


def test_real_failed_site_still_mints_when_the_bash_call_exits_zero():
    """The 4th psql hit 'permission denied' but `| head` exited 0: a row means
    the site ran in a non-error Bash call, not that the command succeeded."""
    rows = _case("multi_psql_809d4803")
    assert "personality_disposition" in rows[3].url


def test_real_failed_site_is_counted_in_result_error_lines():
    """PR #4665 Orion r3: the permission-denied psql leaves a coarse mark.
    Every row of the call carries the call's error-line count (1)."""
    rows = _case("multi_psql_809d4803")
    assert [r.result_error_lines for r in rows] == [1, 1, 1, 1]
    dumped = rows[0].model_dump()
    assert dumped["result_error_lines"] == 1


def test_clean_dig_call_has_zero_error_lines_and_argparse_usage_is_not_matched():
    """0 is not proof of success: argparse 'usage: ... error:' is not error
    framing to looks_like_error_text (documented limit until issue #4686)."""
    assert [r.result_error_lines for r in _case("dig_plus_quoted_dig_d464da09")] == [0]
    assert [r.result_error_lines for r in _case("derived_mixed_fail_ok")] == [0, 0]


def test_real_dig_with_quoted_dig_text_in_echo_is_one_row():
    rows = _case("dig_plus_quoted_dig_d464da09")
    assert [(r.kind, r.url) for r in rows] == [
        ("dig", "python -P -m orion.dig know 'prediction error temperature surprise'"),
    ]


def test_derived_mixed_line_first_dig_fails_second_succeeds_two_identities():
    rows = _case("derived_mixed_fail_ok")
    assert [(r.url, r.invocation_index) for r in rows] == [
        ("python -P -m orion.dig know-typo ruperto", 0),
        ("python -P -m orion.dig know ruperto", 1),
    ]
    assert {r.tool_use_id for r in rows} == {"call_derived_mixed_fail_ok"}
