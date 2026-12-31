"""dig_invocations (issue #4506): every dig a line runs; first entry == dig_invocation."""
# Example text: the pet names in this file are made up.
import pytest

from orion.dig.invocation import dig_invocation, dig_invocations, shell_tokens
from orion.harness.reading_receipts import _self_model_bash_queries

LINES = [
    "python -P -m orion.dig know ruperto",
    "cd /x && python3 -P -m orion.dig look office 2>&1 | head",
    "python -P -m orion.dig a; python -P -m orion.dig b",
    "bash -lc 'python -P -m orion.dig a && python -P -m orion.dig b'",
    "printf 'python -P -m orion.dig x'; python -P -m orion.dig y",
    "echo python -m orion.dig x",
    "cat <<'EOF'\npython -P -m orion.dig hidden\nEOF\npython -P -m orion.dig real",
    "for p in a b; do python -P -m orion.dig know \"$p\"; done",
    "",
]


@pytest.mark.parametrize("line", LINES)
def test_first_entry_matches_dig_invocation(line):
    found = dig_invocations(line)
    assert (found[0][1] if found else None) == dig_invocation(line)


def test_two_digs_in_order():
    assert [d for _, d in dig_invocations("python -P -m orion.dig a; python -P -m orion.dig b")] == [
        "python -P -m orion.dig a", "python -P -m orion.dig b",
    ]


def test_bash_c_digs_report_the_bash_word_index():
    line = "true; bash -lc 'python -P -m orion.dig a; python -P -m orion.dig b'"
    tokens = shell_tokens(line)
    found = dig_invocations(line)
    assert [i for i, _ in found] == [tokens.index("bash")] * 2


def test_heredoc_dig_is_not_counted():
    line = "cat <<'EOF'\npython -P -m orion.dig hidden\nEOF\npython -P -m orion.dig real"
    assert [d for _, d in dig_invocations(line)] == ["python -P -m orion.dig real"]


def test_dig_and_psql_indexes_share_one_token_list():
    line = 'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"; python -P -m orion.dig know a'
    tokens = shell_tokens(line)
    (dig_pos, _), = dig_invocations(line)
    (psql_pos, _), = _self_model_bash_queries(line)
    assert tokens[dig_pos] == "python" and tokens[psql_pos] == "psql"
    assert psql_pos < dig_pos
