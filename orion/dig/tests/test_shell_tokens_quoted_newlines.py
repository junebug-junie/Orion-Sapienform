"""Issue #4663: a newline inside quotes is part of the word, not a command end."""
from orion.dig.invocation import dig_invocations, shell_tokens
from orion.harness.reading_receipts import _self_model_bash_queries, self_model_bash_only

DSN = '"$ORION_CURIOSITY_PG_DSN"'


def test_quoted_newline_stays_in_the_token():
    tokens = shell_tokens('psql ' + DSN + ' -Atc "SELECT 1\nFROM pg_class LIMIT 1"')
    assert tokens[-1] == "SELECT 1\nFROM pg_class LIMIT 1"


def test_single_quoted_newline_stays_in_the_token():
    assert shell_tokens("echo 'a\nb'") == ["echo", "a\nb"]


def test_unquoted_newline_still_ends_a_command():
    assert shell_tokens("echo a\necho b") == ["echo", "a", ";", "echo", "b"]


def test_hook_allows_multi_line_single_select():
    assert self_model_bash_only('psql ' + DSN + ' -Atc "SELECT 1\nFROM pg_class\nLIMIT 1"')


def test_hook_still_refuses_second_statement_across_lines():
    assert not self_model_bash_only('psql ' + DSN + ' -Atc "SELECT 1;\nDELETE FROM x"')
    assert not self_model_bash_only('psql ' + DSN + ' -Atc "SELECT 1;\nSELECT 2"')


def test_hook_still_refuses_a_second_command_on_the_next_line():
    assert not self_model_bash_only('psql ' + DSN + ' -Atc "SELECT 1"\nrm -rf /tmp/x')


def test_hook_allows_two_psql_lines():
    assert self_model_bash_only('psql ' + DSN + ' -Atc "SELECT 1"\npsql ' + DSN + ' -Atc "SELECT 2"')


def test_query_identity_has_no_inserted_semicolon():
    ((_, identity),) = _self_model_bash_queries('psql ' + DSN + ' -Atc "SELECT 1\nFROM pg_class"')
    assert identity == "psql '$ORION_CURIOSITY_PG_DSN' -Atc 'SELECT 1 FROM pg_class'"


def test_dig_words_on_a_quoted_second_line_still_do_not_count():
    line = "printf 'note:\npython -P -m orion.dig know x\n'; python -P -m orion.dig look y"
    assert [d for _, d in dig_invocations(line)] == ["python -P -m orion.dig look y"]


def test_comment_with_an_apostrophe_does_not_open_a_quote():
    line = "# don't run this\npython -P -m orion.dig know a"
    assert [d for _, d in dig_invocations(line)] == ["python -P -m orion.dig know a"]
