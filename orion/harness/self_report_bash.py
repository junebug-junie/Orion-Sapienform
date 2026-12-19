"""Bash allow for a self-report turn: one dig line, or the existing psql door.

Kept out of ``reading_receipts.py`` so that receipt module stays under 1,000
lines. The hook imports ``self_report_bash_allowed`` from here.
"""
from __future__ import annotations

from typing import Any

from orion.dig.invocation import command_position, is_direct_dig_argv, shell_tokens
from orion.harness.reading_receipts import (
    argv_end,
    self_model_bash_only,
    unquoted_shell_metachar,
)


def _backslash_outside_quotes(command: str) -> bool:
    """True when ``\\`` sits outside quotes, or a quote never closes.

    A backslash inside a double-quoted dig argument is the argument. One
    outside quotes is a shell escape, and the self-report dig allow refuses it.
    """
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\":
            return True
        if c in "'\"":
            quote = c
            i += 1
            closed = False
            while i < n:
                if quote == '"' and command[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if command[i] == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        i += 1
    return False


def _dollar_expands(command: str) -> bool:
    """True when ``$`` sits where the shell would expand it.

    Inside single quotes ``$`` is literal, so a quoted want may carry one.
    Outside quotes, or inside double quotes, the shell expands it. An
    unclosed quote refuses.
    """
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\":
            i += 2
            if i > n:
                return True
            continue
        if c == "'":
            i += 1
            closed = False
            while i < n:
                if command[i] == "'":
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return True
            continue
        if c == '"':
            i += 1
            closed = False
            while i < n:
                if command[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if command[i] == '"':
                    i += 1
                    closed = True
                    break
                if command[i] == "$":
                    return True
                i += 1
            if not closed:
                return True
            continue
        if c == "$":
            return True
        i += 1
    return False


def dig_bash_only(command: Any) -> bool:
    """Strict Bash allow for a line that is one ``python -P -m orion.dig``.

    Fail closed: a backtick, a ``$`` the shell would expand, a backslash
    outside quotes, or an unquoted ``>`` ``<`` or ``|``. The line must be
    one direct dig argv. ``-P`` is required. A second command, including a
    second dig after ``;``, does not pass: ``result_error_lines`` is for
    the whole Bash call, so a compound line cannot say which dig failed
    (issue #4686). ``&&``, a pipe, ``bash -c``, ``python -c``, a missing
    ``-P``, and an env assignment in front do not pass. A ``$`` outside
    single quotes refuses: the shell would expand it before the dig sees
    argv, including ``$ORION_CURIOSITY_PG_DSN``. A ``$`` inside single
    quotes is literal, so a quoted want may carry one.
    """
    if not isinstance(command, str) or not command.strip():
        return False
    command = command.strip()
    if (
        "`" in command
        or _dollar_expands(command)
        or _backslash_outside_quotes(command)
        or unquoted_shell_metachar(command)
    ):
        return False
    tokens = shell_tokens(command)
    if not tokens or ";" in tokens:
        return False
    if not command_position(tokens, 0):
        return False
    end = argv_end(tokens, 0)
    return end == len(tokens) and is_direct_dig_argv(tokens)


def self_report_bash_allowed(command: Any) -> bool:
    """Bash the self-report hook allows: strict self-model psql, or dig only."""
    return self_model_bash_only(command) or dig_bash_only(command)
