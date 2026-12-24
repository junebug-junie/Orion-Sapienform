"""``is_direct_dig_argv`` is the one plain dig command shape that receipts and the letter chore accept."""
from __future__ import annotations

from orion.dig.invocation import is_direct_dig_argv, shell_tokens


def _argv(command: str) -> list[str]:
    tokens = shell_tokens(command)
    assert tokens is not None
    return tokens


def test_direct_dig_requires_dash_p_and_module() -> None:
    assert is_direct_dig_argv(_argv("python -P -m orion.dig help")) is True
    assert is_direct_dig_argv(_argv("python3 -P -m orion.dig days")) is True
    assert is_direct_dig_argv(_argv("python -m orion.dig help")) is False
    assert is_direct_dig_argv(_argv("python -Pm orion.dig help")) is False
    assert is_direct_dig_argv(_argv("python -c 'import os'")) is False
