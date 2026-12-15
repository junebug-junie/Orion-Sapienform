from __future__ import annotations


import pytest

from orion.fcc import github_repo_context
from orion.fcc.github_repo_context import (
    parse_github_remote_url,
    resolve_github_repo_coordinate,
)


def test_parse_github_remote_url_ssh() -> None:
    assert parse_github_remote_url("git@github.com:junebug-junie/Orion-Sapienform.git") == (
        "junebug-junie",
        "Orion-Sapienform",
    )


def test_parse_github_remote_url_https() -> None:
    assert parse_github_remote_url("https://github.com/acme/widgets.git") == ("acme", "widgets")


def test_resolve_github_repo_coordinate_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_GITHUB_OWNER", "env-owner")
    monkeypatch.setenv("ORION_GITHUB_REPO", "env-repo")
    assert resolve_github_repo_coordinate(workspace="/tmp") == ("env-owner", "env-repo")


def test_github_mcp_briefs_are_gone() -> None:
    # Spec 2026-12-03 A1: no GitHub MCP server, so no brief may tell a turn it exists.
    for name in ("github_mcp_brief_lines", "github_mcp_repo_brief_line", "append_github_mcp_harness_brief"):
        assert not hasattr(github_repo_context, name)
