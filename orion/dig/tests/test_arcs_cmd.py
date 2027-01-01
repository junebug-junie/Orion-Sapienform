"""`dig arcs`: read the stored daily work-in-play page. Read-only."""
from __future__ import annotations

import json

import pytest

from orion.dev_arcs.group import denver_today
from orion.dig.arcs import ArcsError, cmd_arcs

PAGE = {
    "day_id": "2026-12-25",
    "written_at": "2026-12-25T13:00:00Z",
    "payload": {
        "day": "2026-12-25",
        "main_arcs": [
            {"spec": "docs/superpowers/specs/a.md", "status": "open",
             "left": ["open PR #2"], "session_running": False},
        ],
        "arcs": [],
        "no_spec": {"prs": [], "sessions": []},
        "unmatched_sessions": [],
        "cuts": [],
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
    },
    "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
}

GRANT = "scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql"


class Fake:
    def __init__(self, row):
        self.row = row
        self.sql = []

    def run(self, sql, _opts):
        assert "\\" not in sql
        self.sql.append(sql)
        if self.row is None:
            return "", 0
        return json.dumps(self.row), 0


def test_prints_main_arcs_and_no_page():
    lines, full = cmd_arcs([], Fake({
        "day_id": "2026-12-25",
        "written_at": "2026-12-25T13:00:00Z",
        "payload": {"day": "2026-12-25", "main_arcs": [
            {"spec": "docs/superpowers/specs/a.md", "status": "open",
             "left": ["open PR #2"], "session_running": False}],
            "arcs": [], "no_spec": {"prs": [], "sessions": []},
            "unmatched_sessions": [], "cuts": [],
            "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}}},
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
    }))
    assert any("a.md" in ln and "open" in ln for ln in lines)
    assert full["payload"]["main_arcs"][0]["spec"].endswith("a.md")
    lines, full = cmd_arcs([], Fake(None))
    assert lines[0] == "no work-in-play page yet"


def _row_for(day):
    row = json.loads(json.dumps(PAGE))
    row["day_id"] = row["payload"]["day"] = day
    return row


def test_unseen_switch_is_said_never_read_as_nothing_in_play(monkeypatch):
    monkeypatch.delenv("HUB_ARCS_ROUNDUP_ENABLED", raising=False)
    lines, _ = cmd_arcs([], Fake(None))
    assert "does not mean nothing is in play" in lines[1]
    lines, _ = cmd_arcs([], Fake(_row_for("2026-01-02")))
    assert "STALE" in lines[0]
    assert "cannot see which" in lines[1]
    lines, _ = cmd_arcs([], Fake(_row_for(denver_today())))
    assert "STALE" not in lines[0]
    assert not any("cannot see" in ln for ln in lines)


def test_seen_switch_off_says_the_write_is_off(monkeypatch):
    monkeypatch.setenv("HUB_ARCS_ROUNDUP_ENABLED", "false")
    assert cmd_arcs([], Fake(None))[0] == ["daily write is off"]
    lines, _ = cmd_arcs([], Fake(_row_for("2026-01-02")))
    assert lines[0] == "daily write is off"
    assert not any("cannot see" in ln for ln in lines)


def test_a_past_day_is_a_past_day_not_stale(monkeypatch):
    monkeypatch.delenv("HUB_ARCS_ROUNDUP_ENABLED", raising=False)
    lines, _ = cmd_arcs(["2026-01-02"], Fake(_row_for("2026-01-02")))
    assert "a past day" in lines[0]
    assert not any("STALE" in ln or "cannot see" in ln for ln in lines)
    lines, _ = cmd_arcs(["2026-01-02"], Fake(None))
    assert lines == ["no work-in-play page stored for 2026-01-02"]
    # Today asked for by date reads as the newest page does.
    lines, _ = cmd_arcs([denver_today()], Fake(None))
    assert "does not mean nothing is in play" in lines[1]


def test_read_failure_is_could_not_look():
    class Boom:
        def run(self, sql, _opts):
            return "permission denied for table orion_dev_arc_roundup", 1
    try:
        cmd_arcs([], Boom())
        assert False, "should raise"
    except ArcsError as exc:
        assert "could not look" in str(exc).lower() or "permission denied" in str(exc)
        assert GRANT in str(exc)


def test_help_lists_arcs():
    from orion.dig.__main__ import HELP
    assert "arcs" in HELP
    assert "arcs [<day>]" in HELP


def test_prints_universe_snapshot_age_when_the_read_succeeded():
    row = json.loads(json.dumps(PAGE))
    universe = {
        "status": "ok",
        "snapshot_built_at": "2026-12-25T14:50:00+00:00",
        "snapshot_age_seconds": 600,
    }
    row["payload"]["sources"] = {"github": {"status": "ok"}, "universe": universe}
    row["sources"] = row["payload"]["sources"]
    lines, _full = cmd_arcs([], Fake(row))
    text = "\n".join(lines)
    assert "universe snapshot 2026-12-25T14:50:00+00:00" in text
    assert " s old" in text
    assert "600 s old" not in text


def test_unread_github_hides_pr_status():
    row = json.loads(json.dumps(PAGE))
    unread = {"github": {"status": "UNREAD", "reason": "github down"},
              "universe": {"status": "ok"}}
    row["payload"]["sources"] = unread
    row["sources"] = unread
    lines, _full = cmd_arcs([], Fake(row))
    text = "\n".join(lines)
    assert "PRs UNREAD" in text
    assert "github UNREAD" in text
    assert not any("a.md" in ln and "open" in ln for ln in lines)


def test_day_must_be_yyyy_mm_dd_before_sql():
    fake = Fake(PAGE)
    with pytest.raises(ArcsError, match="YYYY-MM-DD"):
        cmd_arcs(["2026/12/25"], fake)
    assert fake.sql == []
    with pytest.raises(ArcsError, match="YYYY-MM-DD"):
        cmd_arcs(["yesterday"], fake)
    assert fake.sql == []


def test_day_sql_uses_a_date_literal():
    fake = Fake(PAGE)
    cmd_arcs(["2026-12-25"], fake)
    assert fake.sql
    assert "DATE '2026-12-25'" in fake.sql[0]
    assert "$1" not in fake.sql[0]
    assert "\\" not in fake.sql[0]


def test_newest_sql_orders_by_day():
    fake = Fake(PAGE)
    cmd_arcs([], fake)
    assert "ORDER BY day_id DESC LIMIT 1" in fake.sql[0]
    assert "$1" not in fake.sql[0]


def test_cli_writes_full_json_and_caps(monkeypatch, tmp_path, capsys):
    import orion.dig.__main__ as M
    from orion.dig.__main__ import main

    fake = Fake(PAGE)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(M, "_project_psql", lambda: fake)
    assert main(["arcs"]) == 0
    out = capsys.readouterr().out
    assert "a.md" in out and "open" in out
    assert "full:" in out
    files = list((tmp_path / "dig").rglob("arcs-*.json"))
    assert files
    stored = json.loads(files[0].read_text(encoding="utf-8"))
    assert stored["payload"]["main_arcs"][0]["spec"].endswith("a.md")


def test_brief_names_arcs():
    from orion.dig.brief import DIG_BRIEF_LINE, MAX_BRIEF_CHARS
    sentence = "Work in play, specs with their PRs and sessions: `orion.dig arcs`."
    assert sentence in DIG_BRIEF_LINE
    assert len(DIG_BRIEF_LINE) <= MAX_BRIEF_CHARS
    assert MAX_BRIEF_CHARS == len(DIG_BRIEF_LINE)
