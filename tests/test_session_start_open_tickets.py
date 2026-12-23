import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hooks" / "session_start_open_tickets.py"
_spec = importlib.util.spec_from_file_location("session_start_open_tickets", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _data(total, waiting=0, **kinds):
    data = {f"k{i}": {"issueCount": kinds.get(k.replace("-", "_"), 0)} for i, k in enumerate(mod.KIND_LABELS)}
    nodes = [{"number": n, "title": f"t{n}"} for n in range(1, waiting + 1)]
    return {"total": {"issueCount": total}, "waiting": {"issueCount": waiting, "nodes": nodes[:mod.OLDEST]},
            "newest": {"issueCount": waiting, "nodes": nodes[::-1][:mod.NEWEST]}, **data}


def test_empty_board_says_nothing():
    assert mod.summarize(_data(0)) == ""


def test_counts_kinds_and_lists_juniper_blockers():
    out = mod.summarize(_data(3, waiting=1, follow_up=2, verify_live=1))
    assert out.startswith("Open tickets: 3 (2 follow-up, 1 verify-live)")
    assert "Waiting on Juniper (1)" in out
    assert "#1 t1" in out
    assert "more (gh issue list" not in out


def test_a_board_past_300_is_counted_in_full_and_five_are_named():
    """Issue #4249: the count stopped at 300, and so did the needs-juniper list."""
    out = mod.summarize(_data(796, waiting=224, bug=201))
    assert out.startswith("Open tickets: 796 (201 bug)")
    assert "Waiting on Juniper (224)" in out
    assert out.count("\n  #") == 5
    assert "...and 219 more" in out
    assert [line.split()[0] for line in out.splitlines() if line.startswith("  #")] == ["#1", "#2", "#3", "#223", "#224"]


def test_a_short_list_names_each_ticket_once():
    out = mod.summarize(_data(4, waiting=4))
    assert out.count("\n  #") == 4
    assert "more (gh issue list" not in out


def test_main_asks_github_for_counts_in_this_repo(monkeypatch, capsys):
    seen = {}

    class R:
        stdout = json.dumps({"data": _data(9, waiting=1)})

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return R()

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    mod.main()
    query = seen["argv"][-1]
    assert query.count(f"repo:{mod.REPO} is:issue is:open") == 3 + len(mod.KIND_LABELS)
    assert "label:needs-juniper sort:created-asc" in query
    assert "#1 t1" in capsys.readouterr().out


def test_main_is_silent_when_gh_fails(monkeypatch, capsys):
    def boom(*a, **k):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(mod.subprocess, "run", boom)
    mod.main()
    assert capsys.readouterr().out == ""
