import json
import subprocess

import pytest

from orion.memory.hunch import days, score
from scripts import memorilla_hunch_trial as cli

ARMS = ("recall", "embed_bge", "embed_qwen", "say_blind", "look", "say")


def _setup(home, winner=None, port=True):
    """An invented run on disk where ``winner`` finds the thread every time and the others never do."""
    assert cli.main(["--home", str(home), "build"]) == 0
    f = cli.files(home, "invented")
    probes = days.read_jsonl(f["probes"])
    days.write_private(f["rewrites"], [{"probe": p["id"], "queries": []} for p in probes])
    days.write_private(f["ranks"], [{"probe": p["id"], "kind": p["kind"], "cluster": p["cluster"],
                                     "arms": {a: p["gold"][:1] if a == winner else ["f00"] for a in ARMS}} for p in probes])
    if port is not None:
        cli.save(home / "port-check.json", {"ok": port})


def _verdict(home):
    assert cli.main(["--home", str(home), "verdict"]) == 0
    return json.loads((home / "verdict.json").read_text())


def test_planted_winner_and_planted_tie(tmp_path):
    _setup(tmp_path / "win", winner="look")
    got = _verdict(tmp_path / "win")
    assert got["verdict"] == "RUN_REAL" and got["invented"]["means"]["look"] == 1.0
    assert got["invented"]["probes"] == 120                      # the 20 "none" probes are not scored
    _setup(tmp_path / "tie")
    assert _verdict(tmp_path / "tie")["verdict"] == "STOP"


def test_real_chats_stay_closed_until_the_invented_days_are_won(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("the database was read"))
    with pytest.raises(SystemExit, match="refused: real chats wait"):
        cli.main(["--home", str(tmp_path / "none"), "export-real"])
    _setup(tmp_path / "tie")
    with pytest.raises(SystemExit, match="STOP"):
        cli.main(["--home", str(tmp_path / "tie"), "export-real"])
    _setup(tmp_path / "bug", winner="look", port=False)
    with pytest.raises(SystemExit, match="VOID"):
        cli.main(["--home", str(tmp_path / "bug"), "export-real"])


def _export(home, monkeypatch, code=0):
    rows = [json.dumps({"id": f"r{i}", "at": f"2031-02-{1 + i // 2:02d}T09:00:00", "session": "x",
                        "use": True,
                        "text": f"PRIVATE words {i}{chr(0x2028)}", "reply": "PRIVATE"}, ensure_ascii=False) for i in range(50)]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, code, "\n".join(rows), "PRIVATE"))
    return cli.main(["--home", str(home), "export-real"])


def test_export_prints_counts_and_never_chat(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, winner="look")
    _export(tmp_path, monkeypatch)
    out = capsys.readouterr()
    assert '"docs": 50' in out.out and "PRIVATE" not in out.out + out.err
    with pytest.raises(SystemExit) as failed:
        _export(tmp_path, monkeypatch, code=1)
    assert "PRIVATE" not in str(failed.value)


def test_run_is_refused_without_recalls_rewrites(tmp_path):
    pytest.importorskip("torch")
    _setup(tmp_path, winner="look")
    cli.files(tmp_path, "invented")["rewrites"].unlink()
    with pytest.raises(SystemExit, match="run `rewrites` first"):
        cli.main(["--home", str(tmp_path), "run", "--part", "invented", "--memorilla", "x", "--models", "x"])


class _Lane:
    """Judge that knows: YES when the two texts share their last word."""

    def __init__(self, right=True):
        self.right, self.calls = right, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def chat(self, body):
        self.calls += 1
        text = body["messages"][0]["content"]
        truth = any(a in text and b in text for a, b in self.known)
        return {"choices": [{"message": {"content": "YES" if truth is self.right else "NO"}}]}


@pytest.mark.parametrize("right,want", [(True, "BEATS_SEARCH"), (False, "VOID")])
def test_whole_life_from_invented_win_to_real_verdict(tmp_path, monkeypatch, right, want):
    _setup(tmp_path, winner="look")
    _export(tmp_path, monkeypatch)
    f = cli.files(tmp_path, "real")
    probes = days.read_jsonl(f["probes"])
    days.write_private(f["rewrites"], [{"probe": p["id"], "queries": []} for p in probes])
    days.write_private(f["ranks"], [{"probe": p["id"], "kind": "real", "cluster": p["cluster"],
                                     "arms": {a: ["r0"] if a == "look" and p["id"] != "r1" else [] for a in ARMS}} for p in probes])
    lane = _Lane(right)
    inv = cli.files(tmp_path, "invented")
    text = {x["id"]: x["text"] for x in days.read_jsonl(inv["docs"]) + days.read_jsonl(inv["probes"])}
    lane.known = [(text[g], text[p["id"]]) for p in days.read_jsonl(inv["probes"]) for g in p["gold"]]
    lane.known.append(("PRIVATE words 0", "PRIVATE words"))
    import orion.evals.leased_llm as leased

    monkeypatch.setattr(leased, "operator_lane_sync", lambda *a, **k: lane)
    assert cli.main(["--home", str(tmp_path), "judge"]) == (0 if right else 1)
    got = _verdict(tmp_path)
    if right:
        assert got["verdict"] == want and got["real"]["probes"] == len(probes) == 49
        assert got["real"]["means"]["look"] == pytest.approx(48 / 49 / score.K)
    else:
        assert not f["labels"].exists()        # a judge that fails on known answers never sees real chats


def test_a_failed_model_call_never_repeats_the_message(tmp_path, monkeypatch, capsys):
    import orion.evals.leased_llm as leased

    class Lane(_Lane):
        def chat(self, body):
            raise leased.LaneCallError("http 500 " + body["messages"][0]["content"], 500)

    cli.main(["--home", str(tmp_path), "build"])
    monkeypatch.setattr(leased, "operator_lane_sync", lambda *a, **k: Lane())
    with pytest.raises(SystemExit) as failed:
        cli.main(["--home", str(tmp_path), "rewrites", "--part", "invented"])
    assert str(failed.value).startswith("a model call failed (HTTP status 500)")
    assert failed.value.__context__ is None and "Juniper" not in capsys.readouterr().out


def test_rewrites_resume_and_an_empty_reply_is_not_none(tmp_path, monkeypatch):
    import orion.evals.leased_llm as leased

    cli.main(["--home", str(tmp_path), "build"])
    replies = iter(["NONE", "copper kettle leak", ""])

    class Lane(_Lane):
        def chat(self, body):
            return {"choices": [{"message": {"content": next(replies, "NONE")}}]}

    monkeypatch.setattr(leased, "operator_lane_sync", lambda *a, **k: Lane())
    args = ["--home", str(tmp_path), "rewrites", "--part", "invented"]
    with pytest.raises(SystemExit, match="empty reply"):
        cli.main(args)
    assert not cli.rewrites_complete(tmp_path, "invented")
    assert cli.main(args) == 0 and cli.rewrites_complete(tmp_path, "invented")
    rows = days.read_jsonl(cli.files(tmp_path, "invented")["rewrites"])
    assert len(rows) == 140 and rows[1]["queries"] == ["copper kettle leak"]
