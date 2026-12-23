"""Finding the one live session that owns a piece of work, and telling only that session."""

from __future__ import annotations

import io
import json

import pytest

from orion.dev_universe.control import cli
from orion.dev_universe.control.find import find


T = 1_800_000_000.0
H = 3600.0


def _s(sid, state="idle", touched=None, frm=None, handed=None, worked=T, ws="", prs=None, title=""):
    touched = touched or {}
    return {"session_id": sid, "state": state, "prs": list(touched) if prs is None else prs, "handoff_from": frm,
            "handoff_at": handed, "last_work_at": worked, "pr_touched": {str(k): v for k, v in touched.items()},
            "workstream": ws, "title": title, "tmux": None if state == "ended" else f"cc-{sid}", "cwd": f"/w/{ws}"}


def _ids(got):
    return [s["session_id"] for s in got["live"]], [s["session_id"] for s in got["ended"]]


CHAIN = [_s("a", "ended", {5769: T}), _s("b", "idle", {5769: T + H}, "a", T + 60, worked=T + H),
         _s("c", "busy", {}, "b", T + H, ws="letter"), _s("x", "idle", {5700: T}, ws="camera")]


@pytest.mark.parametrize("q", ["5769", "#5769", "PR 5769", "pr#5769"])
def test_a_handoff_after_the_last_touch_moves_the_pr_to_the_successor(q):
    assert _ids(find(CHAIN, q)) == (["c"], [])


def test_a_session_that_kept_working_after_its_handoff_keeps_the_pr_it_opened_later():
    # PR #5842, 2026-12-23: the opener had handed off a day before, and its successor went quiet.
    s = [_s("opener", "busy", {5842: T + 30 * H}, worked=T + 33 * H),
         _s("next", "idle", {}, "opener", T, worked=T + 2 * H)]
    assert _ids(find(s, "5842")) == (["opener"], [])


def test_two_sessions_that_both_touched_it_lately_are_both_named_and_an_old_touch_is_not():
    s = [_s("p", "idle", {1234: T}), _s("q", "idle", {1234: T + H}), _s("old", "idle", {1234: T - 9 * H})]
    assert _ids(find(s, "1234")) == (["p", "q"], [])


def test_without_touch_times_everyone_live_is_named_so_the_sender_asks():
    s = [_s("p", prs=[1234]), _s("q", prs=[1234])]
    assert _ids(find(s, "1234")) == (["p", "q"], [])


def test_words_match_names_and_pr_titles():
    assert _ids(find(CHAIN, "camera")) == (["x"], [])
    assert _ids(find(CHAIN, "daily chore", {5769: "Daily letter chore"})) == (["c"], [])
    assert _ids(find(CHAIN, "camera letter")) == ([], [])


def test_a_session_that_ended_or_has_no_pane_is_never_picked():
    helper = {**_s("h", "busy", {5834: T + H}), "tmux": None}
    assert _ids(find([_s("p", "idle", {5834: T}), helper], "5834")) == (["p"], [])
    assert _ids(find([_s("a", "ended", {5720: T})], "5720")) == ([], ["a"])
    assert _ids(find([_s("a", "idle", {5769: T}), _s("b", "ended", {}, "a", T)], "5769")) == (["a"], [])


def test_exact_addresses_short_pr_numbers_and_the_caller():
    assert _ids(find(CHAIN, "cc-b")) == (["b"], [])
    assert _ids(find(CHAIN, "  ")) == ([], []) and _ids(find(CHAIN, "576")) == ([], [])
    assert _ids(find([_s("m57", ws="m57")], "PR 57")) == ([], [])
    assert _ids(find(CHAIN, "camera", skip=frozenset({"x"}))) == ([], [])


class FakeClient:
    def __init__(self, sessions, live_status="ok", prime=None):
        self.view, self.prime, self.posts = {"live_status": live_status, "sessions": sessions}, prime or {}, []

    def call(self, method, path, body=None):
        if method == "POST":
            self.posts.append((path, body))
            return {"delivered": True}
        return self.prime if path == "/prime" else self.view


def _tell(tmp_path, monkeypatch, client, who, text="merged, awaiting deploy"):
    monkeypatch.setattr(cli, "state_dir", lambda: tmp_path)
    out = io.StringIO()
    code = cli.run(["tell", who, text], env={"ORION_DEV_UNIVERSE_SEAT": "prime"}, client=client, out=out)
    return code, out.getvalue()


def test_tell_types_to_exactly_one_session(tmp_path, monkeypatch):
    (tmp_path / "snapshot.json").write_text(json.dumps({"bodies": []}))
    c = FakeClient(CHAIN)
    code, out = _tell(tmp_path, monkeypatch, c, "5769")
    assert code == 0 and "cc-c" in out
    assert [p for p, _ in c.posts] == ["/sessions/c/message"]
    assert c.posts[0][1]["text"] == "merged, awaiting deploy" and c.posts[0][1]["actor"] == "prime"


@pytest.mark.parametrize("sessions,status,why", [
    ([_s("b", touched={5732: T}), _s("c", touched={5732: T})], "ok", "2 live sessions match"),
    ([_s("b", "ended", {5732: T})], "ok", "has ended"), ([], "ok", "no session matches"),
    ([_s("b", "ended", {5732: T})], "unavailable", "unavailable")])
def test_tell_sends_nothing_unless_there_is_one(tmp_path, monkeypatch, capsys, sessions, status, why):
    c = FakeClient(sessions, status)
    assert _tell(tmp_path, monkeypatch, c, "5732")[0] == 1
    assert c.posts == [] and why in capsys.readouterr().err


def test_a_session_can_answer_prime(tmp_path, monkeypatch):
    c = FakeClient([], prime={"running": True, "session_id": "p1", "tmux": "cc-prime-1"})
    assert _tell(tmp_path, monkeypatch, c, "prime")[0] == 0 and c.posts[0][0] == "/sessions/p1/message"


def test_a_retry_repeats_and_never_doubles(monkeypatch):
    monkeypatch.setattr(cli.time, "time", lambda: T)
    a, b = (cli.tell_command_id("prime", "c", "merged") for _ in range(2))
    assert a == b != cli.tell_command_id("prime", "x", "merged")
    assert len(f"[from session:{'0' * 36}, command {a}]") <= 78
