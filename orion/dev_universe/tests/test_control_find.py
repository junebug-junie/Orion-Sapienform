"""Finding the one live session that owns a piece of work, and telling only that session."""

from __future__ import annotations

import io
import json

import pytest

from orion.dev_universe.control import cli
from orion.dev_universe.control.find import find


def _s(sid, state="idle", prs=(), frm=None, ws="", title=""):
    return {"session_id": sid, "state": state, "prs": list(prs), "handoff_from": frm, "workstream": ws,
            "title": title, "tmux": None if state == "ended" else f"cc-{sid}", "cwd": f"/w/{ws}"}


CHAIN = [_s("a", "ended", [5769]), _s("b", "idle", [5769], "a"), _s("c", "busy", [], "b", ws="letter"),
         _s("x", "idle", [5700], ws="camera")]


def _ids(got):
    return [s["session_id"] for s in got["live"]], [s["session_id"] for s in got["ended"]]


@pytest.mark.parametrize("q", ["5769", "#5769", "PR 5769", "PR #5769"])
def test_a_pr_goes_to_the_end_of_the_handoff_chain_not_to_every_session_that_linked_it(q):
    assert _ids(find(CHAIN, q)) == (["c"], [])


def test_words_match_names_and_pr_titles():
    assert _ids(find(CHAIN, "camera")) == (["x"], [])
    assert _ids(find(CHAIN, "daily chore", {5769: "Daily letter chore"})) == (["c"], [])
    assert _ids(find(CHAIN, "camera letter")) == ([], [])


def test_a_live_session_behind_an_ended_successor_still_hears():
    assert _ids(find([_s("a", "idle", [5769]), _s("b", "ended", [], "a")], "5769")) == (["a"], [])


def test_two_live_branches_are_both_named_and_ended_work_names_its_last_session():
    two = [_s("a", "ended", [5732]), _s("b", "idle", [], "a"), _s("c", "idle", [], "a")]
    assert _ids(find(two, "5732")) == (["b", "c"], [])
    assert _ids(find([_s("a", "ended", [5720]), _s("b", "ended", [], "a")], "5720")) == ([], ["b"])


def test_an_exact_address_is_not_followed_and_an_empty_query_matches_nobody():
    assert _ids(find(CHAIN, "cc-b")) == (["b"], [])
    assert _ids(find(CHAIN, "  ")) == ([], []) and _ids(find(CHAIN, "576")) == ([], [])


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
    ([_s("b", "idle", [5732]), _s("c", "idle", [5732])], "ok", "2 live sessions match"),
    ([_s("b", "ended", [5732])], "ok", "has ended"), ([], "ok", "no session matches"),
    ([_s("b", "ended", [5732])], "unavailable", "unavailable")])
def test_tell_sends_nothing_unless_there_is_one(tmp_path, monkeypatch, capsys, sessions, status, why):
    c = FakeClient(sessions, status)
    assert _tell(tmp_path, monkeypatch, c, "5732")[0] == 1
    assert c.posts == [] and why in capsys.readouterr().err


def test_a_session_can_answer_prime(tmp_path, monkeypatch):
    c = FakeClient([], prime={"running": True, "session_id": "p1", "tmux": "cc-prime-1"})
    assert _tell(tmp_path, monkeypatch, c, "prime")[0] == 0 and c.posts[0][0] == "/sessions/p1/message"
