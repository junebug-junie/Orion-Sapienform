"""Finding the one live session that owns a piece of work, and telling only that session."""

from __future__ import annotations

import http.client
import io
import json
import os
import time
from datetime import datetime, timezone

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


def test_every_live_session_that_touched_it_and_did_not_hand_it_on_is_named():
    s = [_s("p", "idle", {1234: T}), _s("q", "idle", {1234: T + H}), _s("old", "idle", {1234: T - 9 * H}),
         _s("first", "ended", {1234: T - 99 * H})]
    assert _ids(find(s, "1234")) == (["p", "q", "old"], [])


def test_without_touch_times_everyone_live_is_named_so_the_sender_asks():
    s = [_s("p", prs=[1234]), _s("q", prs=[1234])]
    assert _ids(find(s, "1234")) == (["p", "q"], [])
    assert "does not know" in find(s[:1], "1234")["unsure"]  # one session alone is no evidence either


def test_words_match_names_and_pr_titles():
    assert _ids(find(CHAIN, "camera")) == (["x"], [])
    assert _ids(find(CHAIN, "daily chore", {5769: "Daily letter chore"})) == (["c"], [])
    assert _ids(find(CHAIN, "camera letter")) == ([], [])


def test_a_helper_run_owns_nothing_and_an_ended_successor_gives_the_pr_back():
    helper = {**_s("h", "busy", {5834: T + H}), "tmux": None, "helper": True}
    assert _ids(find([_s("p", "idle", {5834: T}), helper], "5834")) == (["p"], [])
    assert _ids(find([_s("a", "idle", {5769: T}), _s("b", "ended", {}, "a", T)], "5769")) == (["a"], [])


@pytest.mark.parametrize("last,own,why", [
    (_s("new", "ended", {5834: T + 90 * H}), None, "has ended"),
    ({**_s("new", "busy", {5834: T + 90 * H}), "tmux": None}, None, "not in a cc-"),
    (_s("new", "busy", {5834: T + 90 * H}), "new", "you touched")])
def test_an_older_session_is_only_shown_when_the_last_one_to_touch_the_pr_cannot_be_told(last, own, why):
    got = find([_s("old", "idle", {5834: T}), last], "5834", own=own)
    assert [s["session_id"] for s in got["live"]] == ["old"] and why in got["unsure"]


def test_a_word_or_a_second_pr_never_brings_back_an_older_owner():
    s = [_s("old", "ended", {5769: T, 5770: T}, ws="letter"),
         _s("owner", "idle", {5769: T + 30 * H}, "old", T + H, ws="chore"), _s("other", "idle", {5770: T + H})]
    assert _ids(find(s, "5769 chore")) == (["owner"], []) and find(s, "5769 chore")["unsure"] is None
    got = find(s, "PR 5769 letter")
    assert [x["session_id"] for x in got["live"]] == ["owner"] and "words do not fit" in got["unsure"]
    s = [_s("old", "ended", {5769: T, 5770: T}), _s("p", "idle", {5769: T + 30 * H}), _s("q", "idle", {5770: T + H})]
    assert "no single session" in find(s, "5769 5770")["unsure"]


@pytest.mark.parametrize("worked,want", [(T + 20 * H, ["c"]), (T + 3 * H, ["b", "c"]), (None, ["b", "c"])])
def test_one_late_reply_does_not_take_the_work_back_from_the_successor(worked, want):
    s = [_s("a", "ended", {5769: T}), _s("b", "idle", {}, "a", T + 60, worked=T + 5 * H),
         _s("c", "idle", {}, "b", T + 2 * H, worked=worked)]
    assert _ids(find(s, "5769"))[0] == want


def test_a_window_that_only_helped_last_does_not_take_the_pr_from_the_one_that_opened_it():
    # PR #5762, 2026-12-23: another session fixed a conflict on it, a day after the last work of its own.
    s = [_s("opener", "idle", {5762: T}), _s("guest", "idle", {5762: T + 11 * H, 5778: T})]
    assert _ids(find(s, "5762")) == (["opener", "guest"], [])
    assert _ids(find([_s("opener", "ended", {5762: T}), s[1]], "5762")) == (["guest"], [])
    # Naming a second PR that the guest does own must not settle the doubt about the first.
    got = find(s, "5762 5778")
    assert _ids(got)[0] == ["opener", "guest"] and "more than one owner" in got["unsure"]


def test_an_owner_between_the_first_and_the_last_to_touch_the_pr_is_named_too():
    s = [_s("opener", "ended", {5762: T}), _s("owner", "idle", {5762: T + 20 * H}),
         _s("guest", "idle", {5762: T + 30 * H})]
    assert _ids(find(s, "5762"))[0] == ["owner", "guest"]
    s[2] = _s("guest", "idle", {5762: T + 30 * H}, "owner", T + 21 * H)  # its successor, so no doubt
    assert _ids(find(s, "5762"))[0] == ["guest"]


def test_a_successor_that_just_started_is_not_doubted():
    s = [_s("b", "idle", {5769: T}, worked=T + 5 * H), _s("c", "idle", {}, "b", T + 5 * H, worked=None)]
    assert _ids(find(s, "5769"))[0] == ["c"]


def test_exact_addresses_short_pr_numbers_and_the_caller():
    assert _ids(find(CHAIN, "cc-b")) == (["b"], [])
    assert _ids(find(CHAIN, "  ")) == ([], []) and _ids(find(CHAIN, "576")) == ([], [])
    assert _ids(find([_s("a", "ended", {5720: T})], "5720")) == ([], ["a"])
    assert _ids(find([_s("m57", ws="m57")], "PR 57")) == ([], [])
    assert _ids(find(CHAIN, "camera", skip=frozenset({"x"}))) == ([], []) == _ids(find(CHAIN, "camera", own="x"))


class FakeClient:
    def __init__(self, sessions, live_status="ok", prime=None, built=None, answer=None):
        built = built or datetime.now(timezone.utc).isoformat()
        self.view = {"live_status": live_status, "sessions": sessions, "map_built_at": built,
                     "map_links_ok": True}
        self.prime, self.posts, self.answer = prime or {}, [], answer or {"delivered": True}
        self.asked, self.fails = [], None

    def call(self, method, path, body=None, timeout=60):
        if path == "/events":
            if self.fails:
                raise self.fails
            self.asked.append(body)
            return {}
        if method == "POST":
            self.posts.append((path, body))
            return self.answer
        return self.prime if path == "/prime" else self.view


def _tell(tmp_path, monkeypatch, client, who, text="merged, awaiting deploy"):
    monkeypatch.setattr(cli, "state_dir", lambda: tmp_path)
    if not (tmp_path / "snapshot.json").exists():
        (tmp_path / "snapshot.json").write_text("{}")  # a map built just now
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
    ([_s("b", "ended", {5732: T})], "ok", "has ended"), ([], "ok", "no live session matches"),
    ([_s("b", "ended", {5732: T})], "unavailable", "unavailable")])
def test_tell_sends_nothing_unless_there_is_one(tmp_path, monkeypatch, capsys, sessions, status, why):
    c = FakeClient(sessions, status)
    assert _tell(tmp_path, monkeypatch, c, "5732")[0] == 1
    assert c.posts == [] and why in capsys.readouterr().err


def test_a_session_can_answer_prime(tmp_path, monkeypatch):
    c = FakeClient([], prime={"running": True, "session_id": "p1", "tmux": "cc-prime-1"})
    assert _tell(tmp_path, monkeypatch, c, "prime")[0] == 0 and c.posts[0][0] == "/sessions/p1/message"


def test_an_old_map_that_no_new_one_replaces_is_not_trusted_but_an_exact_name_is_and_does_not_wait(
        tmp_path, monkeypatch, capsys):
    c = FakeClient(CHAIN)
    asked = []
    monkeypatch.setattr(cli, "refresh_map", lambda state: bool(asked.append(state)))
    assert _tell(tmp_path, monkeypatch, c, "5769")[0] == 1 and "no new one came" in capsys.readouterr().err and c.posts == []
    assert _tell(tmp_path, monkeypatch, c, "cc-c")[0] == 0 and len(c.posts) == 1 and len(asked) == 1


def test_the_prime_seat_is_never_found_by_words_even_after_clear_gave_it_a_new_id(tmp_path, monkeypatch):
    c = FakeClient([_s("new-id", ws="letter"), _s("w", ws="letter")],
                   prime={"running": True, "session_id": "old-id", "tmux": "cc-new-id"})
    assert _tell(tmp_path, monkeypatch, c, "letter")[0] == 0 and c.posts[0][0] == "/sessions/w/message"


@pytest.mark.parametrize("answer,want", [({"delivered": True, "repeat": True}, "not repeated"),
                                         ({"delivered": None, "note": "it may have been sent"}, "UNCLEAR")])
def test_tell_says_when_it_did_not_plainly_send(tmp_path, monkeypatch, answer, want):
    assert want in _tell(tmp_path, monkeypatch, FakeClient(CHAIN, answer=answer), "5769")[1]


def test_a_text_that_claude_code_would_fold_is_refused(tmp_path, monkeypatch, capsys):
    c = FakeClient(CHAIN)
    assert _tell(tmp_path, monkeypatch, c, "5769", "x" * 701)[0] == 1
    assert c.posts == [] and "limit is 700" in capsys.readouterr().err


def test_an_old_map_is_rebuilt_through_the_poke_file_first(tmp_path):
    snap, poke = tmp_path / "snapshot.json", tmp_path / "poke"
    snap.write_text("{}")
    assert cli.refresh_map(tmp_path) is True
    assert not poke.exists()  # fresh enough
    old = time.time() - 600
    os.utime(snap, (old, old))
    waits = []

    def server_rebuilds(s):
        waits.append(s)
        if len(waits) == 3 and poke.exists():
            snap.write_text("{}")
    assert cli.refresh_map(tmp_path, sleep=server_rebuilds) is True
    assert len(waits) == 3
    os.utime(snap, (old, old))
    assert cli.refresh_map(tmp_path, sleep=lambda s: None) is False  # the map server is down
    snap.unlink()
    assert cli.refresh_map(tmp_path) is False


@pytest.mark.parametrize("answer", [{"map_links_ok": False}, {}])  # {}: a control plane from before this change
def test_when_links_may_be_written_in_a_new_way_the_owner_is_not_trusted(tmp_path, monkeypatch, capsys, answer):
    c = FakeClient(CHAIN)
    del c.view["map_links_ok"]
    c.view.update(answer)
    assert _tell(tmp_path, monkeypatch, c, "5769")[0] == 1 and "new way" in capsys.readouterr().err
    assert c.posts == []
    # Words match PR titles through the links, and the handoff rule reads last_work_at, so they ask too.
    assert _tell(tmp_path, monkeypatch, c, "letter")[0] == 1 and "new way" in capsys.readouterr().err
    assert c.posts == []


def test_words_do_not_send_to_a_guest_when_the_owners_link_is_missing(tmp_path, monkeypatch):
    """The words match a PR title. With links in a new format only an old guest still has one, so it matches alone."""
    title = {"bodies": [{"kind": "pr", "number": 5769, "title": "Daily letter chore"}]}
    (tmp_path / "snapshot.json").write_text(json.dumps(title))
    c = FakeClient([_s("owner", "busy", ws="prime"), _s("guest", prs=[5769], ws="camera")])
    c.view["map_links_ok"] = False
    assert _tell(tmp_path, monkeypatch, c, "letter chore")[0] == 1 and c.posts == []


@pytest.mark.parametrize("fails", [None, cli.CliError("kind must be one of ..."), cli.ControlDown("x"), http.client.IncompleteRead(b"")])
def test_a_tell_that_asks_is_counted_and_an_old_control_plane_changes_nothing(tmp_path, monkeypatch, capsys, fails):
    c = FakeClient([_s("p", ws="letter"), _s("q", ws="letter")])
    c.fails = fails
    assert _tell(tmp_path, monkeypatch, c, "letter")[0] == 1 and c.posts == []
    assert "2 live sessions match" in capsys.readouterr().err
    assert [(b["kind"], b["query"], b["named"]) for b in c.asked] == ([] if fails else [("tell_asked", "letter", ["p", "q"])])
    assert all(b["session_id"] is None for b in c.asked)  # the seat has a new id after /clear
    assert _tell(tmp_path, monkeypatch, c, "cc-p")[0] == 0 and len(c.asked) == (0 if fails else 1)  # a send is no ask


def test_words_on_an_old_map_do_not_send_to_a_successor_while_the_first_session_still_works(tmp_path, monkeypatch):
    """An old map has no last_work_at, so nothing in it shows that the first session went on after its handoff."""
    new = [_s("a", ws="letter", worked=T + 9 * H), _s("b", ws="letter", frm="a", handed=T, worked=T + H)]
    assert _ids(find(new, "letter")) == (["a", "b"], [])
    old = [{k: v for k, v in s.items() if k != "last_work_at"} for s in new]
    c = FakeClient(old)
    c.view["map_links_ok"] = False
    assert _tell(tmp_path, monkeypatch, c, "letter")[0] == 1 and c.posts == []
    assert _tell(tmp_path, monkeypatch, c, "cc-b")[0] == 0 and c.posts[0][0] == "/sessions/b/message"  # an address still works
