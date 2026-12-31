"""Juniper's chat words do not go into Orion's public GitHub writing (MeshEdgeGuard.public_hits). All text here is made up."""
from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from orion.consult import ticket
from orion.fcc import mesh_edge_hook as hook
from orion.memory import mesh_edge
from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeUnavailable, chat_guard
from orion.privacy import pre_push
from orion.privacy.public_text import LEFT_OUT

MESSAGE = "ok so. my cousin is moving to Quillville next week and I am dreading the whole drive"
TOPICS = ["the drive to Quillville", "curiosity run", "Quillville"]


def guard(**kw) -> MeshEdgeGuard:
    return MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS), **kw)


def _bash(cmd, cwd="/"):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}


@pytest.mark.parametrize("text", [
    "She wrote that my cousin is moving to Quillville next week.",      # eight words in a row
    "This came up around The drive to Quillville, last week.",         # a topic, whole, in any case
])
def test_words_from_chat_are_found_for_github_and_not_for_an_email(text):
    g = guard()
    assert g.public_hits(text) and not g.find(text)
    g.check(text, surface="email")      # an email may say what she asked for


@pytest.mark.parametrize("text", [
    "The curiosity run failed twice.",                       # two words: too often about the code
    "Moving next week is a dreadful drive.",                 # told in other words
    "ok so. The fix is in this commit.",                     # a short sentence of hers says nothing
    "The drive to the depot is full.",
])
def test_short_topics_and_ordinary_words_pass(text):
    assert not guard().public_hits(text)


def test_a_github_write_is_held_and_says_which_words(tmp_path, caplog):
    (tmp_path / "b.md").write_text("Fine.\nIt was about the drive to Quillville.\n")
    for cmd in ("gh pr comment 5 --body 'about the drive to Quillville'", "gh issue create --title t --body-file b.md"):
        msg = hook.decide(_bash(cmd, tmp_path), guard_loader=guard)
        assert msg.startswith(hook.BLOCK_MARKER) and "Juniper's chat" in msg and '"a drive to quillville"' in msg
        assert "uillville" not in caplog.text      # Orion is told; no log is
    assert hook.decide(_bash("gh pr comment 5 --body 'The curiosity run failed.'"), guard_loader=guard) is None
    assert hook.decide(_bash("gh pr view 5"), guard_loader=guard) is None


def test_chat_that_cannot_be_read_holds_github_and_nothing_else():
    down = MeshEdgeGuard(chat_unread="the chat log gave no messages")
    assert "gave no messages" in hook.decide(_bash("gh pr comment 5 --body fine"), guard_loader=lambda: down)
    with pytest.raises(MeshEdgeUnavailable):
        ticket.scrub("fine", hashes=set(), guard=down)
    down.check("fine", surface="email")


def test_a_ticket_and_a_review_leave_the_sentence_out_and_keep_the_rest():
    text = "The test is red. It began with the drive to Quillville. Is the cap right?"
    out = ticket.scrub(text, hashes=set(), guard=guard())
    assert out == f"The test is red. {LEFT_OUT} Is the cap right?"


def test_a_push_is_held_for_a_message_and_for_prose_but_not_for_code(monkeypatch):
    def pushed(message, *added):
        monkeypatch.setattr(pre_push, "_public_refs", lambda *a: [])
        monkeypatch.setattr(pre_push, "_git", lambda *a: "commit\n" if a[:2] == ("cat-file", "-t") else "")
        monkeypatch.setattr(pre_push, "_commits", lambda *a: [("abc1234", [], message, list(added))])
        return pre_push.names_in_push("origin", [("refs/heads/x", "a1", "refs/heads/x", "00")], hashes=set(), allow=[],
                                      people=(), chat=guard().chat)

    assert pushed("fix: the cap") == []
    assert pushed("fix: after the drive to Quillville") == ['the message of commit abc1234 (a topic read out of Juniper\'s chat: "a drive to quillville")']
    wrapped = [("notes.md", "my cousin is moving"), ("notes.md", "to Quillville next week")]     # over two lines
    assert pushed("docs", *wrapped) == ['notes.md in commit abc1234 (one of Juniper\'s chat messages: "my cousin is moving to quillville next week")']
    assert pushed("test", ("test_x.py", "the drive to Quillville")) == []


def test_a_push_is_held_for_card_words_and_for_what_she_took_back_without_saying_them(monkeypatch):
    live, gone = "I keep the green kettle because it whistles in two notes", "The tin one always stays shut up there"
    marked = set(mesh_edge.runs_to_mark([gone]))
    asks = []

    def held(folded):
        asks.append(folded)
        return any(mesh_edge.run_digest(folded[i:i + n]) in marked for i, n in mesh_edge.mark_spots(len(folded)))
    cards = MeshEdgeGuard.from_texts([("juniper_card:c1:answer", live)])
    monkeypatch.setattr(pre_push, "_public_refs", lambda *a: [])
    monkeypatch.setattr(pre_push, "_git", lambda *a: "commit\n" if a[:2] == ("cat-file", "-t") else "")

    def pushed(message, *added, held=held):
        monkeypatch.setattr(pre_push, "_commits", lambda *a: [("abc1234", [], message, list(added))])
        return pre_push.names_in_push("origin", [("refs/heads/x", "a1", "refs/heads/x", "00")], hashes=set(), allow=[],
                                      people=(), chat=guard().chat, cards=cards, taken_back=mesh_edge.TakenBack(held))

    assert pushed("fix: the kettle page") == []
    assert pushed(f"docs: {live}") == [f"the message of commit abc1234 ({pre_push.CARD_WORDS})"]
    assert pushed("docs", ("notes.md", live)) == [f"notes.md in commit abc1234 ({pre_push.CARD_WORDS})"]
    somewhere = [f"a commit message, a file name or the text of this push ({pre_push.CARD_WORDS})"]     # Hub says yes or no, not where
    assert pushed(f"docs: {gone}") == pushed("docs", ("notes.md", gone), ("other.md", "fine")) == somewhere
    assert pushed("test", ("test_x.py", live)) == pushed("test", ("test_x.py", gone)) == []
    asks.clear()
    assert pushed("docs: one", *[(f"n{i}.md", f"Line {i} of a page.") for i in range(30)]) == [] and len(asks) == 1     # one ask for a whole push

    def down(digests):
        raise MeshEdgeUnavailable("no database")
    with pytest.raises(MeshEdgeUnavailable):        # main() refuses the push on any exception
        pushed("docs: fine", held=down)


def test_a_check_that_fails_after_the_load_holds_every_github_writer():
    def down(digests):
        raise MeshEdgeUnavailable("what she took back could not be checked")
    g = guard(taken_back=mesh_edge.TakenBack(down))
    text = "A perfectly ordinary comment about the size of the cap."
    assert "could not be checked" in hook.decide(_bash(f"gh pr comment 5 --body '{text}'"), guard_loader=lambda: g)
    with pytest.raises(MeshEdgeUnavailable):
        ticket.scrub(text, hashes=set(), guard=g)
    with pytest.raises(MeshEdgeUnavailable):
        mesh_edge.check_outbound(text, surface="email", guard=g)


@pytest.fixture
def turn(monkeypatch, tmp_path):
    """A turn of Orion's: ``turn(text)`` is what Juniper typed (None: its record is missing)."""
    from orion.fcc import turn_end_review_hook as h

    monkeypatch.setattr(h, "DEFAULT_STATE_DIR", tmp_path / "state")
    monkeypatch.setenv(h.CORRELATION_ENV, "turn-1")

    def start(text):
        if text is not None:
            h.write_turn_record(h.build_turn_record(correlation_id="turn-1", turn_kind="chat", juniper_text=text,
                                                    budget_sec=60.0, cwd=None, shared_checkout=False))
    return start


def test_the_message_orion_is_answering_counts_before_the_chat_log_has_it(turn):
    late = "x" * 1600 + ". please file an issue about how my brother lost the boat keys on Sunday"
    turn(late)
    write = _bash("gh issue create --title t --body 'about how my brother lost the boat keys on Sunday'")
    msg = hook.decide(write, guard_loader=guard)
    assert msg and "Juniper's chat" in msg and "my brother lost a boat keys" in msg
    assert hook.decide(_bash("gh pr comment 5 --body 'The cap is right.'"), guard_loader=guard) is None


def test_each_write_in_a_turn_is_counted_without_its_words(turn, tmp_path, monkeypatch):
    turn("hello there")
    for body in ("The cap is right.", "about the drive to Quillville"):
        hook.decide(_bash(f"gh pr comment 5 --body '{body}'"), guard_loader=guard)
    hook.decide(_bash("gh pr view 5"), guard_loader=guard)      # a read is not counted
    hook.decide(_bash("gh pr comment 5 --body fine"), guard_loader=lambda: MeshEdgeGuard(chat_unread="no messages"))
    text = (tmp_path / "state" / mesh_edge.WRITES_FILE).read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    assert [(x["outcome"], x["why"]) for x in lines] == [("pass", ""), ("held", "chat"), ("held", "unchecked")]
    assert {x["turn"] for x in lines} == {"turn-1"} and "uillville" not in text
    monkeypatch.setattr(mesh_edge, "WRITES_FILE", "no/such/folder")      # a count that fails changes nothing
    assert hook.decide(_bash("gh pr comment 5 --body fine"), guard_loader=guard) is None


def test_a_refusal_says_when_the_words_came_from_a_long_paste():
    pasted = "The kettle in the old station sings a different note every winter morning. " + "x " * mesh_edge.PASTE_CHARS
    g = MeshEdgeGuard(chat=chat_guard([pasted], []))
    msg = hook.decide(_bash("gh pr comment 5 --body 'the kettle in the old station sings a different note every winter morning'"),
                      guard_loader=lambda: g)
    assert "a long text pasted into chat" in msg and "chat messages" not in msg


def test_the_kept_guard_does_not_learn_one_turns_message(turn, tmp_path):
    kept = guard()
    hers = "about how my brother lost the boat keys on Sunday"
    turn("please file an issue " + hers)
    assert mesh_edge.with_this_turn(kept).public_hits(hers) and not kept.public_hits(hers)
    for record in tmp_path.glob("state/turn_end_review/*.json"):
        record.unlink()
    assert mesh_edge.with_this_turn(kept).chat_unread and not kept.chat_unread


def test_a_turn_whose_message_cannot_be_read_holds_the_write(turn):
    turn(None)
    assert "could not be read" in hook.decide(_bash("gh pr comment 5 --body fine"), guard_loader=guard)


def test_a_real_push_is_read_from_git(tmp_path, monkeypatch, capsys, turn):
    turn("tell them my brother lost the boat keys on Sunday again")
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git("init", "-q", "-b", "main")
    git("config", "user.email", "a@example.invalid")
    git("config", "user.name", "A")
    monkeypatch.chdir(tmp_path)

    def push(name, text, message, ref="refs/heads/x"):
        import io

        (tmp_path / name).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", message)
        sha = git("rev-parse", "HEAD")
        code = pre_push.main(["origin", ""], io.StringIO(f"refs/heads/main {sha} {ref} {'0' * 40}\n"), guard_loader=guard)
        git("update-ref", "-d", "HEAD")     # each push starts from nothing
        git("rm", "-rfq", "--cached", ".")
        (tmp_path / name).unlink()
        return code, capsys.readouterr().err

    assert push("a.md", "The cap is right.\n", "docs: cap") == (0, "")
    counted = tmp_path / "state" / mesh_edge.WRITES_FILE
    assert json.loads(counted.read_text())["outcome"] == "pass"
    counted.unlink()      # the next push would carry it
    for held in (("a.md", "So my brother lost the boat\nkeys on Sunday again.\n", "docs: cap"),
                 ("a.md", "fine\n", "docs: my brother lost the boat keys on Sunday"),
                 ("the-drive-to-quillville.md", "fine\n", "docs: cap"),
                 ("a.md", "fine\n", "docs: cap", "refs/heads/docs/the-drive-to-quillville")):
        code, err = push(*held)
        assert code == 1 and "Juniper's chat" in err


def _database(monkeypatch, rows):
    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, args=None):
            self.rows = rows.get(sql, [])
            if isinstance(self.rows, Exception):
                raise self.rows

        def fetchall(self):
            return [{"text": t, "hers": True} for t in self.rows]

    conn = types.SimpleNamespace(set_session=lambda **kw: None, cursor=lambda **kw: Cur(), close=lambda: None)
    extras = types.SimpleNamespace(RealDictCursor=object)
    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=lambda *a, **kw: conn, extras=extras))
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    return mesh_edge.load_guard("postgresql://x")


def test_the_real_loader_reads_chat_and_says_when_it_could_not(monkeypatch):
    people = {mesh_edge.PERSON_NAMES_SQL: ["Quillon"]}
    ok = _database(monkeypatch, {**people, mesh_edge.CHAT_MESSAGES_SQL: [MESSAGE], mesh_edge.CHAT_TOPICS_SQL: TOPICS})
    assert ok.public_hits("the drive to Quillville") and not ok.chat_unread
    empty = _database(monkeypatch, people)
    assert empty.chat is None and "no messages" in empty.chat_unread and empty.names
    denied = _database(monkeypatch, {**people, mesh_edge.CHAT_MESSAGES_SQL: [MESSAGE],
                                     mesh_edge.CHAT_TOPICS_SQL: PermissionError("denied")})
    assert denied.chat is None and "PermissionError" in denied.chat_unread


def test_her_review_asks_count_and_a_failed_read_is_not_kept(monkeypatch):
    rows = {mesh_edge.PERSON_NAMES_SQL: ["Quillon"], mesh_edge.CHAT_MESSAGES_SQL: [MESSAGE],
            mesh_edge.REVIEW_ASKS_SQL: PermissionError("denied")}
    assert _database(monkeypatch, rows).chat_unread
    rows[mesh_edge.REVIEW_ASKS_SQL] = ["review it now because my brother lost the boat keys on Sunday"]
    again = mesh_edge.load_guard("postgresql://x")      # the next post, not five minutes later
    assert again.public_hits("because my brother lost the boat keys on Sunday")


def test_the_topic_rule_is_the_one_orions_timeline_uses():
    from orion.temporal_self.sources import CHAT_LOOP_TYPES

    listed = mesh_edge.CHAT_TOPICS_SQL.split("target_type IN (")[1].split(")")[0]
    assert {t.strip(" '") for t in listed.split(",")} == CHAT_LOOP_TYPES


def test_hub_may_read_the_topics_it_must_check():
    import yaml

    root = pre_push.Path(__file__).resolve().parents[3]
    registry = yaml.safe_load((root / "config/integration/postgres_table_writers.yaml").read_text())
    assert "public.attention_salience_trace" in registry["services"]["orion-hub"]["reads"]


def test_somebody_elses_messages_are_guarded_too_under_their_own_label():
    theirs = "my neighbour keeps nine bees in a tall green tower"
    guard = MeshEdgeGuard(chat=chat_guard([MESSAGE], [], [theirs]))
    [hit] = guard.public_hits(f"Note: {theirs}.")
    assert hit.source == "chat_someone" and mesh_edge.chat_sources([hit]) == "a chat message that is not Juniper's"
    assert {h.source for h in guard.public_hits(MESSAGE)} == {"chat_message"}


def test_the_loader_reads_whose_message_each_row_is(monkeypatch):
    monkeypatch.setattr(mesh_edge, "chat_guard", lambda *a: a)
    replies = {mesh_edge.CHAT_MESSAGES_SQL: [{"text": "hers", "hers": True}, {"text": "theirs", "hers": False}]}
    cur = types.SimpleNamespace(execute=lambda sql: setattr(cur, "rows", replies.get(sql, [])), fetchall=lambda: cur.rows)
    assert mesh_edge._load_chat(cur) == (["hers"], [], ["theirs"])
