"""Juniper's chat words do not go into Orion's public GitHub writing (MeshEdgeGuard.public_hits). All text here is made up."""
from __future__ import annotations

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


def test_a_github_write_is_held_and_her_words_are_not_echoed(tmp_path):
    (tmp_path / "b.md").write_text("Fine.\nIt was about the drive to Quillville.\n")
    for cmd in ("gh pr comment 5 --body 'about the drive to Quillville'", "gh issue create --title t --body-file b.md"):
        msg = hook.decide(_bash(cmd, tmp_path), guard_loader=guard)
        assert msg.startswith(hook.BLOCK_MARKER) and "Juniper's chat" in msg and "uillville" not in msg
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
    assert pushed("fix: after the drive to Quillville") == ["the message of commit abc1234"]
    wrapped = [("notes.md", "my cousin is moving"), ("notes.md", "to Quillville next week")]     # over two lines
    assert pushed("docs", *wrapped) == ["notes.md in commit abc1234"]
    assert pushed("test", ("test_x.py", "the drive to Quillville")) == []


def _database(monkeypatch, rows):
    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            self.rows = rows.get(sql, [])
            if isinstance(self.rows, Exception):
                raise self.rows

        def fetchall(self):
            return [{"text": t} for t in self.rows]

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


def test_the_topic_rule_is_the_one_orions_timeline_uses():
    from orion.temporal_self.sources import CHAT_LOOP_TYPES

    listed = mesh_edge.CHAT_TOPICS_SQL.split("target_type IN (")[1].split(")")[0]
    assert {t.strip(" '") for t in listed.split(",")} == CHAT_LOOP_TYPES


def test_hub_may_read_the_topics_it_must_check():
    import yaml

    root = pre_push.Path(__file__).resolve().parents[3]
    registry = yaml.safe_load((root / "config/integration/postgres_table_writers.yaml").read_text())
    assert "public.attention_salience_trace" in registry["services"]["orion-hub"]["reads"]
