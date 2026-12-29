"""The words a conversation thread keeps do not go into Orion's public GitHub writing. All text here is made up."""
from __future__ import annotations

import json

import pytest

from orion.fcc import mesh_edge_hook as hook
from orion.memory import mesh_edge
from orion.memory.mesh_edge import CHAT_SOURCES, MeshEdgeGuard, MeshEdgeUnavailable, chat_guard
from orion.privacy.tests.test_chat_words import MESSAGE, TOPICS, _bash, _database

QUOTE = "He won’t put weight on it"       # six words, one clause of a longer message
POST = "Someone said: he won't PUT weight on it."
MOVE = {"thread": "new", "kind": "opens", "side": "juniper", "quote": QUOTE, "title": "The limp"}
DROPPED = [{"reason": "quote_not_in_message", "offered": MOVE}]
ANSWER = json.dumps({"moves": [MOVE]})


@pytest.mark.parametrize("kept", [
    QUOTE,                            # a move's quote
    ANSWER,                           # what the keeper answered
    json.dumps(DROPPED),              # what code refused
    ANSWER[:ANSWER.index("title")],   # an answer cut off after the quote
    ANSWER[:ANSWER.index("on it") + 5],     # and in the middle of it
    "Here you go:\n```json\n" + ANSWER + "\n```",
])
def test_a_short_quote_is_found_wherever_a_thread_kept_it(kept):
    g = MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS, [kept]))
    assert [h.source for h in g.public_hits(POST)] == ["chat_thread"]
    assert not g.find(POST)      # an email may say what she asked for, as with the chat itself
    assert not g.public_hits("The kettle failed, so the fix is in this commit.")


def test_field_names_would_have_hidden_the_quote():
    """The reason for ``spoken_parts``: the same answer guarded as one string lets the quote through."""
    assert not MeshEdgeGuard.from_texts([("chat_thread", ANSWER)]).find(POST)


def test_a_reason_that_code_wrote_is_not_a_chats_words():
    refused = json.dumps([{"reason": "a_cause_in_the_gist_after_a_cut", "offered": {"gist": "They never did find the old boat"}}])
    g = MeshEdgeGuard(chat=chat_guard([], [], [refused]))
    assert not g.public_hits("Tested: a cause in the gist after a cut is refused.")
    assert g.public_hits("they never did find the old boat")


def test_a_refusal_names_the_kind_of_source_and_no_log_holds_the_words(caplog, tmp_path):
    g = MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS, [ANSWER]))
    (tmp_path / "b.md").write_text(POST)
    msg = hook.decide(_bash("gh pr comment 5 --body-file b.md", tmp_path), guard_loader=lambda: g)
    assert msg.startswith(hook.BLOCK_MARKER) and CHAT_SOURCES["chat_thread"] in msg
    assert "weight" not in caplog.text


def test_the_loader_reads_threads_and_holds_github_when_it_can_not(monkeypatch):
    rows = {mesh_edge.PERSON_NAMES_SQL: ["Quillon"], mesh_edge.CHAT_MESSAGES_SQL: [MESSAGE]}
    none_yet = _database(monkeypatch, rows)
    assert not none_yet.chat_unread and not none_yet.public_hits(POST)      # no thread yet is a fair answer
    kept = _database(monkeypatch, {**rows, mesh_edge.THREAD_WORDS_SQL: [ANSWER]})
    assert kept.public_hits(POST)
    missing = _database(monkeypatch, {**rows, mesh_edge.THREAD_WORDS_SQL: LookupError("no such table")})
    with pytest.raises(MeshEdgeUnavailable):
        missing.public_hits("anything at all")


def test_without_the_tables_for_tellings_nothing_goes_out(monkeypatch):
    with pytest.raises(MeshEdgeUnavailable):
        _database(monkeypatch, {mesh_edge.GUARD_MEMORY_SQL: LookupError("no such table")})
