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


@pytest.mark.parametrize("said", ["quill_of_the_old_mill_pond", "mill_pond:the_old_quill:at_night", "yes"])
@pytest.mark.parametrize("field", ["quote", "text", "gist", "title"])
def test_a_handle_or_a_message_of_one_small_word_is_still_somebodys_words(said, field):
    kept = json.dumps([{"reason": "quote_not_in_message", "offered": {field: said}}])
    assert said in mesh_edge.spoken_parts(kept) and "quote_not_in_message" not in mesh_edge.spoken_parts(kept)
    if len(mesh_edge.normalize(said).split()) >= mesh_edge.MIN_WORDS:
        assert MeshEdgeGuard(chat=chat_guard([], [], [kept])).public_hits(f"I met {said} there")


def test_a_reason_with_words_in_it_is_read():
    """A parser's message can quote the answer. Only a reason in one piece is left out."""
    assert "bad: he won't put weight" in mesh_edge.spoken_parts(json.dumps([{"reason": "bad: he won't put weight"}]))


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
    rows[mesh_edge.THREAD_TABLES_SQL] = list(mesh_edge.THREAD_TABLES)
    assert not _database(monkeypatch, rows).public_hits(POST)      # the tables are there and empty
    kept = _database(monkeypatch, {**rows, mesh_edge.THREAD_WORDS_SQL: [ANSWER]})
    assert kept.public_hits(POST)
    unread = _database(monkeypatch, {**rows, mesh_edge.THREAD_WORDS_SQL: LookupError("permission denied")})
    with pytest.raises(MeshEdgeUnavailable):
        unread.public_hits("anything at all")


def test_a_table_that_is_not_there_stops_nothing_and_one_that_can_not_be_read_stops_all(monkeypatch, caplog):
    """As real roles, on a real Postgres: orion/memory/threads/tests/test_reads_pg.py."""
    people = {mesh_edge.PERSON_NAMES_SQL: ["Quillon"], mesh_edge.CHAT_MESSAGES_SQL: [MESSAGE]}
    closed = {mesh_edge.THREAD_MEMORY_SQL: LookupError("permission denied"), mesh_edge.THREAD_WORDS_SQL: LookupError("permission denied")}
    with caplog.at_level("INFO"):
        assert not _database(monkeypatch, {**people, **closed}).public_hits("anything at all")      # not asked: there is no such table
    assert "mesh_edge_threads tables=0" in caplog.text
    for there in (list(mesh_edge.THREAD_TABLES), ["chat_thread"]):
        with pytest.raises(MeshEdgeUnavailable):
            _database(monkeypatch, {**people, **closed, mesh_edge.THREAD_TABLES_SQL: there})
    with pytest.raises(MeshEdgeUnavailable):      # and when the catalog can not be asked, nobody knows
        _database(monkeypatch, {**people, mesh_edge.THREAD_TABLES_SQL: LookupError("no")})


def test_the_name_of_a_model_beside_a_refused_telling_is_not_her_words():
    refused = json.dumps([{"reason": "unknown_name", "offered": {"gist": "They never found the old boat", "by_model": "models/some-model-3-5-9b-ud.gguf", "thread_id": "1b2c-3d4e-5f6a-7b8c-9d0e-1f2a"}}])
    g = MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS, [refused]))
    assert not g.public_hits("I ran it on models/some-model-3-5-9b-ud.gguf again. See 1b2c-3d4e-5f6a-7b8c-9d0e-1f2a.")
    assert g.public_hits("they never found the old boat")


def test_a_link_that_she_pasted_is_her_words():
    link = "https://share.example.com/quillon/private-cabin-booking-near-old-quill-lake"
    for kept in (link, json.dumps({"moves": [{"quote": link}]})):
        g = MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS, [kept]))
        assert g.public_hits(f"See {link} for more.")


def test_a_field_name_and_a_field_that_is_given_twice_count_too():
    g = MeshEdgeGuard(chat=chat_guard([MESSAGE], TOPICS, ['{"my cousin is moving to quillville soon": 1, "quote": "the boat keys fell into the lake", "quote": "x"}']))
    assert g.public_hits("my cousin is moving to Quillville soon") and g.public_hits("the boat keys fell into the lake")
