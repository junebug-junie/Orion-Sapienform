"""Words and lists of The way round (6a, 6b). Made-up examples only."""
from datetime import datetime, timedelta, timezone

from orion.schemas.temporal_self import NOW_LABEL_MAX
from orion.way_round import lists as L
from orion.way_round import words as W
from orion.way_round.holds import ABOUT_HELD_FROM, WORDS_HELD_FROM

T = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)


def test_the_newest_finding_wins_then_the_note_then_that_there_is_none():
    found = [{"run_id": "aaaaaa", "text": "old", "evidence": "x", "written_at": 1},
             {"run_id": "aaaaaa", "text": "The fan is loud at night.", "evidence": "", "written_at": "2026-12-30T00:00:00Z"},
             {"run_id": "bbbbbb", "text": " ", "evidence": "x", "written_at": 9}]
    ended = [{"run_id": "bbbbbb", "continue_note": "Look at the pump next.", "written_at": 1}]
    assert W.run_words("aaaaaa", found, ended) == "it reported (no evidence stored): The fan is loud at night."
    assert W.run_words("bbbbbb", found, ended) == "it noted at its end: Look at the pump next."
    assert W.run_words("cccccc", found, ended) == "no stored sentence"


def test_a_run_id_that_is_not_hex_never_reaches_the_graph():
    assert W.findings_cypher(["x' OR 1=1"]) is None and W.outcomes_cypher([]) is None
    assert "['abc123']" in W.findings_cypher(["abc123", "x' OR 1=1"])


def test_a_memory_says_whose_words_it_is_and_juniper_words_are_never_orions():
    def said(voice, **more):
        return W.memory_words({"statement": "The plant needs water.", "voice": voice, **more})
    assert said("juniper_said").startswith("what Juniper said: ")
    assert said("orion_thought").startswith("my own thought: ")
    assert said("someone_said", said_by="a visitor").startswith("what a visitor said: ")
    assert said("someone_said").startswith("what someone else said: ")
    assert said("a_new_voice").startswith("who said it is not recorded: ")
    assert "my" not in said("juniper_said") and "not confirmed yet" in said("juniper_said", confirmation_state="pending_confirmation")
    assert W.memory_words({"statement": " ", "voice": "orion_thought"}) is None


def test_the_line_is_cut_at_a_word_and_no_words_leaves_it_alone():
    line = W.with_words("curiosity run: tested 1, moved 0, formed 0", "word " * 80)
    assert len(line) <= NOW_LABEL_MAX and line.endswith("word…")
    assert W.with_words("today's line", None) == W.with_words("today's line", "  ") == "today's line"


def test_no_blind_column_and_no_star():
    for sql in (W.RUNS_SQL, W.MEMORIES_SQL, L.HELD_WANT_EVENTS_SQL, W.findings_cypher(["abc123"]), W.outcomes_cypher(["abc123"])):
        assert "*" not in sql and "arm" not in sql.replace("name", "")
    assert WORDS_HELD_FROM == ABOUT_HELD_FROM == {"curiosity", "play"}


def event(want, action="spoke", minute=0, corr="t1", words="to hear the rain", status="active"):
    return {"event_id": f"wantev_{want[-4:]}{minute:08d}", "want_id": want, "action": action, "words": words, "because": "b", "status": status,
            "at": T + timedelta(minutes=minute), "stored_at": T + timedelta(minutes=minute), "turn_corr": corr, "about": [],
            "supersedes_event_id": None if action == "spoke" else f"wantev_{want[-4:]}{minute - 1:08d}", "also_supersedes": []}


def held(*wants):
    from orion.wants.story import held_wants
    events = [e for w in wants for e in (event(w), event(w, "held", 1, corr="t2"))]
    return events, held_wants(events)


def test_the_reading_list_has_ids_and_standing_and_no_block_when_empty():
    beliefs = [{"prior_id": "self:a:b", "claim": "Rain helps.", "confidence": "0.9", "times_tested": 0},
               {"prior_id": "p2", "claim": "Fans hum.", "confidence": 0.5, "times_tested": "2"}, {"prior_id": "", "claim": "x"}]
    _, wants = held("want_aaaaaaaaaaaa")
    text = L.reading_block(beliefs, wants)
    assert text.index("[prior:p2] a belief you hold, tested 2 times: Fans hum.") < text.index("[prior:self:a:b] a belief you hold, not tested yet")
    assert "[want:want_aaaaaaaaaaaa] a want you hold: to hear the rain" in text and "private" in text
    [one] = L.live_beliefs([beliefs[1], {**beliefs[1], "claim": "Fans hum louder.", "times_tested": 5}])
    assert one.times_tested == 5, "a belief stored twice is one belief"
    assert L.reading_block([], []) == "" and len(L.live_beliefs([{**beliefs[1], "prior_id": f"p{i}"} for i in range(30)])) == 6


def test_a_chat_shows_a_want_only_by_a_stored_link():
    events, wants = held("want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb")
    turns = [{"id": "row1", "correlation_id": "t9", "reply_turn_id": None}]
    refs = L.session_refs(turns)
    assert L.chat_wants(events, wants, [], refs) == [] and L.chat_block([]) == ""
    assert [w.want_id for w in L.chat_wants(events, wants, [{"want_id": "want_bbbbbbbbbbbb", "record_ref": "chat_turn:row1"}], refs)] == ["want_bbbbbbbbbbbb"]
    assert len(L.chat_wants(events, wants, [], L.session_refs([{"id": "x", "correlation_id": "t1"}]))) == 2
    assert "context" in L.chat_block(wants)
