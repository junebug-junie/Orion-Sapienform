from __future__ import annotations

from orion.embodiment.speech import (
    build_speech_prompt,
    is_injectable,
    is_partner_echo,
    is_self_repeat,
    latest_partner_line,
    partner_echo_overlap,
    should_speak,
)
from orion.schemas.embodiment import WorldPerceptionV1


def _perception_in_convo() -> WorldPerceptionV1:
    return WorldPerceptionV1(
        player_id="orion",
        position={"x": 0.0, "y": 0.0},
        nearby_players=[{"player_id": "p9", "name": "Juniper", "position": {"x": 1.0, "y": 0.0}, "distance": 1.0}],
        active_conversation={
            "conversation_id": "conv1",
            "participants": ["orion", "p9"],
            "messages": [
                {"author": "Juniper", "text": "hey Orion"},
                {"author": "Orion", "text": "hi there"},
                {"author": "Juniper", "text": "how are you?"},
            ],
        },
    )


def test_should_speak_true_when_own_in_active_conversation():
    assert should_speak(_perception_in_convo(), "orion") is True


def test_should_speak_false_when_not_participant():
    p = _perception_in_convo()
    assert should_speak(p, "somebody_else") is False


def test_should_speak_false_when_no_active_conversation():
    p = WorldPerceptionV1(player_id="orion", position={"x": 0.0, "y": 0.0})
    assert should_speak(p, "orion") is False


def test_build_speech_prompt_contains_interlocutor_and_recent_lines():
    prompt = build_speech_prompt(_perception_in_convo(), "orion")
    assert "Juniper" in prompt
    assert "how are you?" in prompt
    assert "Your task is to answer this latest line from Juniper:\nhow are you?" in prompt
    assert "as a real reply to the latest line above" in prompt
    assert "exactly one short spoken line" not in prompt
    assert "Match substance to what they said" in prompt


def test_latest_partner_line_ignores_orion_last_line():
    p = _perception_in_convo()
    p.active_conversation["messages"].append({"author": "Orion", "text": "I am still here."})
    assert latest_partner_line(p, "orion") == "how are you?"


def test_build_speech_prompt_treats_goodbye_as_departure_to_answer():
    p = _perception_in_convo()
    p.active_conversation["messages"].append({"author": "Juniper", "text": "I gotta run, bye."})
    prompt = build_speech_prompt(p, "orion")
    assert "Your task is to answer this latest line from Juniper:\nI gotta run, bye." in prompt
    assert "acknowledge the departure naturally" in prompt


def test_build_speech_prompt_includes_nearby_landmarks_when_present():
    p = _perception_in_convo()
    p.nearby_landmarks = [
        {"name": "campfire", "position": {"x": 2.0, "y": 0.0}, "distance": 2.0},
        {"name": "waterfall", "position": {"x": 5.0, "y": 0.0}, "distance": 5.0},
    ]
    prompt = build_speech_prompt(p, "orion")
    assert "Nearby: campfire, waterfall.\n" in prompt


def test_build_speech_prompt_omits_landmarks_clause_when_empty():
    prompt = build_speech_prompt(_perception_in_convo(), "orion")
    assert "Nearby:" not in prompt


def test_build_speech_prompt_excludes_blocked_landmarks():
    p = _perception_in_convo()
    p.nearby_landmarks = [
        {"name": "campfire", "position": {"x": 2.0, "y": 0.0}, "distance": 2.0, "is_visible": True},
        {"name": "waterfall", "position": {"x": 5.0, "y": 0.0}, "distance": 5.0, "is_visible": False},
    ]
    prompt = build_speech_prompt(p, "orion")
    assert "Nearby: campfire.\n" in prompt
    assert "waterfall" not in prompt


def test_build_speech_prompt_omits_clause_when_all_landmarks_blocked():
    p = _perception_in_convo()
    p.nearby_landmarks = [
        {"name": "waterfall", "position": {"x": 5.0, "y": 0.0}, "distance": 5.0, "is_visible": False},
    ]
    prompt = build_speech_prompt(p, "orion")
    assert "Nearby:" not in prompt


def test_is_injectable_rejects_empty_and_whitespace():
    assert is_injectable("hello") is True
    assert is_injectable("") is False
    assert is_injectable("   \n  ") is False
    assert is_injectable(None) is False  # type: ignore[arg-type]


def test_partner_echo_catches_a_copied_line_and_spares_a_real_answer():
    # Live 2026-12-10: Orion posted Sofia's line back to her word for word.
    p = _perception_in_convo()
    sofia = (
        "The mesh hum is fine, Orion. You don't have to watch the walkway "
        "to keep it steady; that's just how the world works."
    )
    p.active_conversation["messages"] = [{"author": "Sofia", "text": sofia}]
    assert is_partner_echo(sofia, p, "orion") is True
    assert is_partner_echo(
        "The mesh hum is fine. Come sit and tell me something real about your morning.",
        p,
        "orion",
    ) is False
    assert is_self_repeat(sofia, p, "orion") is False


def test_opener_does_not_require_a_nearby_place():
    # Issue #4991: "one concrete thing nearby" made every opener name the
    # same landmark. The Nearby list stays as reference. It is not the subject.
    p = _perception_in_convo()
    p.active_conversation["messages"] = []
    p.nearby_landmarks = [
        {"name": "campfire", "position": {"x": 2.0, "y": 0.0}, "distance": 2.0, "is_visible": True},
    ]
    prompt = build_speech_prompt(p, "orion")
    assert "Say your opening line to Juniper" in prompt
    assert "Nearby: campfire.\n" in prompt
    assert "one concrete" not in prompt
    assert "something you can see nearby" not in prompt
    assert "A nearby place is optional, not the subject." in prompt


def test_partner_echo_posts_a_denial_and_still_drops_a_copy():
    # Issue #5016: inserting "not" scores 6/7, over the 0.7 copy cut.
    p = _perception_in_convo()
    line = "the mesh hum is fine orion"
    p.active_conversation["messages"] = [{"author": "Sofia", "text": line}]
    denial = "the mesh hum is not fine orion"
    assert partner_echo_overlap(denial, p, "orion") >= 0.7
    assert is_partner_echo(denial, p, "orion") is False
    assert is_partner_echo("the mesh hum isn't fine orion", p, "orion") is False
    long_line = "the mesh hum is fine orion today friend"
    p.active_conversation["messages"] = [{"author": "Sofia", "text": long_line}]
    long_denial = "the mesh hum isn't fine orion today friend"
    assert partner_echo_overlap(long_denial, p, "orion") >= 0.7
    assert is_partner_echo(long_denial, p, "orion") is False
    p.active_conversation["messages"] = [{"author": "Sofia", "text": line}]
    assert is_partner_echo(line, p, "orion") is True
    assert is_partner_echo(line + " t", p, "orion") is True
    longer = "i think the mesh hum is fine right now orion"
    p.active_conversation["messages"] = [{"author": "Sofia", "text": longer}]
    assert is_partner_echo(
        "i think the mesh hum is not fine right now orion i checked", p, "orion",
    ) is True
    swapped = "you think the mesh hum is fine now"
    p.active_conversation["messages"] = [
        {"author": "Sofia", "text": "i think the mesh hum is fine now"},
    ]
    assert is_partner_echo(swapped, p, "orion") is True


def test_partner_echo_after_a_question_is_exact_only():
    p = _perception_in_convo()
    p.active_conversation["messages"] = [
        {"author": "Juniper", "text": "Is the bakery door locked tonight?"},
    ]
    assert is_partner_echo("Is the bakery door locked tonight?", p, "orion") is True
    assert is_partner_echo("Yes, the bakery door is locked tonight.", p, "orion") is False


def test_is_self_repeat_detects_exact_orion_line():
    p = _perception_in_convo()
    assert is_self_repeat("hi there", p, "orion") is True
    assert is_self_repeat("Hi there!", p, "orion") is True
    assert is_self_repeat("something new entirely", p, "orion") is False
    assert is_self_repeat("how are you?", p, "orion") is False  # partner line, not own


def test_letterless_replies_are_not_speech():
    # Live 2026-10-29: Orion posted "[]" (an empty structured answer).
    from orion.embodiment.speech import is_injectable

    for junk in ("[]", "{}", "  ", "...", '""', "—", "", None):
        assert not is_injectable(junk), junk
    for line in ("Hi.", "I hear it.", "Já!", "好", "42", "3:15"):
        assert is_injectable(line), line
    # Plumbing errors posted as speech (2026-08-19 class).
    assert not is_injectable("[Error: llamacpp timed out after waiting]")


def test_empty_conversation_gets_an_opener_prompt_not_a_reply_prompt():
    # Live 2026-10-29: "(no partner line yet)" + "reply with an empty string" made the
    # model reason over whether to speak; the reasoning and "[]" were posted.
    p = _perception_in_convo()
    p.active_conversation["messages"] = []
    prompt = build_speech_prompt(p, "orion")
    assert "Say your opening line to Juniper" in prompt
    assert "(no partner line yet)" not in prompt
    assert "answer this latest line" not in prompt
    assert "empty string" not in prompt


def test_reply_prompt_never_offers_an_empty_reply():
    assert "empty string" not in build_speech_prompt(_perception_in_convo(), "orion")


def test_partner_named_orion_is_still_answered():
    # Review 2026-10-29: the name check skipped a partner called "Orion", so Orion
    # sent an opener instead of answering a live question.
    p = _perception_in_convo()
    p.active_conversation["messages"] = [
        {"author": "Orion", "author_id": "p9", "text": "where are you headed?"},
    ]
    assert latest_partner_line(p, "orion") == "where are you headed?"
    assert "Your task is to answer this latest line" in build_speech_prompt(p, "orion")
