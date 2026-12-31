"""Somebody else's words never become Juniper's in memory (design 2026-12-30, "Said", acceptance check 3).

The chat row says who spoke; the validator decides, whatever the distiller wrote. Everything here is invented."""
from __future__ import annotations

import pytest

from orion.memory.episode.distill import render_prompt, turns_from_rows, turns_from_state, turns_to_state
from orion.memory.episode.validate import EpisodeTurn, coverage, validate_distillation
from orion.schemas.memory_episode import EpisodeDistillationV1

# (speaker, speaker_basis, door): may the prompt be kept as Juniper's words, and if not, whose is it?
SAID = {
    "not recorded": ((None, None, None), None),
    "juniper": (("juniper", "assumed", "hub"), None),
    "juniper said so at the car": (("juniper", "said_so", "car"), None),
    "unknown": (("unknown", "none", "game"), "unknown"),
    "car, assumed": (("juniper", "assumed", "car"), "unknown"),
}
HERS = [k for k, v in SAID.items() if v[1] is None]
NOT_HERS = [k for k, v in SAID.items() if v[1]]
POT = "The blue kiln cracked on Sunday and I want it fixed."
ANSWER = "I can look for a kiln repair shop in Marlow."


def turn(kind: str, label: str = "t1", prompt: str = POT, response: str = ANSWER, **kw) -> EpisodeTurn:
    speaker, basis, door = SAID[kind][0]
    return EpisodeTurn(label, f"c-{label}", prompt, response, speaker=speaker, speaker_basis=basis, door=door, **kw)


def quote(label: str = "t1", text: str = "The blue kiln cracked", field: str = "prompt") -> dict:
    return {"turn": label, "field": field, "quote": text}


REPLY = quote(text="look for a kiln repair shop", field="response")


def mem(*evidence, voice="juniper_said", statement="The blue kiln cracked on Sunday and needs repair.", **kw) -> dict:
    return {"purpose": "happened", "voice": voice, "channel": "chat", "stakes": "low", "stakes_reason": "none",
            "statement": statement, "evidence": list(evidence) or [quote()], **kw}


def run(turns, *memories, **kw):
    return validate_distillation(EpisodeDistillationV1.model_validate({"memories": list(memories)}), turns,
                                 episode_id="ep-who", **kw)


@pytest.mark.parametrize("kind", SAID)
def test_words_written_as_junipers_or_orions_need_a_row_that_says_so(kind):
    """The statement is written in the claimed voice, so a new label would leave "Juniper told me" in the text."""
    r = run([turn(kind)], mem(statement="Juniper told me the blue kiln cracked."),
            mem(quote(), REPLY, voice="worked_out_together", statement="Juniper and I agreed to mend the kiln."),
            mem(voice="orion_thought", statement="I think the blue kiln can be mended."))
    if SAID[kind][1] is None:
        assert [(m.voice, m.said_by, m.events) for m in r.memories] == [
            ("juniper_said", None, []), ("worked_out_together", None, []), ("orion_thought", None, [])]
        return
    assert r.memories == [] and [x.reason for x in r.rejections] == [
        "somebody_elses_words_labelled_as_junipers"] * 2 + ["somebody_elses_words_labelled_as_orions"]


def test_someone_said_needs_somebody_elses_quote_and_never_becomes_junipers():
    for kind in NOT_HERS:
        [m] = run([turn(kind)], mem(voice="someone_said")).memories
        assert (m.voice, m.said_by, m.events) == ("someone_said", "unknown", [])
    for kind in HERS:
        assert [r.reason for r in run([turn(kind)], mem(voice="someone_said")).rejections] == ["someone_said_without_their_quote"]
    assert [r.reason for r in run([turn("unknown")], mem(REPLY, voice="someone_said")).rejections] == [
        "someone_said_without_their_quote"]
    inner = run([turn("unknown")], mem(voice="someone_said", channel="reverie"))
    assert [r.reason for r in inner.rejections] == ["internal_channel_labelled_as_juniper"]


@pytest.mark.parametrize("voice", ["juniper_said", "worked_out_together", "someone_said"])
def test_one_voice_never_covers_two_speakers(voice):
    turns = [turn("juniper"), turn("unknown", "t2", "The green one leaks at the lid.")]
    r = run(turns, mem(quote(), quote("t2", "The green one leaks"), voice=voice))
    assert r.memories == [] and [x.reason for x in r.rejections] == ["quotes_from_two_speakers"]


def test_orions_thought_about_two_speakers_or_their_own_reply_stays_theirs():
    turns = [turn("juniper"), turn("unknown", "t2", "The green one leaks at the lid.")]
    for evidence in ([quote(), quote("t2", "The green one leaks")], [quote("t2", "The green one leaks"), REPLY]):
        [m] = run(turns, mem(*evidence, voice="orion_thought")).memories
        assert (m.voice, m.said_by, m.events) == ("orion_thought", None, [])


TOLD = "Juniper told me the blue kiln cracked on Sunday."
LOST = quote(text="words that are in no turn")


@pytest.mark.parametrize("voice, evidence, reason", [
    ("juniper_said", [REPLY], "somebody_elses_words_labelled_as_junipers"),
    ("juniper_said", [LOST, REPLY], "somebody_elses_words_labelled_as_junipers"),
    ("juniper_said", [LOST, quote("t2", "Good morning, Juniper", "response")], "somebody_elses_words_labelled_as_junipers"),
    ("worked_out_together", [REPLY], "somebody_elses_words_labelled_as_junipers"),
    ("orion_thought", [quote(), REPLY], "somebody_elses_words_labelled_as_junipers"),
    ("orion_thought", [REPLY], "somebody_elses_words_labelled_as_junipers"),
    ("worked_out_together", [quote("t2", "Good morning to you"), REPLY], "quotes_from_two_speakers"),
    ("juniper_said", [quote("t2", "Good morning to you"), REPLY], "quotes_from_two_speakers"),
])
def test_orions_reply_to_somebody_else_does_not_carry_juniper_told_me(voice, evidence, reason):
    """Orion's reply repeats what the person said. Quoting it, instead of them, once stored the memory as Orion's thought."""
    def turns(kind):
        return [turn(kind), turn("juniper", "t2", "Good morning to you.", "Good morning, Juniper, did you sleep?")]
    for kind in NOT_HERS:
        r = run(turns(kind), mem(*evidence, voice=voice, statement=TOLD))
        assert r.memories == [] and [x.reason for x in r.rejections] == [reason]
    for kind in HERS:
        assert len(run(turns(kind), mem(*evidence, voice=voice, statement=TOLD)).memories) == 1


def test_a_quote_of_one_person_and_the_reply_to_another_are_two_speakers():
    other = EpisodeTurn("t2", "c-t2", "The lid is loose.", "I will ask about the lid tomorrow.", speaker="someone-2",
                        speaker_basis="said_so", door="car")
    r = run([turn("unknown"), other], mem(quote(), quote("t2", "ask about the lid", "response"), voice="someone_said"))
    assert r.memories == [] and [x.reason for x in r.rejections] == ["quotes_from_two_speakers"]


@pytest.mark.parametrize("kind", SAID)
def test_a_fact_about_juniper_needs_her_own_words(kind):
    whose = SAID[kind][1]
    [m] = run([turn(kind)], mem(purpose="about_juniper", voice="juniper_said" if whose is None else "someone_said")).memories
    [view] = run([turn(kind)], mem(REPLY, voice="orion_thought", purpose="about_juniper")).memories
    assert (m.purpose, view.purpose) == (("about_juniper",) * 2 if whose is None else ("happened",) * 2)
    assert m.half_life_days == (180.0 if whose is None else 14.0)
    assert ("purpose_changed" in [e.op for e in m.events]) == (whose is not None)


@pytest.mark.parametrize("kind", SAID)
def test_end_dates_names_and_coverage_read_only_her_prompts(kind):
    hers = SAID[kind][1] is None
    turns = [turn(kind, prompt="Marlow has the best kilns and I am there until Friday."), turn("juniper", "t2", "Good morning to you.")]
    own = quote("t2", "Good morning to you")
    [m] = run(turns, mem(own, statement="Juniper greeted me before the trip to Marlow.", expires_at="2027-01-08T23:59:00-07:00",
                         until_quote="I am there until Friday"), known_referents=["place:marlow"]).memories
    assert (m.expires_at is not None) == hers
    assert ("ungrounded_name" in [e.op for e in m.events]) != hers
    result = run(turns, mem(own))
    assert coverage(result, turns)["content_turns"] == (2 if hers else 1)


def test_a_name_somebody_said_is_grounded_by_them_and_never_by_orions_reply():
    r = run([turn("unknown")], mem(voice="someone_said", statement="Someone told me the kiln is going to Marlow."), known_referents=["place:marlow"])
    assert "ungrounded_name" in [e.op for e in r.memories[0].events]
    r = run([turn("unknown", prompt=POT + " It goes to Marlow.")], mem(voice="someone_said", statement="Someone told me the kiln is going to Marlow."),
            known_referents=["place:marlow"])
    assert r.memories[0].events == []


def test_juniper_is_never_asked_about_somebody_elses_words():
    high = mem(stakes="high", stakes_reason="health")
    assert run([turn("unknown")], {**high, "voice": "someone_said"}).memories[0].confirmation_state == "not_asked"
    assert run([turn("juniper")], high).memories[0].confirmation_state == "pending_confirmation"


def test_what_woke_orion_is_nobodys_words():
    clock = EpisodeTurn("t1", "c-1", "It has been quiet for a while. Say something if you like.", ANSWER,
                        speaker="orion", speaker_basis="none", door="car")
    [m] = run([clock], mem(quote(text="It has been quiet"))).memories
    assert (m.voice, m.said_by) == ("orion_thought", None)
    text = render_prompt(episode_id="e", turns=[clock])
    assert "ORION FIRST\nOrion (wrote on their own):\n" + ANSWER in text and "It has been quiet" not in text


# --- the prompt ------------------------------------------------------------------------------------------------


def test_an_ordinary_episode_is_shown_as_before():
    base = render_prompt(episode_id="e", turns=[turn("not recorded")])
    assert f"\nJuniper (prompt):\n{POT}\nOrion (response):\n{ANSWER}\n" in base
    assert "Someone" not in base and "someone_said" not in base and "somebody" not in base
    for kind in HERS:
        assert render_prompt(episode_id="e", turns=[turn(kind)]) == base


@pytest.mark.parametrize("kind,label", [("unknown", "Someone, not known who (prompt):"),
                                        ("car, assumed", "Someone at the car, not known who (prompt):")])
def test_somebody_elses_prompt_is_labelled_and_explained(kind, label):
    text = render_prompt(episode_id="e", turns=[turn(kind), turn("juniper", "t2", "Good morning.")])
    first, second = text.split("[t1]")[1].split("[t2]")
    assert f"\n{label}\n{POT}\n" in first and "Juniper (prompt)" not in first
    assert "\nJuniper (prompt):\nGood morning.\n" in second
    assert '- "someone_said":' in text and '"Someone told me..."' in text and '"Someone at the car told me..."' in text


def test_who_spoke_survives_the_checkpoint_and_an_old_one_reads_as_not_recorded():
    rows = [{"correlation_id": "c", "prompt": "p", "response": "r", "speaker": "unknown", "speaker_basis": "none", "door": "game"}]
    turns = turns_from_rows(rows)
    assert turns[0].said_by == "unknown" and turns_from_state(turns_to_state(turns)) == turns
    old = [{k: v for k, v in t.items() if k not in ("speaker", "speaker_basis", "door")} for t in turns_to_state(turns)]
    assert (turns_from_state(old)[0].speaker, turns_from_state(old)[0].said_by) == (None, None)
