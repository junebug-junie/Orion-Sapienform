"""Words Juniper brought from other people never become hers in memory, and her own words around them stay hers.

Design 2026-12-30, "Said", acceptance checks 3 and 4. Every row is invented."""
from __future__ import annotations

import pytest

from orion.memory.episode.distill import render_prompt, turns_from_rows, turns_from_state, turns_to_state
from orion.memory.episode.tests.test_who_said import mem, quote, run
from orion.memory.episode.validate import coverage
from orion.memory.pages.lately import sources_from_rows
from orion.schemas.carried import carried_from_page

HERS = "I planted two pear trees last week. What do you make of this thread?"
PEAR, FIG, SUM = "Pears rot from the inside in Marlow.", "Figs are the better tree.", "They all agree that frost is the problem."
CARRIED = carried_from_page({"parts": [
    {"platform": "reddit", "handle": "pear_fan", "words": "own", "text": PEAR},
    {"platform": "reddit", "handle": "fig_tree", "words": "own", "text": FIG},
    {"platform": "reddit", "handle": "frosty", "words": "summary", "text": SUM}]}, own_words=HERS).model_dump(mode="json")
ROWS = [{"correlation_id": "c-1", "prompt": HERS, "response": "They say pears rot in Marlow. I would keep your trees.",
         "created_at": "2026-12-31T09:00:00+00:00", "speaker": "juniper", "speaker_basis": "assumed", "door": "hub", "carried": CARRIED},
        {"correlation_id": "c-2", "prompt": "Good, I will keep them.", "response": "Good.", "created_at": "2026-12-31T09:05:00+00:00",
         "speaker": "juniper", "speaker_basis": "assumed", "door": "hub", "carried": None}]
TURNS = turns_from_state(turns_to_state(turns_from_rows(ROWS)))
THEIR = quote("t1.1", "Pears rot from the inside")
OWN = quote("t1", "I planted two pear trees")
REPLY = quote("t1", "They say pears rot in Marlow", "response")


def test_each_part_is_a_turn_of_its_own_speaker_beside_hers():
    assert [(t.label, t.correlation_id, t.said_by, t.speaker_basis, t.prompt, t.response == "") for t in TURNS] == [
        ("t1", "c-1", None, "assumed", HERS, False), ("t1.1", "c-1", "reddit:pear_fan", "carrier_said", PEAR, True),
        ("t1.2", "c-1", "reddit:fig_tree", "carrier_said", FIG, True),
        ("t1.3", "c-1", "unknown", "none", SUM, True),        # a summary is not known to be anybody's words
        ("t2", "c-2", None, "assumed", "Good, I will keep them.", False)]


def test_the_distiller_is_told_who_said_each_part():
    prompt = render_prompt(episode_id="e", turns=TURNS).split("=== EPISODE ===")
    assert "words of other people that Juniper brought" in prompt[0] and "Use this voice" not in prompt[1]
    shown = prompt[1]
    assert "BROUGHT BY JUNIPER\nSomebody else, reddit:pear_fan (their exact words) (prompt):\n" + PEAR in shown
    assert "reddit:frosty (a summary, not their exact words)" in shown
    assert shown.count("Juniper (prompt):") == 2 and shown.count("Orion (response):") == 2 and "ORION FIRST" not in shown
    plain = render_prompt(episode_id="e", turns=turns_from_rows([{**ROWS[0], "carried": None}]))
    assert "brought" not in plain.lower()


def test_a_part_is_kept_as_its_speakers_and_never_as_junipers_or_orions():
    kept = run(TURNS, mem(THEIR, voice="someone_said", statement="Juniper showed me a comment by reddit:pear_fan, who says pears rot in Marlow."),
               mem(OWN, statement="Juniper told me she planted two pear trees.", purpose="about_juniper"))
    assert [(m.voice, m.said_by, m.purpose) for m in kept.memories] == [
        ("someone_said", "reddit:pear_fan", "happened"), ("juniper_said", None, "about_juniper")]
    assert [e.source_kind for m in kept.memories for e in m.evidence] == ["chat_carried", "chat_prompt"]
    assert not [e for m in kept.memories for e in m.events if e.op == "ungrounded_name"]
    wrong = run(TURNS, mem(THEIR, statement="Juniper told me pears rot."), mem(THEIR, voice="orion_thought", statement="I think pears rot."),
                mem(OWN, THEIR, statement="Juniper says her pears rot from the inside."),
                mem(THEIR, quote("t1.2", "Figs are the better tree"), voice="someone_said", statement="Someone told me figs beat rotten pears."),
                mem(THEIR, REPLY, voice="worked_out_together", statement="Juniper and I worked out that pears rot."))
    assert wrong.memories == [] and len(wrong.rejections) == 5


@pytest.mark.parametrize("voice, statement, kept", [
    # The reply repeats what the thread said, so without words of hers it cannot carry "Juniper told me".
    ("juniper_said", "Juniper told me that pears rot in Marlow.", False),
    ("orion_thought", "Juniper believes that pears rot in Marlow.", False),
    ("orion_thought", "I told her what the thread said about pears.", True)])
def test_the_reply_to_a_thread_does_not_put_its_words_in_junipers_mouth(voice, statement, kept):
    assert bool(run(TURNS, mem(REPLY, voice=voice, statement=statement)).memories) is kept
    # The same reply without a thread keeps today's behavior.
    assert run(turns_from_rows([{**ROWS[0], "carried": None}]), mem(REPLY, voice=voice, statement=statement)).memories


def test_quoting_a_part_does_not_count_as_remembering_her_message():
    kept = run(TURNS, mem(THEIR, voice="someone_said", statement="Someone on Reddit told me that pears rot."))
    assert coverage(kept, TURNS) == {"content_turns": 2, "cited_turns": 0, "coverage": 0.0}


def test_the_lately_page_shows_the_parts_and_pins_only_her_words():
    [src] = sources_from_rows([], [{**ROWS[0], "record_id": "r"}])
    assert src.text.startswith(f"Juniper said: {HERS}\nJuniper brought these words") and f"> {PEAR}" in src.text
    assert PEAR not in str(src.juniper_words) and "pear trees" in str(src.juniper_words)
