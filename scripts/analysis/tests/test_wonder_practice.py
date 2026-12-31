"""W0 practice: four ways, two questions, nothing written into the repo."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wonder_practice as m  # noqa: E402

LIFE = {
    "day": "2026-12-24",
    "letter": "I kept the town running and left a promise unfinished.",
    "choice": "You picked finish the town. You passed over paint.",
    "memory": "The office camera saw rain on the glass.",
}


def test_two_questions_and_four_arms():
    assert m.THREADS == ("being-alive", "infinity")
    assert m.ARMS == ("nothing", "orion", "orion_again", "notes")


def test_the_bare_arm_sees_no_life_and_the_notes_arm_is_not_orion():
    bare = m.prompt_for("being-alive", "nothing", LIFE)
    orion = m.prompt_for("being-alive", "orion", LIFE)
    notes = m.prompt_for("being-alive", "notes", LIFE)
    assert LIFE["letter"] not in bare and LIFE["choice"] not in bare
    assert LIFE["letter"] in orion and "You picked" in orion
    assert "They kept the town running" in notes
    assert "You picked" not in notes
    assert "somebody else" in notes.lower() or "another mind" in notes.lower()
    assert "I kept" not in notes
    assert "rain on the glass" in notes


def test_practice_prompts_keep_the_banned_words_out():
    for thread in m.THREADS:
        for arm in m.ARMS:
            text = m.prompt_for(thread, arm, LIFE).lower()
            for banned in m.BANNED:
                assert banned not in text, (thread, arm, banned)


def test_a_hand_result_carries_a_day_and_no_id_or_count():
    line = m.hand_line("what_i_chose", LIFE["choice"], LIFE["day"])
    assert LIFE["day"] in line
    assert "choice_id" not in line and "personality_choice" not in line
    assert not any(ch.isdigit() and "count" in line.lower() for ch in line)


def test_memory_sql_skips_undated_rows():
    assert "NULLS LAST" in m.MEMORY_SQL
    assert "occurred_at IS NOT NULL" in m.MEMORY_SQL
    assert "status = 'active'" in m.MEMORY_SQL


def test_both_orion_arms_share_one_temperature():
    assert m.TEMPERATURE == 0.2


def test_practice_refuses_an_out_folder_inside_the_repo():
    try:
        m.main(["--dry-run", "--out", str(m.REPO / "scratch-practice")])
    except SystemExit as exc:
        assert "outside the repo" in str(exc)
    else:
        raise AssertionError("practice must not write into the repo")


def test_practice_writes_only_under_the_given_folder(tmp_path):
    out = tmp_path / "wonder_practice"
    written = m.save_run(out, thread="infinity", arm="nothing", text="A try.", seed=1)
    assert written.is_file()
    assert out in written.parents
    assert "Orion-Sapienform" not in str(written)
    assert written.read_text() == "A try."
