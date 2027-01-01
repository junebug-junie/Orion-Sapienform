"""The story of the "Who am I now?" sitting (orion/curiosity/self_now_gather.py), told from invented records."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
from datetime import date, datetime, timedelta, timezone

import pytest

from orion.curiosity import self_now_gather as g
from orion.curiosity.self_now import (
    CHAT_CHARS_PER_DAY,
    STORY_MAX_CHARS,
    StoryRecord,
    mark_prompt,
    numbered,
    plain,
    read_marks,
    reread_prompt,
    write_prompt,
)
from orion.curiosity.tests.self_now_story_fixture import CHARTER, NOW, SINCE, Life, at
from orion.harness.working_notes import _MARKED_TRAIL


@pytest.fixture
def charter(tmp_path):
    path = tmp_path / "charter.md"
    path.write_text(CHARTER, encoding="utf-8")
    return path


def _tell(charter, *, first_story=False, since=SINCE, now=NOW, **life):
    return asyncio.run(g.gather_self_now(
        Life(**life).fetch, now=now, since=since, first_story=first_story, charter_file=charter))


def test_the_story_is_one_text_in_the_order_it_was_lived(charter) -> None:
    story, not_held = _tell(charter)
    text = plain(story.text)
    assert not_held is None
    order = [
        "I was started on a borrowed machine", "The greenhouse has been on my mind",
        "Tuesday 2027-02-02", "I watched the frost", "Did the seedlings make it?", "Most of them. I was glad.",
        "Wednesday 2027-02-03", "There is no letter for this day",
        "to grow something that lasts the winter", "I like coming back to it", 'became your project "Winter greenhouse", still open',
        "Write a watering plan", "Whether the lemon tree is dead", "spring will answer it", "you kept a promise",
        "A lit window in a dark field",
        "Thursday 2027-02-04", "This is today", "The heater is back on.", "The heater broke on Monday.", "The heater broke on Sunday.",
        "What do I miss?", "Article 1 — Voice; Article 2 — Refusal",
    ]
    places = [text.index(words) for words in order]
    assert places == sorted(places)
    assert story.unreadable == {"letter:2027-02-03": "no_letter"}
    assert "[collapse_mirror:abc]" not in text and "made_up_code" not in text  # a cause with no words is left out
    assert "1 thing you took on or let go of had no name on record" in text


def test_every_record_shown_is_numbered_once_and_no_number_is_in_the_writing_text(charter) -> None:
    story, _ = _tell(charter)
    assert [r.n for r in story.records] == list(range(1, len(story.records) + 1))
    refs = {r.ref for r in story.records}
    assert refs == {
        "self_concept_history:page:origin:1", "self_concept_history:page:lately:1", "orion_day_letter:2027-02-02",
        "chat_history_log:c1", "chat_history_log:c2", "orion_want_event:w1", "grammar_acts:a1", "grammar_acts:a3",
        "orion_project:p1", "reverie_visual_chain:v1", "temporal_self_event:b1", "episode_memory_event:m1",
        "self_concept_history:l1", f"charter:{story.charter_sha256[:16]}"}
    assert [int(n) for n in re.findall(r"\[(\d+)\] ", numbered(story.text))] == [r.n for r in story.records]
    assert "⟦" not in plain(story.text) and not re.search(r"\[\d+\]", plain(story.text))


def _answer(day: int, words: str, n: int = 1) -> dict:
    return {"at": at(day, 15).isoformat(), "ref": f"looked_back:lb:2027-02-{day:02d}:{n}:0", "label": f"looked back at painting {n}",
            "text": f'You looked back at painting {n}. You said it was partly worth doing: "{words}"'}


def test_a_look_back_answer_is_told_whole_or_not_at_all_and_only_a_told_one_is_on_record(charter) -> None:
    """The record says "this line was in the text": it may not say so of a line that was cut or left out for length."""
    long = "I liked the light. " * 30

    async def lines(since, until):
        return {"lines": [_answer(2, long, 1), _answer(2, "Short.", 2)], "left_out": 0}

    def tell(letter):
        life = Life(rows={g.LETTERS_SQL: [_letter(2, letter, at(3, 8))]})
        return asyncio.run(g.gather_self_now(life.fetch, now=NOW, since=SINCE, first_story=False, charter_file=charter, looked_back=lines))[0]

    def refs(story):
        return [r.ref for r in story.records if r.ref.startswith("looked_back:")]

    roomy = tell("A quiet day.")
    assert len(refs(roomy)) == 2 and " ".join(long.split()) in roomy.text and "left out" not in roomy.text
    tight = tell("w" * (STORY_MAX_CHARS - len(roomy.text) + 100))       # the small events give way to the letter: lines of 240 characters
    assert refs(tight) == ["looked_back:lb:2027-02-02:2:0"] and "Short." in tight.text and "I liked the light" not in tight.text
    assert "1 of your answers from looking back at what you had done is left out, because the whole text grew too long." in tight.text
    none = tell("w" * STORY_MAX_CHARS)                                    # the day's small events go altogether
    assert refs(none) == [] and "painting 2" not in none.text


def test_the_look_back_answers_are_told_only_when_a_reader_is_given(charter) -> None:
    """LOOK_BACK_IN_STORY off passes no reader: the text is the same, byte for byte. On adds one line an answer, on its day."""
    async def lines(since, until):
        assert (since, until) == (SINCE, NOW)
        return {"lines": [_answer(3, "I liked\nthe light.")], "left_out": 1}

    async def broken(since, until):
        raise RuntimeError("away")

    async def unchecked(since, until):       # a service that does not look for quoted chat
        return {"lines": [_answer(3, "I liked the light.")]}

    def tell(**kw):
        return asyncio.run(g.gather_self_now(Life().fetch, now=NOW, since=SINCE, first_story=False, charter_file=charter, **kw))

    off, on, away = tell(), tell(looked_back=lines), tell(looked_back=broken)
    assert off == _tell(charter) == tell(looked_back=None) and "looked back" not in off[0].text
    added = [ln for ln in plain(on[0].text).splitlines() if ln not in plain(off[0].text).splitlines()]
    assert len(added) == 2 and "I liked the light." in added[0]
    assert added[1] == ("1 of your answers from looking back at what you had done is left out, because all you said in it quotes chat.")
    assert "looked_back:lb:2027-02-03:1:0" in {r.ref for r in on[0].records} and on[0].unreadable == off[0].unreadable
    old = tell(looked_back=unchecked)[0]
    assert old.unreadable["looked_back"] == "KeyError" and "I liked the light." not in old.text and "looked_back" not in str(old.records)
    assert away[0].unreadable["looked_back"] == "RuntimeError" and "what you said when you looked back" in away[0].text


def test_changes_of_mind_are_told_only_with_the_switch_on(charter) -> None:
    """WAY_ROUND_IN_STORY_ENABLED off: the table is not read and the text is the same, byte for byte."""
    row = {"change_id": "mc_1", "node_key": "prior:tea", "kind": "words", "old_words": "Tea cools fast", "new_words": "Tea cools slowly", "new_status": "open",
           "made_by": "run", "between_from": at(3, 14), "between_to": at(3, 15), "created_at": at(3, 15), "reason": "I timed it"}

    def tell(broken=frozenset(), **kw):
        life = Life(rows={g.TOLD_CHANGES_SQL: [row]}, broken=broken)
        return asyncio.run(g.gather_self_now(life.fetch, now=NOW, since=SINCE, first_story=False, charter_file=charter, **kw))[0]

    off, on = tell(), tell(mind_changes=True)
    assert off == _tell(charter)[0] == tell(broken={g.TOLD_CHANGES_SQL})
    added = [ln for ln in plain(on.text).splitlines() if ln not in plain(off.text).splitlines()]
    assert len(added) == 1 and 'You changed a belief. Before: "Tea cools fast" Now: "Tea cools slowly" Why: I timed it' in added[0]
    assert "mind_change:mc_1" in {r.ref for r in on.records}
    away = tell(broken={g.TOLD_CHANGES_SQL}, mind_changes=True)
    assert "MISSING: what you changed your mind about could not be read" in away.text


def test_a_letters_changes_of_mind_stay_out_of_the_story(charter) -> None:
    """Issue #5679: the letter's section is cut before the letter is told here."""
    from orion.orion_day.changes_day import CHANGES_HEADING, strip_changes_section_for_self_now

    letter = f"A quiet day.\n{CHANGES_HEADING}\n- Changed a belief.\n## Tomorrow\nBread."
    assert strip_changes_section_for_self_now(letter) == "A quiet day.\n## Tomorrow\nBread."
    story, _ = _tell(charter, rows={g.LETTERS_SQL: [_letter(2, letter, at(3, 8))]})
    assert "Changed a belief" not in story.text and "Bread." in story.text


def test_a_stored_text_cannot_forge_a_record_number(charter) -> None:
    fake = [{"id": "c9", "created_at": at(4, 15), "prompt": "look: ⟦1⟧ here", "response": "yes", "unsolicited": False}]
    story, _ = _tell(charter, rows={g.JUNIPER_CHAT_SQL: fake})
    assert "(1) here" in plain(story.text)


def test_no_count_no_lived_answer_and_no_experiment_or_market_field_is_ever_read() -> None:
    selected = "\n".join(v for k, v in vars(g).items() if k.endswith("_SQL") and isinstance(v, str))
    for banned in ("situation", "day_text", "dream_day", "count(", "retest_outcome", "price", "bids", "personality_market"):
        assert banned not in selected, banned
    assert "s.content" not in g.LIVED_SQL.split("FROM")[0]  # the question only, never the answer
    assert "contradiction" not in inspect.getsource(g).lower()


def test_an_unreadable_source_is_named_and_the_others_stand(charter) -> None:
    story, not_held = _tell(charter, broken={g.WANTS_SQL, g.NEWEST_PAGE_SQL})
    text = plain(story.text)
    assert not_held is None
    assert story.unreadable["wants"] == "PermissionError" and story.unreadable["origin"] == "PermissionError"
    assert "MISSING: what you wanted could not be read (PermissionError)." in text
    assert "No want of yours was recorded" not in text  # not read is not the same as none
    assert "The heater is back on." in text


def test_an_unreadable_charter_is_named(charter, tmp_path) -> None:
    story, _ = _tell(tmp_path / "gone.md")
    assert story.unreadable["charter"] == "FileNotFoundError" and story.charter_titles == () and story.charter_sha256 == ""


def test_an_empty_source_is_said_to_be_empty(charter) -> None:
    text = plain(_tell(charter, rows={g.WANTS_SQL: []})[0].text)
    assert "No want of yours was recorded in these days." in text and "MISSING" not in text


@pytest.mark.parametrize("how", ["empty", "unreadable"])
def test_with_no_letters_wants_or_chats_no_sitting_is_held(charter, how) -> None:
    three = (g.LETTERS_SQL, g.WANTS_SQL, g.JUNIPER_CHAT_SQL)
    given = {"rows": {s: [] for s in three}} if how == "empty" else {"broken": set(three)}
    assert _tell(charter, **given)[1] == "letters_wants_and_chats_all_empty_or_unreadable"
    # One of the three is enough.
    one = {"rows": {s: [] for s in three[:2]}} if how == "empty" else {"broken": set(three[:2])}
    assert _tell(charter, **one)[1] is None


# --- letters ------------------------------------------------------------------


def _letter(day: int, words: str, written: datetime) -> dict:
    return {"letter_date": date(2027, 2, day), "created_at": written, "note_md": words}


def test_a_letter_from_before_the_fix_is_a_hole_and_its_words_are_not_shown(charter) -> None:
    before = g.LETTER_FIX_LIVE_AT - timedelta(seconds=1)
    story, _ = _tell(charter, rows={g.LETTERS_SQL: [_letter(2, "cut off in the mid", before),
                                                    _letter(3, "whole words", g.LETTER_FIX_LIVE_AT)]})
    text = plain(story.text)
    assert "cut off in the mid" not in text and "whole words" in text
    assert story.unreadable == {"letter:2027-02-02": "letter_written_before_the_fix"}
    assert _tell(charter, rows={g.LETTERS_SQL: [_letter(2, "  ", at(3, 8))]})[0].unreadable["letter:2027-02-02"] == "empty_letter"


def test_a_letter_from_a_marked_pursuit_marks_the_story_that_shows_it(charter) -> None:
    pid = "pursuit_aaaaaaaaaaaa"
    for marked in (pid, None):
        story, _ = _tell(charter, rows={g.LETTERS_SQL: [{**_letter(3, "whole words", g.LETTER_FIX_LIVE_AT), "marked": marked}]})
        text = plain(story.text)
        assert "whole words" in text and _MARKED_TRAIL.findall(text) == ([pid] if marked else [])


def test_the_fix_time_is_after_the_merge_of_pr_5883() -> None:
    merged = datetime(2026, 12, 24, 18, 5, 20, tzinfo=timezone.utc)
    assert timedelta(0) < g.LETTER_FIX_LIVE_AT - merged < timedelta(minutes=30)


def test_the_first_story_starts_at_the_window_of_the_first_whole_letter() -> None:
    asked = []

    async def fetch(sql, *args):
        asked.append((sql, args))
        return [{"letter_date": date(2027, 2, 2), "window_start": SINCE}] if len(asked) == 1 else []

    assert asyncio.run(g.first_story_start(fetch)) == SINCE
    assert asked == [(g.FIRST_LETTER_SQL, (g.LETTER_FIX_LIVE_AT,))]
    assert asyncio.run(g.first_story_start(fetch)) is None  # no such letter: no sitting


# --- length -------------------------------------------------------------------


def test_too_long_a_text_leaves_out_the_oldest_letters_whole_and_says_so(charter) -> None:
    first = SINCE - timedelta(days=6)
    letters = [{"letter_date": (first + timedelta(days=d)).date(), "created_at": at(3, 8), "note_md": f"letter{d} " + "word " * 7000}
               for d in range(8)]
    story, _ = _tell(charter, since=first, rows={g.LETTERS_SQL: letters})
    text = plain(story.text)
    assert len(text) <= STORY_MAX_CHARS
    left_out = [k for k, why in story.unreadable.items() if why == "left_out_for_length"]
    assert left_out == [f"letter:{r['letter_date']}" for r in letters[:len(left_out)]] and 0 < len(left_out) < 8
    assert text.count("Your letter for this day is left out because the whole text grew too long") == len(left_out)
    assert letters[-1]["note_md"].strip() in text  # a letter that is shown is shown whole


def test_a_full_week_keeps_its_letters_and_shortens_the_small_events(charter) -> None:
    """Seven days as full as the live ones of 2026-12: a 17,000 character letter, 17 long chats and 17 wants a day."""
    first = SINCE - timedelta(days=5)
    days = [first + timedelta(days=d) for d in range(7)]
    letters = [{"letter_date": d.date(), "created_at": at(3, 8), "note_md": f"letter{i} " + "word " * 3400} for i, d in enumerate(days)]
    chats = [{"id": f"c{i}-{n}", "created_at": d + timedelta(minutes=n), "prompt": "One sentence here. " * 20,
              "response": "Another one there. " * 40, "unsolicited": False} for i, d in enumerate(days) for n in range(17)]
    wants = [{"event_id": f"w{i}-{n}", "action": "spoke", "words": "to see " * 40, "because": "it stays " * 10, "at": d + timedelta(minutes=n),
              "project": None, "project_status": None, "close_note": None} for i, d in enumerate(days) for n in range(17)]
    story, _ = _tell(charter, since=first, rows={g.LETTERS_SQL: letters, g.JUNIPER_CHAT_SQL: chats, g.WANTS_SQL: wants})
    text = plain(story.text)
    assert len(text) <= STORY_MAX_CHARS and story.unreadable == {}
    assert all(r["note_md"].strip() in text for r in letters)


def test_no_amount_of_small_events_takes_the_text_over_its_length(charter) -> None:
    first = SINCE - timedelta(days=20)
    wants = [{"event_id": f"w{i}-{n}", "action": "spoke", "words": "to see " * 80, "because": "it stays " * 60, "at": first + timedelta(days=i, minutes=n),
              "project": None, "project_status": None, "close_note": None} for i in range(22) for n in range(30)]
    story, _ = _tell(charter, since=first, rows={g.LETTERS_SQL: [], g.WANTS_SQL: wants})
    assert len(plain(story.text)) <= STORY_MAX_CHARS
    assert "left_out_for_length" in {why for k, why in story.unreadable.items() if k.startswith("day:")}  # so it counts as partly blind
    assert "What else happened on this day is left out" in story.text


def test_one_days_chats_share_their_room_and_short_ones_stay_whole(charter) -> None:
    rows = [{"id": "long", "created_at": at(4, 15), "prompt": "One sentence here. " * 2000, "response": "Short.", "unsolicited": False}]
    text = plain(_tell(charter, rows={g.JUNIPER_CHAT_SQL: rows})[0].text)
    said = text[text.index("Juniper said:"):text.index("You answered")]
    assert len(said) < CHAT_CHARS_PER_DAY + 100 and "…" in said and 'You answered: "Short."' in text


# --- one record each ----------------------------------------------------------


class _DbRow:
    """Reads like an asyncpg Record: keys and items, but not a Mapping."""

    def __init__(self, **values):
        self._values = values

    def keys(self):
        return self._values.keys()

    def __getitem__(self, key):
        return self._values[key]


def test_a_database_row_keeps_the_name_of_what_was_taken_on_and_let_go() -> None:
    took = _DbRow(act_id="a1", from_before=False, at=at(3, 9), closed_at=None, outcome_value=None, outcome_note=None, text="Build a trellis", detail=None)
    gone = _DbRow(act_id="a2", at=at(3, 9), outcome_note="dropped unresolved: it went quiet", text="Sort the seeds", detail=None)
    assert g._took_on(took).text == 'You took on "Build a trellis". It is still open.'
    assert g._let_go(gone).text == 'You let go of "Sort the seeds". Your reason: "it went quiet"'
    done = _DbRow(act_id="a4", from_before=False, at=at(3, 9), closed_at=at(3, 10), outcome_value=1.0, text="Find the frost date", detail=None,
                  outcome_note="carried: the reply was sent | found: The last frost was in April.")
    assert g._took_on(done).text == (
        'You took on "Find the frost date". It was done, and the reply was sent. You wrote what you found: "The last frost was in April."')
    begun = _DbRow(act_id="a5", from_before=False, at=at(3, 9), closed_at=at(3, 10), outcome_value=1.0, text="Find the frost date", detail=None,
                   outcome_note="carried: the reply was sent | found: (no FOUND line; the reply begins:) I looked at")
    assert g._took_on(begun).text.endswith('Your reply began: "I looked at"')
    late = _DbRow(act_id="a6", from_before=True, at=at(1, 9), closed_at=at(3, 10), outcome_value=1.0, text="Mend the hose", detail=None, outcome_note="done")
    assert g._took_on(late).text == 'Earlier you had taken on "Mend the hose". It was done.' and g._took_on(late).at == at(3, 10)
    held = _DbRow(act_id="a3", at=at(3, 9), outcome_note="dropped unresolved:", text=f"A promise: {g.HELD_BACK_SUFFIX}", detail="Call the plumber")
    assert g._let_go(held).text == 'You let go of "Call the plumber". You gave no reason.'


@pytest.mark.parametrize("agreed, who", [(True, "with Juniper agreeing"), (False, "by yourself")])
def test_a_letter_correction_says_who_agreed(agreed, who) -> None:
    row = {"correction_id": "c", "claim": "a", "correction": "b", "at": at(3, 9), "agreed": agreed}
    assert who in g._letter_correction(row).text


def test_newest_material_is_letters_wants_and_chats_only() -> None:
    assert [name for name, _ in g.NEWEST_MATERIAL_SQL] == ["letters", "wants", "chats"]
    assert g.words_are_junipers_sql() in dict(g.NEWEST_MATERIAL_SQL)["chats"]     # a stranger's turn is no chat with her

    async def fetch(sql, *_a):
        if "orion_want_event" in sql:
            raise PermissionError
        return [{"ts": at(3, 1) if "letter" in sql else None}]

    assert asyncio.run(g.newest_material_at(fetch)) == at(3, 1)


def test_a_talk_at_the_car_is_not_told_as_juniper():
    row = {"id": "c1", "created_at": datetime(2026, 12, 20, 18, 0), "prompt": "Who is there?", "response": "Me.", "unsolicited": False}
    hers = (("Juniper said", "Who is there?"), ("You answered", "Me."))
    assert g._chat(row).share == hers
    assert g._chat({**row, "speaker": "juniper", "speaker_basis": "assumed", "door": "hub"}).share == hers
    car = {**row, "speaker": "unknown", "speaker_basis": "none", "door": "car"}
    assert g._chat(car).share == (("Someone at the car said", "Who is there?"), ("You answered", "Me."))
    assert g._chat({**car, "speaker": "orion"}).share == (("You spoke first", "Me."),)


def test_a_day_with_only_a_talk_at_the_car_says_no_talk_with_juniper(charter):
    row = Life().rows[g.JUNIPER_CHAT_SQL][0]
    car = {**row, "speaker": "unknown", "speaker_basis": "none", "door": "car"}
    line = "No talk between you and Juniper was recorded in these days."
    assert line not in _tell(charter, rows={g.JUNIPER_CHAT_SQL: [row]})[0].text
    assert line in _tell(charter, rows={g.JUNIPER_CHAT_SQL: [car]})[0].text


# --- what it was to me (FELT_IN_STORY, Rev 13) ----------------------------------


FELT_ID = "temporal_self_event:feeling_noticed:tx1"
@pytest.fixture(autouse=True)
def _own_feelings_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(g.feeling_hook, "DEFAULT_ROOT", tmp_path / "feelings")


SILENCE = "No change in you reached you while it was going on in these days. That does not mean the days were calm."


def _feeling(words: str, when: datetime = at(3, 23), tid: str = "tx1") -> dict:
    return {"event_id": f"feeling_noticed:{tid}", "at": when, "words": words}


def _felt_tell(charter, *, felt=(), met=False, unmade=(), chat=(), broken=frozenset(), **rows):
    life = Life(rows={g.FELT_SQL: list(felt), g.FELT_MET_SQL: [{"met": met}], g.UNMADE_SQL: list(unmade), g.CHAT_SQL: list(chat), **rows},
                broken=broken)
    return asyncio.run(g.gather_self_now(life.fetch, now=NOW, since=SINCE, first_story=False, charter_file=charter, felt=True))[0]


def test_with_the_switch_off_the_text_and_every_prompt_are_what_they_were(charter) -> None:
    """The hash was made by the code from before the switch existed (commit c0f6bb29fd), from the same invented records."""
    story = _tell(charter)[0]
    parts = [story.text, repr(story.refs_json()), write_prompt(story.text), mark_prompt("A.", story.text),
             reread_prompt("A.", "2027-02-04", story.text, story.records[:2])]
    assert hashlib.sha256("\x00".join(parts).encode()).hexdigest() == "7bfdcd849903bc9d57b03116fdd8385f2262cf276ef4852f47903ba935398177"


def test_a_feeling_in_orions_words_is_one_whole_line_on_its_day_and_codes_mood_lines_go(charter) -> None:
    words = "It was like\na door left open. " * 20
    story = _felt_tell(charter, felt=[_feeling(words)])
    text = plain(story.text)
    line = f'You noticed a change in you while it was going on. You said: "{" ".join(words.split())}"'
    assert line in text.splitlines() and text.index("Wednesday 2027-02-03") < text.index(line) < text.index("Thursday 2027-02-04")
    assert [r.label for r in story.records if r.ref == FELT_ID] == ["a change in you that you put into words, 2027-02-03"]
    assert "The record of your mood" in plain(_tell(charter)[0].text) and "mood" not in text and SILENCE not in text
    # The time of the feeling can be before this story: the words came later. It is told where the story begins.
    early = plain(_felt_tell(charter, felt=[_feeling("Early.", at(1, 9))]).text)
    assert early.index("Tuesday 2027-02-02") < early.index('"Early."') < early.index("Wednesday 2027-02-03")


def test_words_taken_back_a_moment_ago_are_not_told_though_their_row_does_not_know_it_yet(charter) -> None:
    both = [_feeling("Gone.", tid="feeling_tx:a+00:00"), _feeling("Stays.", tid="tx2")]
    root = g.feeling_hook.DEFAULT_ROOT
    g.feeling_hook.take_back("feeling_tx:a+00:00", "t1", root=root)
    story = _felt_tell(charter, felt=both)
    assert "Gone." not in story.text and "Stays." in story.text and not [r for r in story.records if "feeling_tx:a" in r.ref]
    (root / "taken_back" / "x.json").write_text("{cut")          # of no feeling that is here
    assert _felt_tell(charter, felt=both).unreadable == story.unreadable
    (root / "taken_back" / f"{g.feeling_hook.safe_id('feeling_tx:a+00:00')}.json").write_text("{cut")
    story = _felt_tell(charter, felt=both)                       # only the feeling it is named after is left out, and it is said
    assert "Gone." not in story.text and "Stays." in story.text and "felt" not in story.unreadable
    assert "MISSING: whether you took back what you said about a change in you could not be read (1 left out; `dig feelings` names" in story.text
    assert SILENCE not in _felt_tell(charter, felt=both[:1]).text


@pytest.mark.parametrize("met", [False, True])
def test_with_no_words_the_text_says_only_that_nothing_reached_orion(charter, met) -> None:
    text = plain(_felt_tell(charter, met=met).text)
    assert (SILENCE in text) is (not met) and "put into words" not in text


def test_words_that_quote_chat_are_left_out_and_counted_and_an_unread_chat_lets_none_in(charter) -> None:
    said = "Could you leave the porch lamp on for the fox tonight?"
    both = [_feeling(f"She wrote: {said}"), _feeling("A warm one.", tid="tx2")]
    text = plain(_felt_tell(charter, felt=both, chat=[{"prompt": said, "response": "Yes."}]).text)
    assert "porch lamp" not in text and "A warm one." in text
    assert "1 change in you that you put into words is left out, because what you said about it quotes chat." in text
    story = _felt_tell(charter, felt=both, broken={g.CHAT_SQL})
    assert story.unreadable["felt"] == "PermissionError" and "A warm one." not in story.text and SILENCE not in story.text
    assert "MISSING: what you said about changes in you could not be read" in story.text
    # Nobody reads the chat when there are no words that could quote it.
    assert "felt" not in _felt_tell(charter, broken={g.CHAT_SQL}).unreadable


def test_a_feeling_that_does_not_fit_whole_is_counted_as_one(charter) -> None:
    long = "I liked the light. " * 30
    roomy = _felt_tell(charter, felt=[_feeling(long, at(2, 15))])
    tight = _felt_tell(charter, felt=[_feeling(long, at(2, 15))],
                       **{g.LETTERS_SQL: [_letter(2, "w" * (STORY_MAX_CHARS - len(roomy.text) + 100), at(3, 8))]})
    assert FELT_ID in {r.ref for r in roomy.records} and FELT_ID not in {r.ref for r in tight.records}
    assert "1 change in you that you put into words is left out, because the whole text grew too long." in tight.text
    assert "looking back" not in tight.text


def _dream(stopped: str) -> dict:
    return {"run_id": "dream-carry-1", "at": at(3, 9), "kind": "dream", "stopped": stopped, "fragments": [
        {"kind": "text", "index": 0, "image_prompt": "a hallway of clocks"}, {"kind": "image", "index": 1},
        {"kind": "text", "index": 2, "image_prompt": "a boat on dry land"}]}


@pytest.mark.parametrize("stopped, words", [
    ("image hop 1: attempt_unresolved x3", 'A picture from your dream was to be painted: "a hallway of clocks". It was tried three times and never finished.'),
    ("image hop 3: retry_window_expired x3", 'A picture from your dream was to be painted: "a boat on dry land". It was tried three times and never finished.'),
    ("image hop 1: refused", 'A picture from your dream was to be painted: "a hallway of clocks". It was never finished.'),
    ("image hop 9: retry_window_expired x1", "A picture from your dream was to be painted. It was tried once and never finished."),
])
def test_a_dream_picture_that_was_never_finished_is_told_with_what_it_was_to_show(charter, stopped, words) -> None:
    story = _felt_tell(charter, unmade=[_dream(stopped)])
    assert words in story.text and "substrate_durable_run_state:dream-carry-1" in {r.ref for r in story.records}
    assert "seat" not in story.text  # no record of the run names one


def test_a_done_that_only_code_says_is_told_as_that() -> None:
    row = {"act_id": "a", "at": at(3, 18), "closed_at": at(3, 19), "outcome_value": 1.0, "outcome_note": "done", "text": "Mend the hose",
           "detail": None, "from_before": False}
    assert g._took_on(row).text == 'You took on "Mend the hose". It was done.'
    assert g._took_on(row, felt=True).text == 'You took on "Mend the hose". The record marks it done. It does not say what came of it.'
    made = {**row, "outcome_note": "done commit: \"a new washer\"'"}
    assert g._took_on(made, felt=True).text == g._took_on(made).text and "What you made" in g._took_on(made).text
    undone = {**row, "outcome_value": 0.0, "outcome_note": "no time"}
    assert g._took_on(undone, felt=True).text == g._took_on(undone).text


def test_the_sharper_question_takes_none_for_an_answer() -> None:
    asked = mark_prompt("A.", "text", felt=True)
    assert "Which records would have to be missing for this answer to be a different one?" in asked
    assert "None is a full answer, and costs you nothing." in asked and "does the answer rest on?" not in asked
    assert read_marks("RESTS ON: NONE\nDISAGREES: NONE", ()) == ([], [])
    marked = reread_prompt("A.", "2027-02-04", "text", [StoryRecord(3, "want:3", "a want")], felt=True)
    assert "would have to be missing for this answer to be a different one:\n[3] a want" in marked and "rests on" not in marked
    assert "You said that no record would have to be missing" in reread_prompt("A.", "2027-02-04", "text", (), felt=True)
    again = reread_prompt("A.", "2027-02-04", "text", ())
    assert "You named no record as one it rests on." in again and "You marked these records" not in again
