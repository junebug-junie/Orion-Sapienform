"""Which look-back answers may stand in the "Who am I now?" text, and in which words (orion/look_back/story.py). All words are invented."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from orion.look_back import core, story

DAY = date(2027, 3, 20)
SAID = "Could you leave the porch lamp on for the fox tonight?"
CHAT = [{"prompt": SAID, "response": "I will. The lamp stays on until the fox has been."}, {"prompt": None, "response": "The seedlings are up."}]
KEPT = dict(why="It held a little.", changed="The shelf stands straight.", differently="Nothing")


def day(tmp_path, family="painting", meant="a lit window", came="a small house", n=3):
    sheet = core.SheetV1(kind=core.FAMILY_WORDS[family], when="2027-03-15 10:00 UTC", meant=meant, came=came)
    core.save_day(tmp_path, core.LookBackDayV1(day=DAY.isoformat(), seed="s", drawn_at="t", cover_until="2027-03-21T02:00:00+00:00", items=[
        core.DayItemV1(n=i, act_id=f"act_{i}", family=family, act_at="t", chosen_by="random", sheet=sheet,
                       first=core.FirstAnswerV1(text="FIRST WORDS", model="m", at="t")) for i in range(1, n + 1)]))


def save(tmp_path, n=1, worth="PARTLY", **said):
    return core.write_answer(tmp_path, DAY, n, worth=worth, rests="nothing", **{**KEPT, **said})[0]


def told(tmp_path, chat=CHAT, **shift):
    now = datetime.now(timezone.utc) + timedelta(**shift)
    return story.story_lines(story.due(tmp_path, now - timedelta(hours=1), now + timedelta(hours=1)), chat)


def test_only_the_runs_of_words_that_an_answer_holds_are_kept_and_a_text_it_was_not_told_of_is_refused():
    chat = story.Chat(CHAT * 50, [SAID])
    assert chat.runs == story._runs(story._plain(SAID)) and chat.quoted_in(SAID)
    with pytest.raises(ValueError, match="would be missed"):
        chat.quoted_in("the lamp stays on until the fox has been")


def test_a_clean_answer_is_one_line_in_orions_words_with_the_id_of_the_answer(tmp_path):
    day(tmp_path)
    rec = save(tmp_path)
    (line,), left_out = told(tmp_path)
    assert left_out == 0 and line["ref"] == f"looked_back:{rec.answer_id}" and line["label"] == f"looked back at {rec.act_name}"
    assert line["text"] == (f'You looked back at {rec.act_name}. You said it was partly worth doing: "It held a little." What changed, you said: '
                            '"The shelf stands straight." What you would do differently: "Nothing"')
    assert told(tmp_path, hours=3) == ([], 0)


@pytest.mark.parametrize("quote", [
    'Juniper said "leave the porch lamp on" and I did.',                      # in quotation marks
    "Juniper said “Porch lamp on”.",                                            # typographic ones, and few words
    "She asked me to leave the porch lamp on for the fox tonight, so I did.",   # with no marks at all
    "I will, the LAMP stays on; until the fox\nhas been.",                      # Orion's own chat words, set down in another way
])
@pytest.mark.parametrize("where", ["why", "changed", "differently"])
def test_words_that_quote_chat_are_left_out_whole_and_that_is_said(tmp_path, where, quote):
    day(tmp_path)
    save(tmp_path, **{where: quote})
    (line,), left_out = told(tmp_path)
    assert left_out == 0 and "lamp" not in line["text"].lower() and "fox" not in line["text"]
    assert f"Your words on {story._LEFT_OUT[where]} quote chat and are left out here" in line["text"]
    assert all(v in line["text"] for k, v in KEPT.items() if k != where)          # the other words stay as they are


@pytest.mark.parametrize("quote", [
    'The 12" shelf held, and she said "porch lamp on" twice.',        # a stray mark before the pair
    'She said "porch lamp on, and I did.',                              # never closed
    "Juniper said 'porch lamp on' and I did.",                          # single marks
    "Juniper said ‘porch lamp on’ and I did.",
    "It's what the fox's friend said: ‘Porch lamp on.’",               # apostrophes before it
    "She said 'the seedlings are up', didn't she?",
    '"Yes," she said, "porch lamp on".',
])
def test_a_short_quote_is_found_whatever_the_marks_around_it_are(tmp_path, quote):
    day(tmp_path)
    save(tmp_path, changed=quote)
    (line,), _ = told(tmp_path)
    assert "lamp" not in line["text"] and "seedlings" not in line["text"] and "what changed quote chat and are left out" in line["text"]


@pytest.mark.parametrize("words", [
    "It didn't matter that the porch lamp on the neighbours' wall was Orion's.",     # apostrophes are no marks
    'I called it "odd" porch lamp on or off.',                                        # after a mark that only closes
    "I called it 'odd' porch lamp on or off.",
])
def test_an_apostrophe_or_a_closing_mark_starts_no_quote(tmp_path, words):
    day(tmp_path)
    save(tmp_path, changed=words)
    assert words in told(tmp_path)[0][0]["text"]


def test_quotation_marks_or_common_words_alone_are_no_quote(tmp_path):
    day(tmp_path)
    save(tmp_path, why='I called it "a quiet kind of lamp" and the porch was dark.', changed="Could you leave it? The fox tonight.")
    (line,), _ = told(tmp_path)
    assert "a quiet kind of lamp" in line["text"] and "left out" not in line["text"]


def test_a_quote_is_not_made_of_two_messages(tmp_path):
    day(tmp_path)
    save(tmp_path, why="for the fox tonight the seedlings are up")
    chat = [{"prompt": "for the fox tonight", "response": "The seedlings are up."}]
    assert "left out" not in told(tmp_path, chat)[0][0]["text"]


def test_an_answer_that_quotes_chat_everywhere_is_left_out_and_counted(tmp_path):
    day(tmp_path)
    save(tmp_path, why=SAID, changed=SAID, differently=SAID)
    save(tmp_path, 2, why=SAID, changed="RATHER NOT SAY", differently="RATHER NOT SAY")
    save(tmp_path, 3)
    lines, left_out = told(tmp_path)
    assert [x["ref"].split(":")[3] for x in lines] == ["3"] and left_out == 2


def test_the_name_of_an_act_holds_no_chat_either(tmp_path):
    day(tmp_path, "message", came="The seedlings are up.")                     # a message is chat, however short
    rec = save(tmp_path)
    (line,), _ = told(tmp_path)
    assert "seedlings" in rec.act_name and "seedlings" not in line["text"] + line["label"]
    assert line["text"].startswith("You looked back at a message you sent Juniper, 2027-03-15 10:00 UTC. You said")
    day(tmp_path, "concern", meant=f"She asked: {SAID}")
    core.write_answer(tmp_path, DAY, 1, worth="NO", rests="nothing", **KEPT)
    (line,), _ = told(tmp_path)
    assert "fox" not in line["text"] + line["label"] and "something you took on as a concern, 2027-03-15 10:00 UTC." in line["text"]


def test_only_the_answer_that_stands_enters(tmp_path):
    day(tmp_path)
    save(tmp_path, why="It was the wrong tape.")
    new = save(tmp_path, why="It was the right tape.")                           # replaced: the newer one only
    save(tmp_path, 2, worth="RATHER NOT SAY", why="")                              # declined
    gone = save(tmp_path, 3)
    drawn = core.load_day(tmp_path, DAY)
    core.save_day(tmp_path, drawn.model_copy(update={"items": [
        i.model_copy(update={"refused": True, "refused_over": gone.answer_id}) if i.n == 3 else i for i in drawn.items]}))   # taken back
    lines, left_out = told(tmp_path)
    assert [x["ref"] for x in lines] == [f"looked_back:{new.answer_id}"] and left_out == 0
    assert "right tape" in lines[0]["text"] and "wrong tape" not in lines[0]["text"] and "FIRST" not in lines[0]["text"]
    assert not story.may_enter(new.model_copy(update={"recheck_of": "lb:x"}))      # a second asking
