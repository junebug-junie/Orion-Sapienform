"""What the sitting says about Orion's last definition: how much is cut, and when it could not be read."""
from orion.curiosity.self_inquiry import SelfDefinition
from orion.curiosity.self_inquiry_prompt import PreviousLivedAnswer, _previous_lived_section, _previous_section


def _text(lines):
    return "\n".join(lines)


def test_a_cut_list_of_citations_says_how_many_are_missing():
    cites = [f"cite {i}" for i in range(10)]
    latest = SelfDefinition(run_id="aaaaaaaaaaaa", text="I am here.", evidence=cites)
    text = _text(_previous_section(latest, count=3))
    assert "cite 7 (and 2 more, not shown here)" in text and "cite 8" not in text
    lived = _text(_previous_lived_section(PreviousLivedAnswer(content="An answer.", evidence=cites[:8])))
    assert "cite 7" in lived and "more, not shown" not in lived


def test_only_a_graph_that_answered_zero_says_nothing_was_written():
    assert "This would be the first" in _text(_previous_section(None, count=0))
    for count, words in ((None, "is not known"), (4, "you have written 4")):
        text = _text(_previous_section(None, count=count))
        assert "could not be read" in text and words in text and "have not written" not in text


def test_a_list_cut_by_the_reader_says_at_least():
    cites = [f"cite {i}" for i in range(24)]  # the readers stop at 24
    text = _text(_previous_section(SelfDefinition(run_id="aaaaaaaaaaaa", text="I am here.", evidence=cites), count=3))
    assert "(and at least 16 more, not shown here)" in text


def test_an_answer_nothing_could_read_is_not_told_as_never_written():
    text = _text(_previous_lived_section(PreviousLivedAnswer(content="", evidence=[], unreadable=True)))
    assert "could not be read" in text and "have not written" not in text
    assert "have not written" in _text(_previous_lived_section(None))
