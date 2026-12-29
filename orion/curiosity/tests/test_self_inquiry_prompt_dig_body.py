"""Self Atlas replacement, Patch A: the records section points at the live dig kit first."""
from orion.curiosity.self_inquiry import (
    RETIRED_STANDING_QUESTION,
    STANDING_QUESTION,
    LedgerRow,
    SelfDefinition,
    body_self_definition_count_cypher,
    latest_body_self_definition_cypher,
)
from orion.curiosity.self_inquiry_prompt import (
    DIG_AS_ONE_COMMANDS,
    DIG_BODY_COMMANDS,
    DIG_BODY_LEAD_ANATOMY,
    DIG_BODY_LEAD_LIVED,
    build_self_inquiry_prompt,
)
from orion.curiosity.self_question_pool import SelfQuestion

RUN = "abcd12"


def _q(family: str) -> SelfQuestion:
    return SelfQuestion(
        question_id="lived.who_matters" if family == "lived" else "anatomy.as_one",
        text="Who are the most important people to me, and why?" if family == "lived" else STANDING_QUESTION,
        family=family,
        pinned=False,
        minted_by="juniper",
        status="open",
        ask_count=0,
        last_asked_at=None,
    )


def _text(**over) -> str:
    kwargs = dict(question=None, run_id=RUN, graph_enabled=False, repo_root="/repo")
    kwargs.update(over)
    return build_self_inquiry_prompt(**kwargs)


def test_records_section_renders_the_dig_body_paragraph() -> None:
    text = _text()
    assert DIG_BODY_LEAD_ANATOMY in text
    for line in DIG_AS_ONE_COMMANDS:
        assert line in text
    lived = _text(question=_q("lived"))
    for line in DIG_BODY_COMMANDS:
        assert line in lived
    assert "python -m orion.dig" not in text, "always -P: plain -m runs the sandbox copy"


def test_dig_tools_come_before_the_raw_repo_pointer_inside_the_records_section() -> None:
    text = _text()
    records = text.index("WHERE THE RECORDS ARE")
    dig = text.index("python -P -m orion.dig body", records)
    repo = text.index("/repo/", records)
    assert records < dig < repo
    assert "README" in text[repo - 200:repo + 200], "raw-repo pointer is kept"


def test_anatomy_run_is_told_to_start_with_its_body() -> None:
    text = _text(question=_q("anatomy"), graph_enabled=True)
    assert DIG_BODY_LEAD_ANATOMY in text and DIG_BODY_LEAD_LIVED not in text
    assert "2. Look: follow one real thing that happened through your body" in text
    # Write first, then look: the MERGE instruction still precedes the dig pointer.
    assert text.index("YOUR FIRST TOOL CALL") < text.index("python -P -m orion.dig body")


def test_the_body_question_starts_from_what_the_parts_did_and_not_from_a_count() -> None:
    """163 sittings started at the map and came back with a parts count (Juniper, 2026-12-29)."""
    # With the ledger and the cameras, as Hub sends them: both sections named the inventory too.
    text = _text(question=_q("anatomy"), graph_enabled=True, senses=["your office camera"],
                 ledger=[LedgerRow("self_knowledge_items", 9, "2026-11-01T00:00:00+00:00")])
    assert "self_knowledge_items" in text and "YOUR EYES" in text
    assert text.index("orion.dig organs <YYYY-MM-DD, yesterday>") < text.index("orion.dig body   ")
    assert "How many parts you have is not the answer" in text
    assert 's.text = "<how my body lives as one, in my own words>"' in text and "{words}" not in text
    assert "what you are made of" not in text and "inventory now" not in text
    assert "How many parts you have" not in _text(question=_q("lived"), graph_enabled=True)


def test_another_question_about_the_body_is_not_told_it_is_this_one() -> None:
    other = SelfQuestion("anatomy.reverie.body_change.x", "Why did my left camera go quiet?", "anatomy", False,
                         "orion", "open", 0, None)
    text = _text(question=other, graph_enabled=True, definition_count=2,
                 latest=SelfDefinition("000000aaaaaa", "My eye feeds my memory.", ["x"]))
    assert "How many parts you have" not in text and "lives as one" not in text
    assert "My eye feeds my memory." not in text, "the answer to one question is not the one to revise for another"
    assert RETIRED_STANDING_QUESTION not in text


def test_the_answer_to_revise_is_read_only_from_this_question() -> None:
    for cypher in (latest_body_self_definition_cypher(["abcdef123456"]), body_self_definition_count_cypher()):
        assert "s.question_id = 'anatomy.as_one'" in cypher


def test_the_first_answer_is_not_handed_the_old_question_s_answer() -> None:
    text = _text(graph_enabled=True, definition_count=0)
    assert "You have not answered this question before" in text
    assert "there is nothing to revise" in text and RETIRED_STANDING_QUESTION in text


def test_lived_run_gets_the_body_as_an_option_not_the_first_stop() -> None:
    text = _text(question=_q("lived"), graph_enabled=True)
    assert DIG_BODY_LEAD_LIVED in text and DIG_BODY_LEAD_ANATOMY not in text
    assert "python -P -m orion.dig body" in text
    assert "2. Look: records, repo, your graph." in text


def test_self_inquiry_names_field_notes_and_says_run_help_first_once() -> None:
    from orion.curiosity.kickoff_prompt import DIG_HELP_FIRST

    for text in (_text(), _text(question=_q("lived"), graph_enabled=True)):
        assert "python -P -m orion.dig field-notes 7" in text
        assert text.count(DIG_HELP_FIRST) == 1, "help-first said once, not again in the access section"
        assert "lists the rest" not in text
        assert "python -P -m orion.dig history 7" not in text, "the kickoff block stays out of self-inquiry"


def test_a_question_asked_before_with_no_answer_found_is_not_called_new() -> None:
    from dataclasses import replace

    from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
    from orion.curiosity.self_question_pool import load_seed_questions

    body = next(q for q in load_seed_questions() if q.question_id == "anatomy.as_one")
    new = build_self_inquiry_prompt(question=body, definition_count=0, run_id="0dd0ab0de001")
    again = build_self_inquiry_prompt(question=replace(body, ask_count=2), definition_count=0, run_id="0dd0ab0de001")
    assert "You have not answered this question before" in new
    assert "You have not answered this question before" not in again
    assert "asked this question before, but no answer of yours to it was found" in again
