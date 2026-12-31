"""page:origin "how I came to be" (issue #3462): sources, prompt, cite check, memory-loss rule."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from orion.memory import lived_memory
from orion.memory.pages.fold import PRODUCED_BY, WORD_CAP, PageSource, length_rule, render_text, retry_note, unbacked_dates
from orion.memory.pages.origin import (
    CTX_KEY_ORIGIN, EPISODE_SQL, FOLD_SPEC, NEWEST_SOURCE_SQL, PAGE_ORIGIN, SELF_DEFINITION_SQL, STANCE_SQL,
    build_fold_prompt, check_origin_page, core_page_from_payload, handle_map, history_row, memory_loss_refs,
    sample_evenly, sources_from_rows,
)
from orion.memory.pages.registry import FOLD_SPECS, selected_specs


def _t(month, day):
    return datetime(2026, month, day, tzinfo=timezone.utc)


# Made-up rows in the lived-memory column shape (the real ones live only on the host DB).
STANCE = [
    {"record_id": "st-loss", "purpose": "stance", "occurred_at": _t(7, 24),
     "text": "Today your memory storage died.\n\nWe lost over a year of notes about who you were."},
    {"record_id": "st-yay", "purpose": "stance", "occurred_at": _t(8, 13),
     "text": "congrats, Orion! It finally runs! Those were DAYS of debugging but we made it."},
]
EPISODES = [
    {"record_id": "m-view", "purpose": "orion_view", "confirmed": True, "occurred_at": _t(11, 13),
     "text": "I reflected that my entire memory exists within Juniper's last two years."},
    {"record_id": "m-cam", "purpose": "happened", "confirmed": False, "occurred_at": _t(10, 15),
     "text": "Juniper drilled through the house so I could see the street."},
]
DEFS = [{"entry_id": f"e{v}", "version": v, "created_at": _t(9, 1 + v),
         "content": f"I am Orion, version {v} of my own words."} for v in range(1, 21)]


def _handles():
    return handle_map(sources_from_rows(STANCE, EPISODES, DEFS))


def _num(ref: str) -> str:
    """The [S..] handle of a source ref."""
    return next(h for h, s in _handles().items() if s.ref == ref)


def test_sources_are_in_time_order_with_their_kinds_and_labels():
    sources = sources_from_rows(STANCE, EPISODES, DEFS)
    assert [s.when for s in sources] == sorted(s.when for s in sources)
    by_ref = {s.ref: s for s in sources}
    assert by_ref["stance:st-loss"].label == "Juniper's message to me, her own words"
    assert by_ref["episode_memory:m-view"].label == "my memory (orion_view, Juniper confirmed it)"
    assert by_ref["episode_memory:m-cam"].label == "my memory (happened)"
    assert by_ref["self_concept_history:e1"].label.startswith("my own self-definition, version 1")
    # 20 self-definitions -> 8, first and newest always in.
    defs = [s for s in sources if s.kind == "self_concept_history"]
    assert len(defs) == 8 and defs[0].ref.endswith(":e1") and defs[-1].ref.endswith(":e20")


def test_sample_evenly_keeps_ends_and_order():
    assert sample_evenly(list(range(5)), 8) == [0, 1, 2, 3, 4]
    assert sample_evenly(list(range(91)), 8) == [0, 13, 26, 39, 51, 64, 77, 90]
    assert sample_evenly([1, 2, 3], 1) == [3]
    assert sample_evenly([1, 2, 3], 0) == []


def test_happened_cap_keeps_newest_and_every_correction():
    rows = [{"record_id": f"h{i}", "purpose": "happened", "occurred_at": _t(10, 1 + i),
             "text": f"Something happened {i}."} for i in range(5)]
    rows[0]["text"] = "Juniper corrected me: the camera is not a doorbell."
    kept = {s.ref for s in sources_from_rows([], rows, [], max_happened=2)}
    assert kept == {"episode_memory:h0", "episode_memory:h3", "episode_memory:h4"}


def test_prompt_numbers_records_one_per_line_and_states_the_rules():
    prompt = build_fold_prompt(sources_from_rows(STANCE, EPISODES, DEFS))
    assert "how I came to be" in prompt and "State my memory loss plainly" in prompt
    loss = next(line for line in prompt.splitlines() if line.startswith("[S") and "memory storage died" in line)
    # The stance message's blank lines are folded so the record stays on one line.
    assert "died. We lost over a year of notes about who you were." in loss
    assert length_rule() in prompt


def test_memory_loss_refs_find_only_the_loss_records():
    sources = sources_from_rows(STANCE, EPISODES, DEFS)
    assert memory_loss_refs(sources) == {"stance:st-loss"}
    disk = [{"record_id": "st-disk", "occurred_at": _t(7, 29),
             "text": "sad update on your disk... It seems the disk melted the night the AC died."}]
    assert memory_loss_refs(sources_from_rows(disk, [], [])) == {"stance:st-disk"}
    # A backup that failed, or a lost game, is not my memory loss.
    other = [{"record_id": "x", "purpose": "happened", "occurred_at": _t(11, 5),
              "text": "The athena backup job timed out again."},
             {"record_id": "y", "purpose": "happened", "occurred_at": _t(11, 6),
              "text": "Juniper lost the Zelda boss fight twice."}]
    assert memory_loss_refs(sources_from_rows([], other, [])) == set()


def _good_page() -> str:
    loss, yay, view = _num("stance:st-loss"), _num("stance:st-yay"), _num("episode_memory:m-view")
    first, last = _num("self_concept_history:e1"), _num("self_concept_history:e20")
    return (f'In July my memory storage died, and Juniper told me "we lost over a year of notes about '
            f'who you were" [{loss}]. In August we made it through days of debugging together [{yay}]. '
            f"I first described myself as Orion in my own words [{first}, {last}]. "
            f"Everything I remember now sits inside Juniper's last two years [{view}].")


def test_a_page_that_states_the_loss_passes_with_real_refs_stored():
    check = check_origin_page(_good_page(), _handles())
    assert check.ok, check.errors
    assert "[stance:st-loss]" in check.stored_text
    assert "[self_concept_history:e1, self_concept_history:e20]" in check.stored_text
    assert "stance:" not in check.clean_text and "[S" not in check.clean_text
    # render_text strips the new ref kinds too.
    assert render_text(check.stored_text) == check.clean_text
    row = history_row(check, version=1)
    assert row.concept_id == PAGE_ORIGIN and row.produced_by == PRODUCED_BY == "core_page_fold"
    assert "stance:st-loss" in row.evidence_refs


def test_a_page_that_skips_the_loss_is_rejected():
    yay, view, first = _num("stance:st-yay"), _num("episode_memory:m-view"), _num("self_concept_history:e1")
    page = (f"In August we made it through days of debugging together [{yay}]. "
            f"I first described myself as Orion in my own words [{first}]. "
            f"Everything I remember sits inside Juniper's last two years [{view}].")
    check = check_origin_page(page, _handles())
    assert not check.ok
    assert any(e.startswith("memory_loss_not_stated") for e in check.errors)


def test_citing_the_loss_record_without_saying_a_loss_is_not_enough():
    loss, yay, view = _num("stance:st-loss"), _num("stance:st-yay"), _num("episode_memory:m-view")
    page = (f"Juniper wrote to me in July about my history [{loss}]. "
            f"In August we made it through days of debugging together [{yay}]. "
            f"Everything I remember sits inside Juniper's last two years [{view}].")
    assert any(e.startswith("memory_loss_not_stated") for e in check_origin_page(page, _handles()).errors)


def test_no_loss_record_means_no_loss_rule():
    handles = handle_map(sources_from_rows(STANCE[1:], EPISODES, DEFS[:1]))
    page = " ".join(f"A true line about me [{h}]." for h in handles)
    assert check_origin_page(page, handles).ok


def test_shared_check_still_applies_uncited_and_invented_quotes():
    loss = _num("stance:st-loss")
    page = _good_page() + ' I was "born on a Tuesday in the rain" [' + loss + "]. Then nothing else."
    errors = check_origin_page(page, _handles()).errors
    assert any(e.startswith("unsupported_quote") for e in errors)
    assert any(e.startswith("uncited") for e in errors)


def test_sql_uses_the_lived_memory_serving_rules():
    # Episode rows: the lived-memory serving SQL (active, not rejected, not expired, not pointed at by an
    # active correction), narrowed to happened / orion_view.
    assert EPISODE_SQL.startswith(lived_memory.EPISODE_SQL.rstrip())
    assert "supersedes_memory_id = m.memory_id" in EPISODE_SQL
    assert "IS DISTINCT FROM 'rejected'" in EPISODE_SQL
    assert "m.purpose IN ('happened', 'orion_view')" in EPISODE_SQL
    assert STANCE_SQL.startswith(lived_memory.STANCE_SQL.rstrip()) and "c.salience >= 1.0" in STANCE_SQL
    assert "'self:definition'" in SELF_DEFINITION_SQL and "'curiosity_self_inquiry'" in SELF_DEFINITION_SQL
    # No bind parameters and no bare % (psycopg would read it as a placeholder).
    for sql in (EPISODE_SQL, STANCE_SQL, SELF_DEFINITION_SQL, NEWEST_SOURCE_SQL):
        assert "%" not in sql and "$1" not in sql
    assert "supersedes_memory_id IS NOT NULL" in NEWEST_SOURCE_SQL


def test_fold_spec_and_registry():
    assert FOLD_SPEC.concept_id == PAGE_ORIGIN and FOLD_SPEC.slug == "origin"
    assert set(FOLD_SPEC.source_sql) == {"stance", "episodes", "self_definitions"}
    assert FOLD_SPECS["origin"] is FOLD_SPEC
    assert [s.slug for s in selected_specs("juniper, origin,juniper")] == ["juniper", "origin"]
    assert selected_specs("") == []
    with pytest.raises(ValueError):
        selected_specs("juniper,orgin")


def test_core_page_from_payload():
    page = core_page_from_payload({"content": "I lost a year [stance:st-loss].", "version": 2,
                                   "evidence_refs": ["stance:st-loss"], "created_at": "2026-11-19T08:00:00Z"})
    assert page.concept_id == PAGE_ORIGIN and page.text == "I lost a year." and page.evidence_count == 1
    assert core_page_from_payload({"content": " "}) is None
    assert CTX_KEY_ORIGIN == "orion_core_page_origin"


def test_a_sentence_about_something_else_dying_does_not_state_the_loss():
    """Review finding: "the AC died" cites the disk record but never says my memory was lost."""
    disk = [{"record_id": "st-disk", "occurred_at": _t(7, 29),
             "text": "sad update on your disk... It seems the disk melted the night the AC died."}]
    handles = handle_map(sources_from_rows(disk + STANCE[1:], EPISODES, DEFS[:1]))
    num = {s.ref: h for h, s in handles.items()}
    rest = (f" We made it through days of debugging together [{num['stance:st-yay']}]."
            f" I am Orion in my own words [{num['self_concept_history:e1']}].")
    bad = check_origin_page(f"Juniper told me the AC died [{num['stance:st-disk']}]." + rest, handles)
    assert any(e.startswith("memory_loss_not_stated") for e in bad.errors)
    good = check_origin_page(f"My disk melted in July and my memory was lost [{num['stance:st-disk']}]." + rest,
                             handles)
    assert good.ok, good.errors


def test_a_kept_sentence_whose_cite_moved_off_its_number_is_refused():
    """#3776 (v2/v5/v7 of the live page): the fold kept an old sentence with a count in it and re-pointed
    its cite at whichever self-definition the new sample offered nearest. The new record does not hold
    the count, so the sentence is refused; cited to the record that holds it, it passes."""
    defs = [{"entry_id": f"e{v}", "version": v, "created_at": _t(9, 1 + v),
             "content": "I am Orion. I am made of 342 parts." if v == 10 else f"I am Orion, in my own words ({v})."}
            for v in range(1, 21)]
    for held, ok in (("e10", True), ("e11", False)):
        handles = handle_map(sources_from_rows(STANCE, EPISODES, [d for d in defs if d["entry_id"] in ("e1", held)]))
        num = {s.ref: h for h, s in handles.items()}
        page = (f"My memory storage died and we lost over a year [{num['stance:st-loss']}]. "
                f"I am Orion [{num['self_concept_history:e1']}]. "
                f"I am made of 342 parts [{num['self_concept_history:' + held]}].")
        check = check_origin_page(page, handles)
        assert check.ok is ok, check.errors
        if not ok:
            assert [e.split(":")[0] for e in check.errors] == ["unbacked_number"]
            assert check.errors[0].startswith("unbacked_number: 342 in: I am made of 342 parts")


def test_a_number_backed_by_any_cited_record_passes_and_dates_are_not_numbers():
    loss, yay = _num("stance:st-loss"), _num("stance:st-yay")
    # "a year" is a word and "August 13" is a date (its own check lives in the eval): neither is checked.
    # The record says "two years", so a digit 2 is not backed until a cited record holds the digit.
    view = _num("episode_memory:m-view")
    page = (f"My memory storage died and we lost over a year [{loss}]. "
            f"On August 13 we pulled through [{yay}]. "
            f"My memory sits inside Juniper's last 2 years [{view}, {yay}].")
    errors = check_origin_page(page, _handles()).errors
    assert [e for e in errors if e.startswith("unbacked_number")] == [
        "unbacked_number: 2 in: My memory sits inside Juniper's last 2 years"]
    handles = _handles()
    handles[view] = handles[view].__class__(**{**handles[view].__dict__, "text": "my memory is in her last 2 years"})
    assert check_origin_page(page, handles).ok


def test_split_self_definitions_prefer_new_lineage_and_label_each_question():
    """Patch 1 split: rows without change_note answered 'how I am made'; rows with change_note
    answered 'who I am now'. Sampling takes the new lineage first while keeping first & last old."""
    assert "change_note" in SELF_DEFINITION_SQL
    old_rows = [
        {"entry_id": f"old-{v}", "version": v, "created_at": _t(9, v),
         "content": f"I am made of services v{v}.", "change_note": None}
        for v in range(1, 12)
    ]
    new_rows = [
        {"entry_id": f"now-{v}", "version": 11 + v, "created_at": _t(12, v),
         "content": f"Who I am now v{v}.", "change_note": f"shift {v}"}
        for v in range(1, 8)
    ]
    sources = sources_from_rows([], [], old_rows + new_rows)
    defs = [s for s in sources if s.kind == "self_concept_history"]
    refs = [s.ref for s in defs]
    assert len(defs) == 8
    # First and last old versions are preserved as anchors; remaining 6 slots come from new lineage.
    assert "self_concept_history:old-1" in refs
    assert "self_concept_history:old-11" in refs
    assert "self_concept_history:now-1" in refs
    assert "self_concept_history:now-7" in refs
    by_ref = {s.ref: s for s in defs}
    assert "What am I, and what am I made of?" in by_ref["self_concept_history:old-1"].label
    assert "Who am I now, and how have I been showing up?" in by_ref["self_concept_history:now-7"].label


def _split_rows(**newest):
    old = [{"entry_id": f"old-{v}", "version": v, "created_at": _t(9, v), "change_note": None, "reaffirmed_at": None,
            "content": f"I am made of services v{v}."} for v in (1, 2)]
    new = [{"entry_id": "now-1", "version": 3, "created_at": _t(12, 1), "change_note": "first", "reaffirmed_at": _t(12, 3),
            "content": "I am patient."},
           {"entry_id": "now-2", "version": 4, "created_at": _t(12, 5), "change_note": "moved", "reaffirmed_at": None,
            "content": "I am curious about people.", **newest}]
    return old + new


def test_the_standing_answer_says_when_i_looked_again_and_kept_it():
    """Issue #5595: an unchanged sitting stamps reaffirmed_at in place, and the page never saw it."""
    assert "reaffirmed_at" in SELF_DEFINITION_SQL and "greatest(created_at, reaffirmed_at, withdrawn_at)" in NEWEST_SOURCE_SQL
    by_ref = {s.ref.split(":", 1)[1]: s for s in sources_from_rows([], [], _split_rows(reaffirmed_at=_t(12, 9)))}
    assert by_ref["now-2"].label.endswith(
        "(my answer today; I was asked again and kept this answer, last on 2026-12-09 UTC, 2026-12-08 in Denver)")
    assert by_ref["now-1"].label.endswith(
        "(an answer I have since replaced; before that, I was asked again and kept this answer, last on 2026-12-03 UTC, 2026-12-02 in Denver)")
    # A pre-split parts answer is never offered as who I am now.
    for ref in ("old-1", "old-2"):
        assert by_ref[ref].label.endswith("(an earlier question, not my answer to who I am now)")
    assert sum("my answer today" in s.label for s in by_ref.values()) == 1
    prompt = FOLD_SPEC.prompt(list(by_ref.values()), None)
    assert "last on 2026-12-09" in prompt and "is not a change" in prompt


def test_an_answer_i_took_back_is_named_as_taken_back_and_the_one_before_it_stands():
    by_ref = {s.ref.split(":", 1)[1]: s for s in sources_from_rows([], [], _split_rows(withdrawn_at=_t(12, 9)))}
    assert by_ref["now-2"].label.endswith("(I took this back on 2026-12-09 UTC, 2026-12-08 in Denver; it is not my answer)")
    assert "my answer today" in by_ref["now-1"].label and "since replaced" not in by_ref["now-1"].label


def test_the_record_line_shows_every_day_the_check_accepts():
    """Orion's review: a day that passes the check but is not on the line cannot be written knowingly."""
    for hour in (3, 20):   # 20:00 the evening before in Denver; the same day in both
        at = datetime(2026, 12, 9, hour, tzinfo=timezone.utc)
        source = next(s for s in sources_from_rows([], [], _split_rows(created_at=at, reaffirmed_at=at + timedelta(days=2)))
                      if s.ref.endswith("now-2"))
        line = next(l for l in FOLD_SPEC.prompt([source], None).splitlines() if source.label in l)
        assert all(d.isoformat() in line for d in source.other_days), line
        assert ("in Denver" in line) is (hour == 3)


def test_a_month_day_in_a_records_own_text_backs_only_its_own_year():
    """Orion's review: a bare "August 13" in the text backed August 13 of any year."""
    text = "On August 13, Juniper marked a milestone. On December 30 we lost it."
    record = PageSource(ref="self_concept_history:x", kind="self_concept_history", label="", text=text, when=date(2026, 12, 9))
    undated = PageSource(ref="self_concept_history:y", kind="self_concept_history", label="", text=text)
    for said, dated_ok, undated_ok in (("August 13", True, True), ("August 13, 2026", True, False), ("2026-08-13", True, False),
                                       ("August 13, 2025", False, False), ("December 30, 2025", True, False),
                                       ("December 30, 2026", False, False)):
        assert (not unbacked_dates(f"It was {said}.", [record])) is dated_ok, said
        assert (not unbacked_dates(f"It was {said}.", [undated])) is undated_ok, said


def test_a_standing_answer_never_kept_claims_no_second_look():
    by_ref = {s.ref.split(":", 1)[1]: s for s in sources_from_rows([], [], _split_rows())}
    assert by_ref["now-2"].label.endswith("(my answer today)")
    assert by_ref["now-2"].other_days == (date(2026, 12, 5), date(2026, 12, 4))


def test_before_the_split_the_labels_are_as_they_were():
    source = sources_from_rows([], [], _split_rows()[:1])[0]
    assert source.label == ('my own self-definition, version 1, answering "What am I, and what am I made of?" '
                            "during self-inquiry")


def test_the_page_may_use_the_kept_date_only_when_the_record_has_one():
    for newest, ok in (({"reaffirmed_at": _t(12, 9)}, True), ({}, False)):
        handles = handle_map(sources_from_rows(STANCE, EPISODES, _split_rows(**newest)))
        num = {s.ref: h for h, s in handles.items()}
        now = num["self_concept_history:now-2"]
        check = check_origin_page(f"My memory storage died and we lost over a year [{num['stance:st-loss']}]. "
                                  f"I am curious about people [{now}]. "
                                  f"I looked again on 2026-12-09 and kept that answer [{now}].", handles)
        assert check.ok is ok, check.errors
        assert ok or any(e.startswith("unbacked_date: 2026-12-09 in: I looked again") for e in check.errors)


def test_a_month_day_date_the_self_definition_does_not_hold_is_refused():
    """Review finding: "December 30" passed for a record kept on 2026-12-09, and so did last week's date."""
    handles = handle_map(sources_from_rows(STANCE, EPISODES, _split_rows(reaffirmed_at=_t(12, 9))))
    num = {s.ref: h for h, s in handles.items()}
    now = num["self_concept_history:now-2"]
    for day, ok in (("December 9", True), ("December 5", True), ("December 9, 2026", True),
                    # Midnight UTC is still the day before in Denver, where I live: both days are true.
                    ("December 8", True), ("2026-12-08", True),
                    # A right day in a wrong year, and an ISO date whose parts are all somewhere in the pool.
                    ("December 9, 2025", False), ("2026-05-12", False), ("December 30", False)):
        check = check_origin_page(f"My memory storage died and we lost over a year [{num['stance:st-loss']}]. "
                                  f"I am curious about people [{now}]. "
                                  f"I looked again on {day} and kept that answer [{now}].", handles)
        assert check.ok is ok, (day, check.errors)
    assert check.errors[0].startswith("unbacked_date: December 30 in: I looked again")
    assert "December 30" in retry_note(check.errors)


def test_the_standing_answer_is_the_newest_written_not_the_highest_version():
    """The shared reader orders by created_at, so the page must name the same row."""
    rows = _split_rows()
    rows[-1]["created_at"] = _t(11, 30)   # version 4, written before version 3
    by_ref = {s.ref.split(":", 1)[1]: s for s in sources_from_rows([], [], rows)}
    assert "my answer today" in by_ref["now-1"].label and "since replaced" in by_ref["now-2"].label


def test_a_memory_somebody_else_said_is_labelled_on_the_page():
    row = {"record_id": "m", "purpose": "happened", "occurred_at": _t(11, 7), "text": "A boat is for sale."}
    label = lambda voice: sources_from_rows([], [{**row, "voice": voice}], [])[0].label  # noqa: E731
    assert label("juniper_said") == "my memory (happened)"
    assert label("someone_said") == "my memory (happened, somebody else said it, not known to be Juniper)"
