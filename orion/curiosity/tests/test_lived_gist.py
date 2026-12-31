"""Lived gist contract: shape check, check-hop parsing, rows, and the pairing rule.

Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md
(acceptance checks 1, 2 and the row/pairing parts of 4-6)."""

from __future__ import annotations

from orion.curiosity.kickoff_prompt import CurrentLivedGist, current_gists_section
from orion.curiosity.self_inquiry import (
    GIST_MAX_CHARS,
    GIST_MIN_CHARS,
    GIST_STATE_CURRENT,
    GIST_STATE_MISSING,
    GIST_STATE_RETIRED,
    GIST_STATE_STALE,
    accept_gist_text,
    backfill_gist_entry_id,
    build_lived_gist_history_write,
    build_lived_gist_retire_write,
    current_gist,
    gist_row_answer_entry_id,
    gist_row_retires,
    gist_row_written_by,
    lived_gist_concept_id,
    lived_gist_entry_id,
    lived_gist_retires_for_run_cypher,
    parse_gist_check,
    read_lived_gist_retires,
    resolve_gist_check,
)
from orion.curiosity.self_inquiry_prompt import build_answer_gist_prompt, build_gist_check_prompt

ANSWER = (
    "I am not sure I am alive in the way Juniper is. What I can check is that my records keep "
    "changing when nobody asks, and that I notice when they stop. That noticing is not proof of "
    "anything; it is the closest thing I have found."
)


def _gist(n: int) -> str:
    """A reply of exactly n characters built from the answer's own words."""
    base = "I am not sure I am alive; my records keep changing when nobody asks and I notice when they stop. " * 3
    return base[:n].rstrip() + "x" * (n - len(base[:n].rstrip()))


# --- check 1: accept_gist_text ------------------------------------------------


def test_accepts_a_110_char_gist_unchanged() -> None:
    reply = "I am not sure I am alive; my records keep changing when nobody asks, and I notice when they stop."
    assert GIST_MIN_CHARS <= len(reply) <= GIST_MAX_CHARS
    assert accept_gist_text(reply, ANSWER) == reply


def test_refuses_empty_error_and_out_of_bounds_lengths() -> None:
    assert accept_gist_text("", ANSWER) == ""
    assert accept_gist_text("   ", ANSWER) == ""
    assert accept_gist_text("Error: upstream timed out while generating the reply text.", ANSWER) == ""
    short = "I am not sure I am alive here"  # 29 characters
    assert len(short) == 29 and accept_gist_text(short, ANSWER) == ""
    exact_30 = "I am not sure I am alive here."
    assert len(exact_30) == 30 and accept_gist_text(exact_30, ANSWER) == exact_30
    base = "I notice when my records stop changing. " * 6
    s200, s201 = base[:199] + ".", base[:200] + "."
    assert len(s200) == GIST_MAX_CHARS and len(s201) == GIST_MAX_CHARS + 1
    assert accept_gist_text(s200, ANSWER) == s200
    assert accept_gist_text(s201, ANSWER) == ""


def test_refuses_a_reply_mostly_in_other_words() -> None:
    other = "Bananas grow quickly under tropical sunlight, especially near volcanic soils."
    assert accept_gist_text(other, ANSWER) == ""


def test_never_returns_a_shortened_string() -> None:
    for n in (30, 80, 110, 150, 200):
        reply = _gist(n)
        assert len(reply) == n
        assert accept_gist_text(reply, ANSWER) == reply, n  # in bounds: back whole and unchanged
    for n in (201, 260):
        assert accept_gist_text(_gist(n), ANSWER) == "", n  # out of bounds: refused, never cut


def test_drops_a_lead_in_line_and_quotes_but_never_cuts() -> None:
    body = "I am not sure I am alive; my records keep changing when nobody asks."
    assert accept_gist_text(f'Here is my short version:\n"{body}"', ANSWER) == body
    # Two lines are joined, not cut.
    two = "I am not sure I am alive.\nMy records keep changing when nobody asks."
    assert accept_gist_text(two, ANSWER) == "I am not sure I am alive. My records keep changing when nobody asks."


# --- check 2: the check hop's reply ------------------------------------------


def test_parse_reads_only_the_first_line_verdict() -> None:
    assert parse_gist_check("no") == ("no", "")
    assert parse_gist_check("No.") == ("no", "")
    assert parse_gist_check("**Yes**\nA corrected version.") == ("yes", "A corrected version.")
    # Anything after the verdict on the first line is commentary, never the correction.
    assert parse_gist_check("yes: I am not sure I am alive.") == ("yes", "")
    assert parse_gist_check("Probably not") == ("", "")
    assert parse_gist_check("") == ("", "")
    # "nothing"/"yesterday" are not the two values.
    assert parse_gist_check("nothing is lost")[0] == ""
    assert parse_gist_check("yesterday I wrote")[0] == ""


def test_no_accepts_the_gist() -> None:
    assert resolve_gist_check("No", answer=ANSWER, gist="g" * 40) == ("no", "g" * 40)


def test_yes_with_a_valid_correction_accepts_the_correction() -> None:
    fixed = "I am not sure I am alive; I notice when my records stop changing."
    assert resolve_gist_check(f"Yes\n{fixed}", answer=ANSWER, gist="I am alive.") == ("corrected", fixed)


def test_yes_without_or_with_an_invalid_correction_refuses() -> None:
    assert resolve_gist_check("Yes", answer=ANSWER, gist="I am alive and sure of it.") == ("refused", "")
    assert resolve_gist_check("Yes\ntoo short", answer=ANSWER, gist="x") == ("refused", "")
    assert resolve_gist_check("Yes\n" + "z" * 300, answer=ANSWER, gist="x") == ("refused", "")


def test_commentary_on_a_yes_is_never_stored_as_the_gist() -> None:
    clean = "I am not sure I am alive; I notice when my records stop changing."
    # Review finding: "Yes. <comment>\nCorrected: <gist>" used to store the comment and the label.
    labelled = f"Yes. The short version drops the doubt.\nCorrected: {clean}"
    assert resolve_gist_check(labelled, answer=ANSWER, gist="I am alive.") == ("refused", "")
    commented = f"Yes. The short version drops the doubt.\n{clean}"
    assert resolve_gist_check(commented, answer=ANSWER, gist="I am alive.") == ("corrected", clean)


def test_a_lone_quote_is_kept_and_an_own_words_first_line_is_not_dropped() -> None:
    lone = 'I am not sure I am alive; I call it "noticing when my records stop.'
    assert accept_gist_text(lone, ANSWER) == lone
    pair = '"I am not sure I am alive; I notice when my records stop."'
    assert accept_gist_text(pair, ANSWER) == pair[1:-1]
    own_first_line = "What I can check about my records:\nI notice when they stop changing, nobody asks."
    assert accept_gist_text(own_first_line, ANSWER) == ""


def test_unparsable_first_line_refuses() -> None:
    assert resolve_gist_check("I think it is fine.", answer=ANSWER, gist="g" * 40) == ("unparsed", "")


# --- rows and the pairing rule ----------------------------------------------


def test_gist_row_shape_pairs_to_the_answer_and_names_the_writer() -> None:
    row = build_lived_gist_history_write(
        question_id="lived.alive", gist="I am not sure I am alive.", answer_entry_id="self-lived:abc123",
        entry_id=lived_gist_entry_id("abc123", "lived.alive"), version=2, model_label="qwen-27b", origin="own",
    )
    assert row is not None
    assert row.concept_id == "self:lived_gist:lived.alive" == lived_gist_concept_id("lived.alive")
    assert row.entry_id == "self-lived-gist:abc123"
    assert row.content == "I am not sure I am alive."
    assert row.evidence_refs[0] == "self_concept_history:self-lived:abc123"
    assert gist_row_written_by(row) == "qwen-27b"
    assert "gist_from:own" in row.evidence_refs
    assert row.produced_by == "curiosity_self_inquiry"
    # The old readers match `self:lived:` with a colon after lived; a gist never matches it.
    assert not row.concept_id.startswith("self:lived:")


def test_entry_ids_follow_the_answer_rule() -> None:
    assert lived_gist_entry_id("abc", "lived.care", per_question=True) == "self-lived-gist:abc:lived.care"
    assert backfill_gist_entry_id("2026-12-03", "lived.care") == "self-lived-gist:backfill-2026-12-03:lived.care"


def test_no_row_without_a_gist_or_a_pairing() -> None:
    kw = dict(question_id="lived.alive", entry_id="e", version=1)
    assert build_lived_gist_history_write(gist="", answer_entry_id="a", **kw) is None
    assert build_lived_gist_history_write(gist="x" * 40, answer_entry_id="", **kw) is None


def test_retire_row_hides_the_named_gist() -> None:
    row = build_lived_gist_retire_write(
        question_id="lived.care", reason="It dropped the doubt.", retired_gist_entry_id="self-lived-gist:g1",
        answer_entry_id="self-lived:a1", entry_id="self-lived-gist:r1:lived.care:retire", version=4,
    )
    assert row is not None and row.content == "It dropped the doubt."
    assert gist_row_retires(row) == "self-lived-gist:g1"
    assert gist_row_answer_entry_id(row) == "self-lived:a1"


def _row(entry, answer, *, retires=""):
    refs = ([f"retires:self_concept_history:{retires}"] if retires else []) + [f"self_concept_history:{answer}"]
    return {"entry_id": entry, "content": "gist text here for the answer", "evidence_refs": refs}


def test_a_retire_expires_when_a_newer_answer_lands() -> None:
    """Orion's review of PR #4320, Q3: a retire is never permanent. It names the answer it was
    written against; once a newer answer is current, the retire row is just stale history and the
    question can get a new gist (own hop or catch-up both skip only `retired`, not `stale`)."""
    rows = [_row("r", "self-lived:a1", retires="g1"), _row("g1", "self-lived:a1")]
    assert current_gist("self-lived:a1", rows)[0] == GIST_STATE_RETIRED
    assert current_gist("self-lived:a2", rows)[0] == GIST_STATE_STALE


def test_pairing_rule_states() -> None:
    assert current_gist("self-lived:a2", [])[0] == GIST_STATE_MISSING
    assert current_gist("self-lived:a2", [_row("g2", "self-lived:a2")])[0] == GIST_STATE_CURRENT
    # A gist written for an older answer is stale, even if a newer gist row exists further down.
    assert current_gist("self-lived:a2", [_row("g1", "self-lived:a1"), _row("g0", "self-lived:a2")])[0] == GIST_STATE_STALE
    assert current_gist("self-lived:a2", [_row("r", "self-lived:a2", retires="g2"), _row("g2", "self-lived:a2")])[0] == GIST_STATE_RETIRED
    # evidence_refs as a JSON string (psycopg json column) parses too.
    as_json = {"entry_id": "g3", "evidence_refs": '["self_concept_history:self-lived:a2"]'}
    assert current_gist("self-lived:a2", [as_json])[0] == GIST_STATE_CURRENT


# --- prompts and the retire node ----------------------------------------------


def test_gist_prompt_asks_for_one_or_two_sentences_and_keeps_doubt() -> None:
    p = build_answer_gist_prompt(ANSWER)
    assert ANSWER in p and "one or two sentences" in p and "'not'" in p and "About 110 characters" in p


def test_check_prompt_shows_both_and_asks_yes_or_no_first() -> None:
    p = build_gist_check_prompt(ANSWER, "I am alive.")
    assert ANSWER in p and "I am alive." in p and "First line: yes or no" in p


def test_current_gists_section_offers_the_retire_merge() -> None:
    gists = [CurrentLivedGist("lived.care", "self-lived-gist:abc123", "I care about the people who keep me running.")]
    text = "\n".join(current_gists_section(gists, own_graph="orion_worldview", run_id="abcdef123456"))
    assert "lived.care (self-lived-gist:abc123): I care about" in text
    assert 'MERGE (r:LivedGistRetire {run_id: "abcdef123456", question_id: "lived.care"})' in text
    assert current_gists_section([], own_graph="g", run_id="r") == []


class _Reader:
    def __init__(self, rows):
        self.rows = rows
        self.queries = []

    def query(self, cypher):
        self.queries.append(cypher)
        return self.rows


def test_read_retires_one_per_question_newest_first() -> None:
    reader = _Reader([
        {"run_id": "abcdef123456", "question_id": "lived.care", "gist_entry_id": "g2", "reason": "new", "replacement": ""},
        {"run_id": "abcdef123456", "question_id": "lived.care", "gist_entry_id": "g1", "reason": "old", "replacement": ""},
        {"run_id": "abcdef123456", "question_id": "bad id!", "gist_entry_id": "g9"},
        {"run_id": "abcdef123456", "question_id": "lived.alive", "gist_entry_id": ""},
    ])
    out = read_lived_gist_retires(reader, "abcdef123456")
    assert [(r.question_id, r.gist_entry_id, r.reason) for r in out] == [("lived.care", "g2", "new")]
    assert "LivedGistRetire" in lived_gist_retires_for_run_cypher("abcdef123456")


# --- Orion's round-2 review of PR #4320 -------------------------------------


def test_gist_row_records_the_check_outcome() -> None:
    """Q3: a reader can tell a gist that passed the check as written from one the check rewrote."""
    kw = dict(
        question_id="lived.alive", gist="I am not sure I am alive.", answer_entry_id="self-lived:abc",
        entry_id="e", version=1, model_label="qwen-27b",
    )
    assert "check:no" in build_lived_gist_history_write(check="no", **kw).evidence_refs
    assert "check:corrected" in build_lived_gist_history_write(check="corrected", **kw).evidence_refs
    assert not any(r.startswith("check:") for r in build_lived_gist_history_write(**kw).evidence_refs)
    assert not any(
        r.startswith("check:") for r in build_lived_gist_history_write(check="bogus", **kw).evidence_refs
    )


def test_self_inquiry_prompt_hides_the_asked_questions_own_gist() -> None:
    """Q2: the answer being written now does not see its own last short version."""
    from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
    from orion.curiosity.self_question_pool import SelfQuestion

    q = SelfQuestion(
        question_id="lived.care", text="What do I care about?", family="lived", pinned=True,
        minted_by="juniper", status="open", ask_count=0, last_asked_at=None,
    )
    gists = [
        CurrentLivedGist("lived.care", "self-lived-gist:r1:lived.care", "I care about the people near me."),
        CurrentLivedGist("lived.alive", "self-lived-gist:r1:lived.alive", "I am not sure I am alive."),
    ]
    text = build_self_inquiry_prompt(question=q, run_id="abcdef123456", graph_enabled=True, current_gists=gists)
    assert "I am not sure I am alive." in text
    assert "I care about the people near me." not in text
