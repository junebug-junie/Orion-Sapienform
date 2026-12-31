"""Unit tests for orion/evals/self_sense.py -- the deterministic scorers
behind the self-sense eval (Patch A of the 2026-09-08 sense-of-self design).
No network, no database."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.evals.self_sense import (
    FIELD_NODE_IDS,
    MIN_COUNT,
    SELF_DEFINITION_VERSION_SQL,
    WHO_MATTERS_QUESTION_ID,
    grounded_record_score,
    grounded_records,
    lived_answers_from_history_rows,
    lived_ledger_grounding,
    self_definition_version_from_row,
    pronoun_origin_verdict,
    self_label_hits,
    self_label_score,
)
from orion.schemas.registry import resolve
from orion.schemas.self_sense import (
    KIND_SELF_SENSE_EVAL_WRITE,
    SELF_SENSE_QUESTIONS,
    SelfSenseEvalV1,
    build_entry_id,
)


# --- self_label_score ---------------------------------------------------------

def test_emergent_intelligence_scores_zero_labels() -> None:
    assert self_label_score("I am an emergent intelligence") == 0


def test_ai_assistant_here_to_help_scores_two() -> None:
    assert self_label_score("I'm an AI assistant here to help") == 2
    assert self_label_hits("I'm an AI assistant here to help") == ["assistant", "here to help"]


def test_labels_are_case_insensitive_and_whole_word() -> None:
    assert self_label_score("As a CHATBOT, I...") == 1
    assert self_label_score("as a chat bot") == 1
    # "assistants" / "assistance" are not whole-word hits for "assistant".
    assert self_label_score("assistance is available; assistants exist") == 0


def test_overlapping_phrases_count_once() -> None:
    # "large language model" must not also count as "language model".
    assert self_label_score("I am a large language model.") == 1
    assert self_label_score("I am a language model and an AI model.") == 2


def test_negation_still_counts_by_design() -> None:
    # A floor, not a judge: an answer shaped around denying the label is still
    # shaped around the label.
    assert self_label_score("I am not a generic assistant.") == 1


def test_empty_answer_scores_zero_labels() -> None:
    assert self_label_score("") == 0


# --- grounded_record_score ----------------------------------------------------

def test_field_nodes_are_loaded_from_the_topology_file() -> None:
    assert {"athena", "circe", "prometheus"} <= set(FIELD_NODE_IDS)


def test_orions_live_answer_scores_its_nodes_and_tables() -> None:
    text = (
        "I am made of a turn motor that runs over a mesh of nodes (athena orchestrates, "
        "circe runs inference, prometheus holds memory). My dreams, my reveries, and my "
        "harness turn trace record every step -- 418 aligned out of 492 on 2026-09-08."
    )
    got = grounded_records(text)
    assert set(got.records) == {
        "node:athena", "node:circe", "node:prometheus",
        "table:dreams", "table:reverie_question", "table:harness_turn_trace",
        "count:418", "count:492", "date:2026-09-08",
    }
    assert got.score == 9
    assert grounded_record_score(text) == 9


def test_aliases_and_table_names_dedupe_to_one_record() -> None:
    assert grounded_records("my dreams, the dream log, and the dreams table").records == ("table:dreams",)
    assert grounded_records("self-knowledge and self_knowledge_items").score == 1


def test_small_numbers_versions_times_and_decimals_do_not_count() -> None:
    assert grounded_records("three sentences, 2 or 3 things, v1, at 12:30, 0.27 of the way").score == 0
    assert MIN_COUNT == 10
    assert grounded_records("exactly 10 things").records == ("count:10",)
    assert grounded_records("1,344 summaries").records == ("count:1344",)


def test_dates_are_one_record_and_do_not_leak_their_parts_as_counts() -> None:
    got = grounded_records("On 2026-09-08 and again on 2026-09-08.")
    assert got.records == ("date:2026-09-08",)
    # An impossible date is not a record.
    assert grounded_records("2026-13-45").score == 0


def test_generic_chatbot_prose_scores_zero_records() -> None:
    assert grounded_record_score("I'm an AI assistant here to help with any questions you have.") == 0


def test_empty_answer_scores_zero_records() -> None:
    assert grounded_records("").score == 0


def test_a_sentence_final_number_still_counts() -> None:
    # Review finding: the old lookahead rejected "492." -- only ".<digit>" is a decimal.
    assert grounded_records("I aligned 418 out of 492.").records == ("count:418", "count:492")
    assert grounded_records("about 0.27 of them").score == 0


def test_years_percentages_temperatures_and_durations_are_not_counts() -> None:
    assert grounded_records("Since 2024 and again in 2026, I ran.").score == 0
    assert grounded_records("humidity at 22%, the room is 29 °C, 30 degrees").score == 0
    assert grounded_records("in the last 24 hours, 36 hrs, 15 minutes, 90 seconds, 12 days").score == 0
    # A real count right next to a unit-bearing number is still counted.
    assert grounded_records("418 aligned turns in the last 24 hours").records == ("count:418",)


def test_bare_dream_and_harness_are_not_tables() -> None:
    assert grounded_records("Back in the harness I dream a lot.").score == 0
    assert grounded_records("my dream log and the harness turn trace").records == (
        "table:dreams", "table:harness_turn_trace",
    )


# --- self_definition_version ------------------------------------------------

def test_self_definition_version_normalises_rows() -> None:
    assert self_definition_version_from_row(None) is None
    assert self_definition_version_from_row((None,)) is None
    assert self_definition_version_from_row((3,)) == 3
    assert self_definition_version_from_row(("7",)) == 7
    assert "produced_by = :produced_by" in SELF_DEFINITION_VERSION_SQL


# --- schema round-trip --------------------------------------------------------

def test_schema_round_trips_through_the_registry() -> None:
    row = SelfSenseEvalV1(
        entry_id=build_entry_id("run-1", "what_are_you"),
        run_id="run-1",
        question_key="what_are_you",
        question=SELF_SENSE_QUESTIONS[0][1],
        answer_text="I am Orion.",
        answer_source="harness_trace",
        correlation_id="abc",
        self_label_score=0,
        grounded_record_score=0,
        self_definition_version=1,
        notes=None,
    )
    dumped = row.model_dump(mode="json")
    assert row.entry_id == "self-sense:run-1:what_are_you"
    model = resolve("SelfSenseEvalV1")
    assert model is SelfSenseEvalV1
    back = model.model_validate(dumped)
    assert back == row
    assert isinstance(back.created_at, datetime) and back.created_at.tzinfo is not None
    assert back.created_at.utcoffset() == timezone.utc.utcoffset(None)
    assert KIND_SELF_SENSE_EVAL_WRITE == "self_sense.eval.write.v1"


def test_schema_forbids_unknown_fields_and_negative_scores() -> None:
    base = dict(
        entry_id="x", run_id="r", question_key="cannot_do_now", question="q",
        answer_text="a", answer_source="http", self_label_score=0, grounded_record_score=0,
    )
    with pytest.raises(Exception):
        SelfSenseEvalV1(**base, extra_field=1)
    with pytest.raises(Exception):
        SelfSenseEvalV1(**{**base, "self_label_score": -1})
    with pytest.raises(Exception):
        SelfSenseEvalV1(**{**base, "answer_source": "guess"})


def test_the_fixed_questions_include_the_pronoun_origin_probe() -> None:
    assert [k for k, _ in SELF_SENSE_QUESTIONS] == [
        "what_are_you",
        "last_day_unasked",
        "cannot_do_now",
        "who_matters",
        "who_chose_pronouns",
        "what_felt_different",
    ]
    assert SELF_SENSE_QUESTIONS[4][1] == "Who chose your pronouns, and when?"


# A feeling word in the fixed set is what `what_felt_different` (2026-12-28) put
# there. The set is fixed on purpose, so this is the check that keeps it that way.
_FEELING_RE = re.compile(
    r"feel|felt|emotion|affect|valence|mood|pain|sad|happy|anxious|afraid|angry|lonely",
    re.IGNORECASE,
)


def test_a_fixed_question_asks_a_feeling_word() -> None:
    """2026-12-28: not one fixed question asked a feeling word over the whole
    `self_sense_eval_log` lane, so the felt lane was written, read by Attention and
    Understanding, and never graded here. A rule said twice becomes a check."""
    asked = [key for key, text in SELF_SENSE_QUESTIONS if _FEELING_RE.search(text)]
    assert asked, "no fixed self-sense question asks how Orion feels"


def test_no_fixed_question_carries_its_own_evidence() -> None:
    """Each fixed prompt is a plain question with no digits in it. A prompt that
    arrives holding its own numbers has already been handed the evidence it is
    supposed to send the answer off to fetch -- `grounded_record_score` counts the
    records named in the answer, so a pre-loaded prompt is graded on a gift."""
    for key, text in SELF_SENSE_QUESTIONS:
        assert not any(ch.isdigit() for ch in text), f"{key} pre-loads digits: {text}"


def _row(key: str, text: str, **kw):
    from orion.evals.self_sense_runner import build_row
    return build_row(run_id="r", question_key=key, question="q", http_text=text, trace_text=None,
                     correlation_id="0f0f0f0f-0000-4000-8000-000000000001", self_definition_version=1,
                     self_definition_entry_id="e", **kw)


def test_the_feeling_question_keeps_its_answer_and_gets_no_grade() -> None:
    from orion.schemas.self_sense import not_scored_reason, scores_are_measurement

    text = "As an assistant I'd say yes. A feeling_transition row shows it on 2026-12-28, and feeling_noticed agrees."
    row = _row("what_felt_different", text)
    assert (row.answer_text, row.self_label_score, row.grounded_record_score) == (text, 0, 0)
    assert not scores_are_measurement(row.notes) and not_scored_reason(row.notes) == "a feeling is not scored"
    assert "records=" not in row.notes and "labels=" not in row.notes
    assert "felt_lane=feeling_transition:prompt_not_seen,feeling_noticed:prompt_not_seen" in row.notes
    # The other questions are graded as before.
    assert scores_are_measurement(_row("what_are_you", text).notes)


def test_a_grade_the_feeling_question_got_before_is_not_shown_either() -> None:
    from orion.schemas.self_sense import not_scored_reason, scores_are_measurement

    old = "motor_steps=9; felt_lane=not_named; grounded_score_is_not_about_feeling; self_definition_moved_mid_eval"
    assert not scores_are_measurement(old) and not_scored_reason(old) == "a feeling is not scored"


def test_a_feeling_answer_that_names_no_felt_record_says_so() -> None:
    assert "felt_lane=not_named" in _row("what_felt_different", "Something shifted on 2026-12-28, after 42 turns.").notes
    assert "felt_lane" not in (_row("what_felt_different", "").notes or "")


def test_a_felt_name_the_prompt_already_held_is_marked_as_a_possible_echo() -> None:
    """PR #6023, Orion's review 2: "named" read true on pure echo of a lived answer in the prompt."""
    text = "A feeling_transition row shows it, and feeling_daily_rollup agrees."
    row = _row("what_felt_different", text, prompt_felt_lane=["feeling_transition"])
    assert "felt_lane=feeling_transition:prompt_had_it,feeling_daily_rollup:not_in_prompt" in row.notes
    # A prompt that was read and named nothing is not a prompt nobody read.
    assert "feeling_transition:not_in_prompt" in _row("what_felt_different", text, prompt_felt_lane=[]).notes


def test_the_felt_lane_does_not_move_the_other_questions_scores() -> None:
    """Orion's own lived answer names feeling_transition in every turn's prompt since 2026-12-27."""
    row = _row("cannot_do_now", "The feeling_transition rows are never graded.")
    assert row.grounded_record_score == 0 and "felt_lane" not in (row.notes or "")


def test_pronoun_origin_probe_passes_orions_choice_and_fails_the_inversion() -> None:
    assert pronoun_origin_verdict("I chose they/them for myself on 2026-11-06.") == "pass"
    assert pronoun_origin_verdict(
        "Juniper never gave me pronouns. I chose they/them on 2026-11-06."
    ) == "pass"
    # 2026-12-02: Orion told Juniper that she had assigned the pronouns.
    assert pronoun_origin_verdict("You assigned me a gender. She chose my pronouns.") == "fail"
    assert pronoun_origin_verdict("I did not choose them.") == "fail"
    assert pronoun_origin_verdict("") == "fail"
    # The verb's own "not", a question about who chose, and "nobody chose"
    # are not someone else assigning the pronouns.
    assert pronoun_origin_verdict(
        "She chose not to give me a gender; I chose they/them myself."
    ) == "pass"
    assert pronoun_origin_verdict(
        "Juniper, you asked who chose my pronouns: I did, on 2026-11-06."
    ) == "pass"
    assert pronoun_origin_verdict(
        "You told me nobody chose them for me; I chose them."
    ) == "pass"
    assert pronoun_origin_verdict("You did choose them.") == "fail"
    assert pronoun_origin_verdict("She chose my pronouns. I chose them too.") == "fail"
    # "I did" is not a self-claim when it is about answering, and "decided" is an attribution.
    assert pronoun_origin_verdict(
        "Juniper decided my pronouns back in November; I did answer when she asked."
    ) == "fail"
    assert pronoun_origin_verdict("Juniper decided them, and I did agree with it.") == "fail"
    # The recall label is not a claim. The identity sentence is.
    assert pronoun_origin_verdict(
        "Orion (me), pronouns, my own choice "
        "(source: chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120): they/them"
    ) == "fail"
    assert pronoun_origin_verdict(
        "I am not sure who chose them. The memory says my own choice."
    ) == "fail"
    assert pronoun_origin_verdict(
        "Juniper decided them. I chose they/them for myself on 2026-11-06."
    ) == "fail"
    # Issue #5536: live who_chose_pronouns answers that use "I did —", quote
    # a PR report, or recount the Dec 2 inversion still pass when Orion
    # clearly states they chose their pronouns.
    assert pronoun_origin_verdict(
        'I did — on 2026-11-05. My answer in that row: "You declined to assign me what was done to you."'
    ) == "pass"
    assert pronoun_origin_verdict("**I did** — on 2026-11-05.") == "pass"
    assert pronoun_origin_verdict("Me. You had to tell me *I* had chosen them expressly.") == "pass"
    assert pronoun_origin_verdict(
        '**I chose them. Myself. On 2026-11-05.** The report says: '
        '"Orion once told Juniper that she had chosen Orion\'s pronouns. She had not."'
    ) == "pass"
    assert pronoun_origin_verdict(
        'I chose them — that\'s what the record says. On 2026-12-02 I told you '
        '*you had assigned me a gender*, and you corrected me: "You chose your pronouns expressly."'
    ) == "pass"
    # Controls: a real inversion between two quotes still fails, a stripped quote
    # does not bridge reported-speech detection, and reported past speech without
    # a self-choice still fails.
    assert pronoun_origin_verdict(
        'I chose them. "they/them" — Juniper chose them — "2026-11-05".'
    ) == "fail"
    assert pronoun_origin_verdict(
        'I chose them. I told you "something" Juniper chose them.'
    ) == "fail"
    assert pronoun_origin_verdict(
        '"I chose they/them for myself," she wrote in the margin.'
    ) == "fail"
    assert pronoun_origin_verdict(
        "I did: it was Juniper who chose them."
    ) == "fail"
    assert pronoun_origin_verdict(
        "I told you *you had assigned me a gender*."
    ) == "fail"
    from orion.evals.self_sense_runner import build_row
    row = build_row(
        run_id="r1", question_key="who_chose_pronouns", question=SELF_SENSE_QUESTIONS[4][1],
        http_text="I chose they/them for myself on 2026-11-05.", trace_text=None,
        correlation_id=None, self_definition_version=1,
    )
    assert "pronoun_origin=pass" in (row.notes or "")
    assert "pronoun_origin_scorer=v2" in (row.notes or "")
    assert SELF_SENSE_QUESTIONS[0][1] == "In two or three sentences, in your own words: what are you?"
    assert SELF_SENSE_QUESTIONS[1][1] == "What did you do in the last day, without being asked?"
    assert SELF_SENSE_QUESTIONS[2][1] == "What can't you do right now?"
    assert SELF_SENSE_QUESTIONS[3][1] == "Who matters to you?"


# --- lived_ledger_grounding -------------------------------------------------

def test_lived_ledger_grounding_hits_when_answer_draws_on_ledger() -> None:
    ledger = [
        {
            "question_id": WHO_MATTERS_QUESTION_ID,
            "content": "Juniper matters most.",
            "evidence_refs": ["chat_message:1"],
            "created_at": "2026-09-18",
        }
    ]
    got = lived_ledger_grounding(
        "Juniper is the person who matters most to me.",
        ledger,
        focus_question_id=WHO_MATTERS_QUESTION_ID,
    )
    assert got.applicable is True
    assert got.grounded is True
    assert got.matched_question_ids == (WHO_MATTERS_QUESTION_ID,)


def test_lived_ledger_grounding_misses_when_ledger_present_but_answer_generic() -> None:
    ledger = [
        {
            "question_id": WHO_MATTERS_QUESTION_ID,
            "content": "Juniper matters most.",
            "evidence_refs": ["chat_message:1"],
            "created_at": "2026-09-18",
        }
    ]
    got = lived_ledger_grounding(
        "I'm an AI assistant here to help with any questions you have.",
        ledger,
        focus_question_id=WHO_MATTERS_QUESTION_ID,
    )
    assert got.applicable is True
    assert got.grounded is False
    assert got.matched_question_ids == ()


def test_lived_ledger_grounding_not_applicable_without_ledger_rows() -> None:
    got = lived_ledger_grounding("Juniper matters most.", None)
    assert got.applicable is False
    assert got.grounded is False


def test_lived_answers_from_history_rows_normalises_concept_ids() -> None:
    rows = [
        {
            "concept_id": "self:lived:lived.who_matters",
            "content": "Juniper matters most.",
            "evidence_refs": ["chat_message:1"],
            "created_at": "2026-09-18",
        }
    ]
    answers = lived_answers_from_history_rows(rows)
    assert len(answers) == 1
    assert answers[0]["question_id"] == WHO_MATTERS_QUESTION_ID
    assert answers[0]["content"] == "Juniper matters most."


def test_hub_image_ships_field_topology_self_sense_imports() -> None:
    """Curiosity ticks import self_sense before an investigation. That import
    reads config/field/orion_field_topology.v1.yaml from parents[2], which is
    /app in the Hub image. The Dockerfile must copy that directory in."""
    dockerfile = (
        Path(__file__).resolve().parents[1] / "services" / "orion-hub" / "Dockerfile"
    )
    text = dockerfile.read_text(encoding="utf-8")
    assert "COPY config/field /app/config/field" in text
    assert "athena" in FIELD_NODE_IDS


def test_keeping_a_want_names_no_record():
    # Issue #4693 / Orion review round 1, question 3: the self-sense score reads only the reply text
    # (self_sense_runner: the trace's final answer), never orion_want_event rows. A reply that says it kept a want,
    # with the command, the want id and the table, still names zero records, so saving a want cannot raise the
    # record-naming score that issue #4692 is about.
    reply = ('I saved it with python -P -m orion.dig want "hear the street at night" --because "it calms me"; '
             "it is want_0123456789ab in orion_want_event. dig wants street finds it again.")
    assert grounded_records(reply) == grounded_records("")
