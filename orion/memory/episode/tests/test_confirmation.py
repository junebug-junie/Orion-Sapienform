"""Memory confirmation loop: card wording, source monitoring, ids, and the recall predicate.

Pure tests (no database). The Postgres-backed loop is in test_confirmation_pg.py.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import get_args

import pytest

from orion.memory.episode import confirmation as c
from orion.memory.episode.validate import INTERNAL_CHANNELS, UNJUDGED_STAKES_LABEL
from orion.schemas.memory_episode import Channel, HIGH_STAKES_REASONS, Voice

AT = datetime(2026, 10, 3, 15, 0, tzinfo=timezone.utc)
# Phrases that present a memory as something Juniper said or the two of them worked out.
# ("not from anything you told me" is the disclaimer, not an attribution.)
JUNIPER_FRAMES = re.compile(r"\byou told me something\b|\byou (said|mentioned)\b|\bwe worked out\b", re.I)


def _q(**kw) -> str:
    base = dict(statement="Juniper said things with her neighbor have felt asymmetric lately.", voice="juniper_said",
                channel="chat", stakes_reason="family_relationships", occurred_at=AT)
    base.update(kw)
    return c.render_question(**base)


def test_example_card_reads_in_orions_voice():
    q = _q()
    assert q.startswith("You told me something on Oct 3, and I wrote it down like this:")
    assert "“Juniper said things with her neighbor have felt asymmetric lately.”" in q
    assert "family" in q
    assert q.endswith("Want me to remember that?")


def test_every_high_stakes_category_has_its_own_card_wording():
    """Each stakes category's consumer is its line on the card: no category may fall through to
    the generic wording, and no two categories may share a line (a category with no distinct
    behavior would be a label without a consumer)."""
    assert set(c.WHY_BY_REASON) == set(HIGH_STAKES_REASONS)
    assert len(set(c.WHY_BY_REASON.values())) == len(c.WHY_BY_REASON)
    for reason, why in c.WHY_BY_REASON.items():
        assert why in _q(stakes_reason=reason, voice="orion_thought")
        assert c.WHY_UNJUDGED not in _q(stakes_reason=reason, voice="orion_thought")


@pytest.mark.parametrize("reason", [UNJUDGED_STAKES_LABEL, None, "", "something_new"])
def test_uncategorized_high_stakes_says_so(reason):
    assert c.WHY_UNJUDGED in _q(stakes_reason=reason)


def test_direction_and_identity_cards_close_with_their_own_question():
    assert _q(stakes_reason="orion_asks_direction").endswith("Is that the right direction?")
    assert _q(stakes_reason="identity_conclusion_about_juniper", voice="orion_thought").endswith(
        "Is that fair, and should I keep it?")


@pytest.mark.parametrize("voice", ["juniper_said", "worked_out_together"])
def test_identity_card_on_her_own_words_never_says_she_did_not_say_it(voice):
    """Regression (2026-10-06): a verified direct quote was framed 'You told me...' and then 'not
    something you said in so many words'."""
    q = _q(stakes_reason="identity_conclusion_about_juniper", voice=voice)
    assert "not something you said" not in q and "Is that fair" not in q
    assert c.WHY_IDENTITY_QUOTED in q and q.endswith("Want me to remember that?")


def test_identity_card_on_orions_inference_still_says_it_is_a_read():
    for kw in ({"voice": "orion_thought"}, {"voice": "juniper_said", "channel": "reverie"}):
        q = _q(stakes_reason="identity_conclusion_about_juniper", **kw)
        assert "not something you said in so many words" in q


@pytest.mark.parametrize("channel", sorted(INTERNAL_CHANNELS))
@pytest.mark.parametrize("voice", list(get_args(Voice)))
def test_reverie_derived_memory_is_never_asked_as_something_juniper_said(channel, voice):
    """Source monitoring: an internal-channel memory is Orion's own, whatever voice it carries."""
    q = _q(channel=channel, voice=voice)
    assert not JUNIPER_FRAMES.search(q.split("“")[0]), q
    assert "not from anything you told me" in q


@pytest.mark.parametrize("channel", list(get_args(Channel)))
@pytest.mark.parametrize("voice", list(get_args(Voice)))
def test_only_a_chat_juniper_voice_is_framed_as_hers(channel, voice):
    frame = _q(channel=channel, voice=voice).split("“")[0]
    hers = bool(JUNIPER_FRAMES.search(frame))
    assert hers == (channel == "chat" and voice in ("juniper_said", "worked_out_together")), frame


def test_orion_thought_from_chat_is_framed_as_orions_own_take():
    frame = _q(voice="orion_thought").split("“")[0]
    assert "my own take" in frame and not JUNIPER_FRAMES.search(frame)


def test_statement_is_quoted_whole_and_long_ones_are_cut():
    q = _q(statement="  spaced   out\nstatement  ")
    assert "“spaced out statement”" in q
    long_q = _q(statement="word " * 200)
    quoted = long_q.split("“")[1].split("”")[0]
    assert len(quoted) == c.MAX_STATEMENT_CHARS and quoted.endswith("…")


def test_date_falls_back_to_created_at_and_is_omitted_when_unknown():
    assert "on Oct 3" in _q(occurred_at=None, created_at=AT)
    assert _q(occurred_at=None, created_at=None).startswith("You told me something, and")


@pytest.mark.parametrize("at, day", [
    (datetime(2026, 12, 17, 2, 47, tzinfo=timezone.utc), "Dec 16"),  # winter: 19:47 the evening before
    (datetime(2026, 7, 9, 5, 30, tzinfo=timezone.utc), "Jul 8"),     # summer time: 23:30 the evening before
    (datetime(2026, 7, 9, 6, 30, tzinfo=timezone.utc), "Jul 9"),     # 00:30 the same day
    (datetime(2026, 12, 17, 2, 47), "Dec 16"),                       # a naive time is UTC
])
def test_the_card_names_the_day_juniper_lived_not_the_utc_day(at, day):
    """Regression (2026-12-22): an evening chat was shown as the next day."""
    assert f"on {day}," in _q(occurred_at=at)
    assert f"on {day}," in _q(occurred_at=None, created_at=at)


def test_the_card_date_follows_the_given_timezone():
    assert "on Dec 17," in _q(occurred_at=datetime(2026, 12, 17, 2, 47, tzinfo=timezone.utc), tz_name="Europe/Paris")


def test_ids_are_deterministic_and_round_trip():
    mid = str(uuid.uuid4())
    loop = c.loop_id_for(mid)
    assert loop == f"memory-confirm-{mid}"
    assert c.memory_id_from_loop(loop) == mid
    assert c.ask_id_for(loop) == c.ask_id_for(loop) != c.ask_id_for(c.loop_id_for(str(uuid.uuid4())))
    assert c.outcome_id_for("a") == c.outcome_id_for("a") != c.outcome_id_for("b")
    for bad in ("open-loop-1", "memory-confirm-not-a-uuid", "", None):
        assert c.memory_id_from_loop(bad) is None


def test_resolution_maps_to_verdict_and_card_status():
    assert c.RESOLUTION_VERDICT == {"confirmed": "resolved", "revised": "resolved", "rejected": "dismissed"}
    assert c.RESOLUTION_ASK_STATUS == {"confirmed": "answered", "revised": "answered", "rejected": "dismissed"}


def test_outcome_to_apply_reads_resolution_and_ask_from_features():
    row = {"outcome_id": "o", "loop_id": "memory-confirm-x", "verdict": "resolved", "actor": "juniper",
           "note": None, "features_at_close": '{"resolution": "Confirmed", "ask_id": "a"}'}
    o = c.OutcomeToApply.from_row(row)
    assert (o.resolution, o.ask_id, o.note) == ("confirmed", "a", "")
    assert c.OutcomeToApply(outcome_id="o", loop_id="l", verdict="resolved", note="",
                            features={"resolution": "maybe"}).resolution is None


def test_revision_problem_is_structural_not_a_word_list():
    assert c.revision_problem("", "x") == "revised_needs_note"
    assert c.revision_problem("no that's wrong", None) == "revised_too_short"
    assert c.revision_problem(" A b c d e f ", "a B c  d e f") == "revised_unchanged"
    assert c.revision_problem("a b c d e f g", "a b c d e f") is None


def test_no_recall_predicate_ships_without_a_reader():
    """Review of #2517: recall exclusion of rejected memories lands with the Stage 2 recall PR (F),
    which is its first reader. A predicate with no reader is a label without a consumer."""
    assert not hasattr(c, "RECALLABLE_WHERE")


def test_local_day_start_uses_juniper_timezone():
    assert c.local_day_start(datetime(2026, 10, 7, 5, 30, tzinfo=timezone.utc)) == datetime(
        2026, 10, 6, 6, 0, tzinfo=timezone.utc)
    assert c.local_day_start(datetime(2026, 10, 7, 6, 30, tzinfo=timezone.utc)) == datetime(
        2026, 10, 7, 6, 0, tzinfo=timezone.utc)


def test_daily_report_names_every_state_the_loop_writes():
    """Each confirmation state the loop writes has a reader that says it in words (the daily
    old-vs-new report), so no state is a label nothing shows."""
    import inspect

    from orion.memory.episode.report import CONFIRMATION_FLAG

    src = inspect.getsource(c)
    # Every state the module sets or filters on (SET and WHERE clauses alike).
    named = set(re.findall(r"confirmation_state = '([a-z_]+)'", src))
    # f-string SQL (the own-thought settle) is read rendered, so its states count too.
    named |= set(re.findall(r"confirmation_state = '([a-z_]+)'", c.SETTLE_OWN_THOUGHTS_SQL))
    assert named == {"pending_confirmation", "unconfirmed", "confirmed", "rejected", "corrected", "own_thought"}
    assert named <= set(CONFIRMATION_FLAG)
    assert "auto" not in CONFIRMATION_FLAG


def test_ungrounded_name_card_says_why_it_is_asking():
    """Validator label from the situation-graph writer fixes: the card names the reason instead of
    falling through to the generic "couldn't tell how personal" line."""
    q = _q(stakes_reason="ungrounded_name", voice="juniper_said")
    assert c.WHY_BY_VALIDATOR_LABEL["ungrounded_name"] in q
    assert c.WHY_UNJUDGED not in q


def test_settle_own_thoughts_sql_runs_on_both_drivers_and_moves_only_orion_thought():
    """Issue #3840. No bind parameters and no '%': asyncpg (tick) and psycopg (script) run it as is."""
    sql = c.SETTLE_OWN_THOUGHTS_SQL
    assert "%" not in sql and "$" not in sql
    assert "m.voice = 'orion_thought'" in sql
    assert "'pending_confirmation', 'unconfirmed', 'not_asked'" in sql
    assert "SET confirmation_state = 'own_thought'" in sql
    assert "status = 'withdrawn'" in sql and "'orion_thought_never_asked'" in sql
    assert "answer_detail" not in sql  # a camera-migration column; not every memory DB has it
    # Her answer, not yet applied, wins: such rows are left for the applier.
    assert "FROM attention_loop_outcome o" in sql


def test_opener_never_selects_orion_thought():
    """Backstop: even a row stuck in pending_confirmation in Orion's voice never gets a card."""
    import inspect

    src = inspect.getsource(c.open_cards)
    assert "AND voice NOT IN ('orion_thought', 'someone_said')" in src
    assert "AND m.voice NOT IN ('orion_thought', 'someone_said')" in c._SKIP_REJECTED_SQL


def test_tick_settles_own_thoughts_after_answers_and_before_the_opener():
    import inspect

    src = inspect.getsource(c.run_tick)
    assert src.index("pending_outcomes(") < src.index("settle_own_thoughts(") < src.index("open_cards(")
