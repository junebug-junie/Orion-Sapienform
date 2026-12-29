"""What counts as an outage. Invented messages, no words."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.memory.threads.outage import KeepRow, MessageProof, Receipt, Watch, judge, works_again

NOW = datetime(2026, 12, 29, 20, tzinfo=timezone.utc)
KEEP_OFF, BLOCK_OFF = Watch(keep=False), Watch(block=False)
GOOD, NONE, UNREAD, OLD = Receipt("sha", "ok"), Receipt(), Receipt("sha", "unread"), Receipt(hub=None)


def ago(**kw):
    return NOW - timedelta(**kw)


def msg(minutes, *receipts, reply=True, keep=None, asked=True):
    return MessageProof(f"m{minutes}", ago(minutes=minutes), reply, receipts, keep, asked)


def six(receipt, n=6):
    return [msg(10 + i, receipt) for i in range(n)]


def one(hours, keep=None):
    return [MessageProof("m", ago(hours=hours), True, (), keep)]


# --- receipts ---------------------------------------------------------------------------------

@pytest.mark.parametrize("receipt, reason", [(NONE, "no_receipt"), (UNREAD, "block_unread"), (GOOD, None), (OLD, None)])
def test_six_answered_messages(receipt, reason):
    found = judge(six(receipt), NOW, KEEP_OFF)
    assert (found.reason if found else None) == reason
    if found:
        assert (found.messages, found.first_said_at) == (6, ago(minutes=15))
    assert judge(six(receipt, 5), NOW, KEEP_OFF) is None, "five say nothing yet"


def test_five_bad_and_then_one_good_is_no_outage():
    assert judge([*(msg(20 + i, NONE) for i in range(5)), msg(1, GOOD)], NOW, KEEP_OFF) is None
    assert judge([*(msg(20 + i, UNREAD) for i in range(5)), msg(1, GOOD)], NOW, KEEP_OFF) is None
    # The good one is seven back, so it is not among the last six.
    assert judge([*six(NONE), msg(60, GOOD)], NOW, KEEP_OFF).reason == "no_receipt"


def test_a_message_is_good_when_any_of_its_runs_is():
    """A durable message with two runs, and one whose saved reply was handed back by a bare record."""
    assert judge([msg(i, NONE, GOOD) for i in range(6)], NOW, KEEP_OFF) is None
    assert judge([msg(i, UNREAD, GOOD) for i in range(6)], NOW, KEEP_OFF) is None
    assert judge([msg(i, OLD, NONE) for i in range(6)], NOW, KEEP_OFF).reason == "no_receipt"
    assert judge([msg(i, NONE, NONE) for i in range(3)], NOW, KEEP_OFF) is None, "messages are counted, not runs"


@pytest.mark.parametrize("extra", [msg(1, NONE, reply=False), msg(1), msg(1, NONE, asked=False)])
def test_no_reply_no_usable_run_and_an_unasked_message_do_not_count(extra):
    assert judge([*six(NONE, 5), extra], NOW, KEEP_OFF) is None


# --- the keeper -------------------------------------------------------------------------------

def test_a_keeper_that_was_never_woken_is_found():
    found = judge([*one(3), *one(2), *one(1)], NOW, BLOCK_OFF)
    assert (found.reason, found.messages, found.first_said_at) == ("not_kept", 2, ago(hours=3))


@pytest.mark.parametrize("hours, keep, reason", [
    (1.9, None, None),
    (2, None, "not_kept"),
    (71, None, "not_kept"),
    (73, None, None),
    (5, KeepRow(finished_at=ago(hours=4)), None),
    (5, KeepRow(refused_at=ago(minutes=30)), None),
    (5, KeepRow(refused_at=ago(minutes=31)), "not_kept"),
    (11.9, KeepRow(refused_at=ago(minutes=1)), None),
    (12, KeepRow(refused_at=ago(minutes=1)), "too_hot"),
    (13, KeepRow(finished_at=ago(hours=9), refused_at=ago(minutes=1)), None),       # the second read of a finished one waits
])
def test_the_keepers_rows(hours, keep, reason):
    found = judge(one(hours, keep), NOW, BLOCK_OFF)
    assert (found.reason if found else None) == reason


def test_on_a_hot_afternoon_the_messages_behind_the_refused_one_are_no_outage():
    """They have no row: the keeper goes oldest first and stops at a refusal."""
    hot = [*one(6, KeepRow(refused_at=ago(minutes=3))), *one(5), *one(4)]
    assert judge(hot, NOW, BLOCK_OFF) is None
    found = judge([*hot, *one(12.5)], NOW, BLOCK_OFF)
    assert (found.reason, found.messages) == ("too_hot", 1)


def test_an_unasked_message_is_sorted_too():
    assert judge([msg(180, asked=False)], NOW, BLOCK_OFF).reason == "not_kept"


# --- what is on, and since when ---------------------------------------------------------------

def test_a_part_that_is_off_is_no_outage():
    broken = [*six(NONE), *one(5)]
    assert judge(broken, NOW).reason == "no_receipt", "the receipts go first"
    assert judge(broken, NOW, BLOCK_OFF).reason == "not_kept"
    assert judge(broken, NOW, KEEP_OFF).reason == "no_receipt"
    assert judge(broken, NOW, Watch(keep=False, block=False)) is None


def test_what_was_said_before_a_part_was_on_does_not_count():
    broken = [*six(NONE), *one(5)]
    assert judge(broken, NOW, Watch(keep_from=ago(hours=4), block_from=ago(minutes=12))) is None
    # A refusal of an old message still explains why the new ones wait.
    waits = [*one(60, KeepRow(refused_at=ago(minutes=3))), *one(5)]
    assert judge(waits, NOW, Watch(block=False, keep_from=ago(hours=6))) is None
    assert judge(one(5), NOW, Watch(block=False, keep_from=ago(hours=6))).reason == "not_kept"


# --- the end ----------------------------------------------------------------------------------

def test_it_works_again_only_when_something_went_right_since():
    since = ago(hours=1)
    assert works_again("not_kept", one(80, KeepRow(finished_at=ago(minutes=5))), since)
    assert not works_again("not_kept", one(80), since), "too old to be looked at is not sorted"
    assert not works_again("too_hot", one(5, KeepRow(finished_at=ago(hours=2))), since)
    assert works_again("no_receipt", [msg(5, UNREAD)], since)
    assert not works_again("block_unread", [msg(5, UNREAD)], since)
    assert works_again("block_unread", [msg(5, GOOD)], since)
    assert not works_again("no_receipt", [msg(90, GOOD)], since)


def test_one_run_that_was_not_offered_the_block_breaks_the_six_and_one_of_somebody_else_does_not():
    off, others = msg(0, Receipt(hub="off")), msg(0, Receipt(hub="not_hers"))
    assert judge([*six(NONE), off], NOW, KEEP_OFF) is None
    assert judge([*six(NONE), others], NOW, KEEP_OFF).messages == 6
    assert judge([msg(i, Receipt(hub="not_hers")) for i in range(6)], NOW, KEEP_OFF) is None


@pytest.mark.parametrize("lost, reason", [(5, "no_receipt"), (3, "no_receipt"), (1, "block_unread")])
def test_six_that_were_lost_or_unread_are_an_outage_whatever_the_mix(lost, reason):
    assert judge([msg(i, NONE if i < lost else UNREAD) for i in range(6)], NOW, KEEP_OFF).reason == reason
    assert judge([msg(i, NONE if i < lost else UNREAD) for i in range(5)] + [msg(5, GOOD)], NOW, KEEP_OFF) is None
