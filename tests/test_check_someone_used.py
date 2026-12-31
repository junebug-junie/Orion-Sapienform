"""The 28-day check of the people Orion opened (scripts/check_someone_used.py). Every name is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.person_model.resolve import People
from scripts.check_someone_used import judge

T = datetime(2027, 1, 5, tzinfo=timezone.utc)
D = timedelta(days=1)
PEOPLE = People([{"person_id": "person-a", "display_name": "", "role": "other", "status": "met", "merged_into": None, "said_name": "Ada"}],
                [{"person_id": "person-a", "source_kind": "handle", "source_ref": "reddit:ada", "decided_by": "orion", "evidence_ref": None}])
CITE = {"kind": "exchange", "ref": "chat_history_log:1"}
NEW = {"kind": "exchange", "ref": "chat_history_log:2"}
PARTS = [{"ref": "chat_history_log:1", "s": "reddit:ada", "at": T}, {"ref": "chat_history_log:2", "s": "reddit:ada", "at": T + 3 * D}]


def ev(n, action, at, cites=(CITE,), **kw):
    return {"event_id": f"someoneev_{n}", "person_id": "person-a", "action": action, "because": "b", "cites": list(cites), "at": at, "stored_at": at, **kw}


OPEN, MATTERS = ev(1, "open", T + D), ev(2, "matters", T + D)


def want(at, **kw):
    return {"want_id": "want_000000000001", "about": [], "wait_for": None, "stored_at": at, **kw}


def result(events, wants=(), parts=PARTS):
    return judge(events, PEOPLE, parts, wants, T, T + 28 * D)["result"]


def test_nobody_marked_is_not_used_and_marked_with_nothing_after_is_failed():
    assert result([]) == result([OPEN]) == "not used"
    assert result([OPEN, MATTERS]) == "failed"


@pytest.mark.parametrize("wants", [[want(T + 2 * D, about=["someone:person-a"])], [want(T + 2 * D, wait_for="someone:person-a")]])
def test_a_want_after_it_passes_and_one_before_it_does_not(wants):
    assert result([MATTERS], wants) == "passed"
    assert result([MATTERS], [{**wants[0], "stored_at": T}]) == "failed"
    assert result([MATTERS], wants, parts=[]) == "failed"  # they never said anything themselves


@pytest.mark.parametrize("action", ["asked", "answered", "changed"])
def test_an_act_counts_when_it_cites_words_stored_after_it(action):
    extra = {"owes": "them", "open_kind": "question", "words": "q"} if action == "asked" else {}
    assert result([MATTERS, ev(3, action, T + 4 * D, [NEW], **extra)]) == "passed"
    assert result([MATTERS, ev(3, action, T + 4 * D, [CITE], **extra)]) == "failed"
    assert result([MATTERS, ev(3, action, T + 4 * D, [{"kind": "sighting", "ref": "vision_visit_belief:b"}], **extra)]) == "failed"


def test_what_came_after_the_28_days_does_not_count():
    assert result([MATTERS], [want(T + 29 * D, about=["someone:person-a"])]) == "failed"
