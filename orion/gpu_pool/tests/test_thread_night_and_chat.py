"""What a chat turn of Juniper's meets while the night telling holds gpu1 (memory.thread_night). The real config, the real scheduler."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.scheduler import CardLive, Grant, Recall, RoleLive, schedule
from orion.gpu_pool.tests.test_scheduler import T0, lease

CFG = load_pool_config()
ROLES = {r: RoleLive(r, True, 1, 131072, False) for r in ("chat", "agent", "fast")}
CARDS = {c: CardLive(c) for c in CFG.cards}


def night(**kw):
    """The hold as orion-durable-runs asks for it: the request says background, and that wins over the route's own word."""
    return lease("memory_distill", kw.pop("status", "granted"), kw.pop("role", "agent"), priority="background", kind="hold", lease_id="night", granted_at=T0, age=60, **kw)


def call(status="granted"):
    return lease("memory_distill", status, "agent" if status == "granted" else None, priority="background", lease_id="call", hold_lease_id="night")


def got(*leases):
    out = schedule(CFG, ROLES, CARDS, list(leases), T0)
    return {d.lease_id: d.role for d in out if isinstance(d, Grant)}, [d for d in out if isinstance(d, Recall)]


def test_a_chat_reply_has_its_own_card_and_never_waits_for_the_night():
    grants, recalls = got(night(), call(), lease("chat", priority="interactive", lease_id="reply"))
    assert grants == {"reply": "chat"} and recalls == []
    assert CFG.classes["memory_distill"].roles == ["agent"]      # and the night can never go to the chat card, lent or not


@pytest.mark.parametrize("work_class", ["judge", "agent"])
def test_what_a_turn_does_ask_of_gpu1_goes_between_two_calls_of_the_night_and_waits_for_one_that_runs(work_class):
    one = lease(work_class, priority="system", lease_id="turn")
    assert got(night(), one)[0] == {"turn": "agent"}
    assert "turn" not in got(night(), call(), one)[0]      # this wait is why the night makes no new call while a chat turn is open


def test_with_its_seat_given_back_the_night_stands_behind_whatever_the_turn_asks():
    one = lease("judge", priority="system", lease_id="turn")
    assert got(night(status="queued", role=None), one)[0] == {"turn": "agent"}


def test_the_day_dream_waits_for_the_whole_hold_so_the_night_lets_it_go_first():
    """Both are background holds on one seat. That is why the night's clock waits for the dream (thread_night_poll)."""
    dream = lease("memory_distill", priority="background", kind="hold", lease_id="dream")
    assert "dream" not in got(night(), dream)[0]
