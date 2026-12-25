"""An investigation or a review that Prime asked for never lands on chat's card (Orion's second review of PR #5927, question 3).

It used class metacog, which may borrow chat's card while Juniper lends it. A call of up to 120 s there would hold up her turn, or a thought of Orion's."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.scheduler import CardLive, Recall, schedule
from orion.gpu_pool.tests.test_scheduler import T0, grants, lease, live
from orion.llm.routes import BACKGROUND_LLM_ROUTES, METACOG_LLM_ROUTES

ROOT = Path(__file__).resolve().parents[3]
CFG = load_pool_config(ROOT / "config/gpu_pool.yaml")
LENT = {c: CardLive(c, lent=True, swapped_in=frozenset({"agent-gpu2"} if c == "gpu2" else ())) for c in CFG.cards}
ROLES = {k: v for k, v in live().items() if k in CFG.roles}


def _placed(work_class: str, busy: list[str]) -> str | None:
    held = [lease("fast" if role == "fast" else "agent", "granted", role) for role in busy for _ in range(ROLES[role].slots)]
    asks = lease(work_class, lease_id="ask", priority="background", age=30)
    return grants(schedule(CFG, ROLES, LENT, [*held, asks], T0)).get("ask")


def test_with_every_declared_card_busy_it_waits_and_never_takes_chats_lent_card():
    busy = ["fast", "agent", "agent-gpu2"]
    assert _placed("metacog", [*busy, "agent-deep"]) == "chat"      # what the class it used before does
    assert _placed("commission", [*busy, "agent-deep"]) is None and _placed("commission", busy) is None
    for n in range(3):
        assert _placed("commission", busy[:n]) == busy[n]


@pytest.mark.parametrize("role,recalled", [("fast", False), ("agent", True)])
def test_a_waiting_owner_does_not_cut_off_a_call_on_the_fast_card(role, recalled):
    # A recalled call is stopped after 60 s, billed and lost. On the agent cards it is a borrower, as class metacog is.
    n = ROLES[role].slots
    held = [lease("commission", "granted", role, priority="background", lease_id="ours"), *[lease(role, "granted", role) for _ in range(n - 1)]]
    others = [lease("agent", "granted", r) for r in ("agent", "agent-gpu2", "agent-deep", "chat") if r != role]
    got = schedule(CFG, ROLES, LENT, [*held, *others, lease(role, age=30)], T0)
    assert any(isinstance(d, Recall) and d.lease_id == "ours" for d in got) == recalled


@pytest.mark.parametrize("verb", ["investigate_thread", "review_finding"])
def test_the_pool_places_it_where_its_family_and_verbs_say(verb):
    families = yaml.safe_load((ROOT / "config/physiology/families.yaml").read_text(encoding="utf-8"))["families"]
    lanes = yaml.safe_load((ROOT / f"orion/cognition/verbs/{verb}.yaml").read_text(encoding="utf-8"))["physiology"]["lanes"]
    assert CFG.classes["commission"].roles == families["explore.investigation"]["lanes"] == lanes
    assert (CFG.routes["commission"].work_class, CFG.routes["commission"].priority) == ("commission", "background")
    assert "commission" in BACKGROUND_LLM_ROUTES & METACOG_LLM_ROUTES
