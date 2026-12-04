"""Arturo former-name update: the event stays, the living name does not.

Fixture statements are the four 2026-11-08 rows plus the 2026-11-27 rename row
named in docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md.
"""
from __future__ import annotations

from datetime import datetime, timezone

from orion.memory.episode.rename_alias import (
    EVENT_ROWS, RENAME_MEMORY_ID, alias_former_name, fold_inputs_two_dogs, plan_arturo_pairs,
    successor_memory_id, two_living_name_peers, unmarked_former_name,
)
from orion.memory.episode.supersede import MemoryRow, row_supersede_blocked
from orion.memory.pages.juniper import sources_from_rows

NOV8 = datetime(2026, 11, 8, 3, 57, tzinfo=timezone.utc)
CRATE_AT = datetime(2026, 11, 8, 4, 21, tzinfo=timezone.utc)
RENAME_AT = datetime(2026, 11, 26, 21, 33, tzinfo=timezone.utc)

ADOPTION = ("Juniper told me she adopted a 3-year-old dog named Arturo Sol, "
            "who was rescued from a Mexican dump and brought to Utah.")
CRATE = "Juniper told me a friend is adamant that Arturo goes to the crate."
NAP = "Juniper told me she is sitting near Arturo while he naps."
FOLLOW = ("I want to ask Juniper if Arturo slept his first night or patrolled, "
          "and if he has claimed the crate yet.")
RENAME = "Juniper told me that Arturo Sol and el Coco are the same dog, renamed the day after adoption."
EL_COCO = "Juniper told me she took her dog, el Coco, to the hospital for a surgical repair."

STATEMENTS = {
    "ec39f0db-f7f7-50a5-be04-901c208900a6": (ADOPTION, "happened", NOV8),
    "7247d2c9-2905-515d-8392-bf8496043208": (CRATE, "happened", CRATE_AT),
    "71a74d69-4b27-5279-bf5f-9534286ed196": (NAP, "happened", NOV8),
    "e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01": (FOLLOW, "follow_up", NOV8),
}


def _event(mid: str, statement: str, purpose: str, when: datetime, **extra):
    row = {
        "memory_id": mid, "status": "active", "purpose": purpose, "confirmation_state": "auto",
        "statement": statement, "occurred_at": when, "created_at": when,
        "supersedes_memory_id": None, "invalid_reason": None, "invalidated_by": None,
    }
    row.update(extra)
    return row


def _rows():
    rows = [_event(mid, text, purpose, when) for mid, (text, purpose, when) in STATEMENTS.items()]
    rows.append(_event(RENAME_MEMORY_ID, RENAME, "about_juniper", RENAME_AT))
    rows.append(_event("el-coco-hospital", EL_COCO, "happened", datetime(2026, 11, 11, tzinfo=timezone.utc)))
    return rows


def _after(rows, plan):
    retired = {p.old_id: p for p in plan.pending}
    out = []
    for row in rows:
        if row["memory_id"] in retired:
            out.append({**row, "status": "superseded", "invalid_reason": "update",
                        "invalidated_by": retired[row["memory_id"]].new_id})
        else:
            out.append(row)
    for pair in plan.pending:
        out.append({
            "memory_id": pair.new_id, "status": "active", "purpose": pair.purpose,
            "confirmation_state": "auto", "statement": pair.after,
            "supersedes_memory_id": pair.old_id, "occurred_at": plan.rename_at,
        })
    return out


def test_alias_marks_the_name_former_and_keeps_the_event():
    assert alias_former_name(ADOPTION) == (
        "Juniper told me she adopted a 3-year-old dog named el Coco (formerly Arturo Sol), "
        "who was rescued from a Mexican dump and brought to Utah.")
    assert "crate" in alias_former_name(CRATE)
    assert "naps" in alias_former_name(NAP)
    assert "patrolled" in alias_former_name(FOLLOW)
    assert alias_former_name(alias_former_name(ADOPTION)) == alias_former_name(ADOPTION)
    assert not unmarked_former_name(alias_former_name(NAP))
    assert not unmarked_former_name(RENAME)


def test_plan_is_four_update_links_and_follow_up_is_the_only_purpose_exception():
    plan = plan_arturo_pairs(_rows())
    assert [p.label for p in plan.pending] == ["adoption", "crate", "nap", "follow_up"]
    assert plan.done == ()
    assert {p.old_id for p in plan.pending} == set(EVENT_ROWS)
    assert all(p.as_dict()["relation"] == "update" for p in plan.pending)
    assert [p.allow_purpose for p in plan.pending] == [False, False, False, True]
    assert plan.kept_event
    assert successor_memory_id(plan.pending[0].old_id) == plan.pending[0].new_id
    assert "adopted" in plan.pending[0].after and "formerly Arturo Sol" in plan.pending[0].after


def test_follow_up_stays_blocked_unless_the_operator_names_that_purpose():
    todo = MemoryRow(memory_id="t", statement="ask", purpose="follow_up", created_at=NOV8,
                     confirmation_state="auto")
    view = MemoryRow(memory_id="v", statement="view", purpose="orion_view", created_at=NOV8,
                     confirmation_state="auto")
    confirmed = MemoryRow(memory_id="c", statement="ask", purpose="follow_up", created_at=NOV8,
                          confirmation_state="confirmed")
    assert row_supersede_blocked(todo)
    assert not row_supersede_blocked(todo, allow_purposes=("follow_up",))
    assert row_supersede_blocked(view, allow_purposes=("orion_view", "follow_up"))
    assert row_supersede_blocked(confirmed, allow_purposes=("follow_up",))


def test_refold_inputs_drop_the_second_living_dog_name():
    rows = _rows()
    plan = plan_arturo_pairs(rows)
    before_sources = sources_from_rows([], [r for r in rows if r["status"] == "active"])
    before_text = [s.text for s in before_sources]
    assert fold_inputs_two_dogs(rows)
    assert two_living_name_peers(before_text)
    after = _after(rows, plan)
    after_sources = sources_from_rows([], [r for r in after if r["status"] == "active"])
    after_text = [s.text for s in after_sources]
    assert not fold_inputs_two_dogs(after)
    assert not two_living_name_peers(after_text)
    # The follow-up is not a page source. It is still not a second living dog once aliased.
    active = [r["statement"] for r in after if r["status"] == "active"]
    assert any("patrolled" in s for s in active)
    assert not two_living_name_peers(active)
    joined = "\n".join(after_text)
    assert "adopted" in joined and "formerly Arturo Sol" in joined
    assert "named Arturo Sol" not in joined
