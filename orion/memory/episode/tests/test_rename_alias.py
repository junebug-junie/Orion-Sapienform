"""Former-name update: the event stays, the living name does not.

Example text: the statements are made up, in the shape of the four event rows and the rename
row. The two names come from the module under test, because it matches on them.
"""
from __future__ import annotations

from datetime import datetime, timezone

from orion.memory.episode.rename_alias import (
    CURRENT_NAME, EVENT_ROWS, FORMER_FULL, FORMER_SHORT, RENAME_MEMORY_ID, alias_former_name, event_time, fold_inputs_two_dogs,
    page_juniper_statements, plan_arturo_pairs, successor_memory_id, two_living_name_peers,
    unexpected_living_arturo, unmarked_former_name,
)
from orion.memory.episode.supersede import MemoryRow, row_supersede_blocked
from orion.memory.pages.juniper import sources_from_rows

NOV8 = datetime(2026, 11, 8, 3, 57, tzinfo=timezone.utc)
CRATE_AT = datetime(2026, 11, 8, 4, 21, tzinfo=timezone.utc)
RENAME_AT = datetime(2026, 11, 26, 21, 33, tzinfo=timezone.utc)

ADOPTION = (f"Juniper told me she adopted a 5-year-old dog named {FORMER_FULL}, "
            "who was found at a market and brought to Ohio.")
CRATE = f"Juniper told me her neighbour is adamant that {FORMER_SHORT} goes to the basket."
NAP = f"Juniper told me she is sitting near {FORMER_SHORT} while he naps."
FOLLOW = (f"I want to ask Juniper if {FORMER_SHORT} slept his first night or patrolled, "
          "and if he has claimed the basket yet.")
RENAME = f"Juniper told me that {FORMER_FULL} and {CURRENT_NAME} are the same dog, renamed the day after adoption."
EL_COCO = f"Juniper told me she took her dog, {CURRENT_NAME}, to the river for a swim."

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
    rows.append(_event("el-coco-event", EL_COCO, "happened", datetime(2026, 11, 11, tzinfo=timezone.utc)))
    return rows


def _after(rows, plan):
    retired = {p.old_id: p for p in plan.pending}
    by_id = {r["memory_id"]: r for r in rows}
    out = []
    for row in rows:
        if row["memory_id"] in retired:
            out.append({**row, "status": "superseded", "invalid_reason": "update",
                        "invalidated_by": retired[row["memory_id"]].new_id})
        else:
            out.append(row)
    for pair in plan.pending:
        old = by_id[pair.old_id]
        out.append({
            "memory_id": pair.new_id, "status": "active", "purpose": pair.purpose,
            "confirmation_state": "auto", "statement": pair.after,
            "supersedes_memory_id": pair.old_id, "occurred_at": event_time(old),
            "due_after": old.get("due_after"),
        })
    return out


def test_alias_marks_the_name_former_and_keeps_the_event():
    assert alias_former_name(ADOPTION) == (
        f"Juniper told me she adopted a 5-year-old dog named {CURRENT_NAME} (formerly {FORMER_FULL}), "
        "who was found at a market and brought to Ohio.")
    assert "basket" in alias_former_name(CRATE)
    assert "naps" in alias_former_name(NAP)
    assert "patrolled" in alias_former_name(FOLLOW)
    assert alias_former_name(alias_former_name(ADOPTION)) == alias_former_name(ADOPTION)
    assert not unmarked_former_name(alias_former_name(NAP))
    assert not unmarked_former_name(RENAME)
    assert not unmarked_former_name(
        f"I want to ask Juniper if {CURRENT_NAME} ever turned around for the name {FORMER_SHORT}.")
    assert unmarked_former_name(f"Juniper told me she adopted a dog named {FORMER_FULL}.")
    assert unmarked_former_name(f"Juniper told me {FORMER_SHORT} is settling in.")


def test_a_rename_stored_as_the_dog_ending_is_restated_once():
    from orion.memory.episode.rename_alias import restate_rename_not_death

    raw = (f"Juniper told me the dog formerly named {FORMER_FULL} is no more, "
           f"and he has been renamed {CURRENT_NAME}.")
    fixed = f"Juniper told me the dog formerly named {FORMER_FULL} has been renamed {CURRENT_NAME}."
    assert restate_rename_not_death(raw) == fixed
    assert restate_rename_not_death(fixed) == fixed
    assert restate_rename_not_death("The old basket is no more.") == "The old basket is no more."
    assert not unmarked_former_name(fixed)
    from scripts.arturo_rename_supersede import RESTATE_UPDATE_SQL, death_misreads
    compact = " ".join(RESTATE_UPDATE_SQL.split())
    assert "SET statement = %s" in compact
    assert "confirmation_state" not in compact
    rows = death_misreads([
        {"memory_id": "49a3fd94", "status": "active", "confirmation_state": "pending_confirmation",
         "statement": raw},
        {"memory_id": "other", "status": "active", "confirmation_state": "auto",
         "statement": "The old basket is no more."},
    ])
    assert [r["memory_id"] for r in rows] == ["49a3fd94"]
    assert rows[0]["after"] == fixed
    assert rows[0]["confirmation_state"] == "pending_confirmation"


def test_plan_is_four_update_links_and_follow_up_is_the_only_purpose_exception():
    plan = plan_arturo_pairs(_rows())
    assert [p.label for p in plan.pending] == ["adoption", "crate", "nap", "follow_up"]
    assert plan.done == ()
    assert {p.old_id for p in plan.pending} == set(EVENT_ROWS)
    assert all(p.as_dict()["relation"] == "update" for p in plan.pending)
    assert [p.allow_purpose for p in plan.pending] == [False, False, False, True]
    assert plan.kept_event
    assert successor_memory_id(plan.pending[0].old_id) == plan.pending[0].new_id
    assert "adopted" in plan.pending[0].after and f"formerly {FORMER_FULL}" in plan.pending[0].after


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
    assert "adopted" in joined and f"formerly {FORMER_FULL}" in joined
    assert f"named {FORMER_FULL}" not in joined


def test_successor_keeps_the_event_time_not_the_rename():
    rows = _rows()
    plan = plan_arturo_pairs(rows)
    after = _after(rows, plan)
    by_old = {r["memory_id"]: r for r in rows}
    successors = [r for r in after if r.get("supersedes_memory_id")]
    assert len(successors) == 4
    for row in successors:
        old = by_old[row["supersedes_memory_id"]]
        assert row["occurred_at"] == event_time(old)
        assert row["occurred_at"] != plan.rename_at
    from scripts.arturo_rename_supersede import INSERT_SUCCESSOR_SQL
    compact = " ".join(INSERT_SUCCESSOR_SQL.split())
    assert "channel, %s, occurred_at, stakes" in compact
    assert "SELECT %s, NULL, purpose" in compact


def test_page_statements_use_the_real_page_predicate():
    from orion.memory.pages.juniper import EPISODE_MEMORY_SQL, EPISODE_SCOPE_SQL
    from scripts.arturo_rename_supersede import PAGE_SQL

    assert "status = 'active'" in EPISODE_MEMORY_SQL
    assert "confirmation_state <> 'rejected'" in EPISODE_MEMORY_SQL
    assert EPISODE_SCOPE_SQL in EPISODE_MEMORY_SQL
    assert "status = 'active'" in PAGE_SQL
    assert "confirmation_state <> 'rejected'" in PAGE_SQL
    assert "purpose = 'about_juniper'" in PAGE_SQL
    assert "statement ILIKE '%%juniper%%'" in PAGE_SQL
    kept = _event("kept", ADOPTION, "happened", NOV8)
    rejected = _event("rej", ADOPTION, "happened", NOV8, confirmation_state="rejected")
    missing = _event("missing-state", ADOPTION, "happened", NOV8, confirmation_state=None)
    follow = _event("follow", FOLLOW, "follow_up", NOV8)
    silent = _event("silent", "The basket is in the hall.", "happened", NOV8)
    rename = _event(RENAME_MEMORY_ID, RENAME, "about_juniper", RENAME_AT)
    got = page_juniper_statements([kept, rejected, missing, follow, silent, rename])
    assert got == [" ".join(ADOPTION.split()), " ".join(RENAME.split())]
    assert not fold_inputs_two_dogs([rejected, _event("coco", EL_COCO, "happened", NOV8)])


def test_unexpected_living_name_is_any_date():
    from orion.memory.episode.rename_alias import successor_memory_id as sid

    known = [RENAME_MEMORY_ID, *EVENT_ROWS, *(sid(mid) for mid in EVENT_ROWS)]
    later = _event("dec4-living", f"Juniper told me {FORMER_SHORT} slept in the basket.",
                   "happened", datetime(2026, 12, 4, tzinfo=timezone.utc))
    asking = _event("fff43ea0", f"I want to ask Juniper if {CURRENT_NAME} ever turned around for the name {FORMER_SHORT}.",
                    "follow_up", datetime(2026, 12, 4, tzinfo=timezone.utc))
    marked = _event("marked", alias_former_name(NAP), "happened", datetime(2026, 11, 14, tzinfo=timezone.utc))
    same = _event(RENAME_MEMORY_ID, RENAME, "about_juniper", RENAME_AT)
    nov8_extra = _event("extra-nov8", f"Juniper told me {FORMER_SHORT} is settling in.", "happened", NOV8)
    found = unexpected_living_arturo([later, asking, marked, same, nov8_extra], known_ids=known)
    assert [r["memory_id"] for r in found] == ["dec4-living", "extra-nov8"]
