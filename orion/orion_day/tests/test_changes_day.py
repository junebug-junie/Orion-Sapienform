"""Changes of mind in the daily letter (WAY_ROUND_IN_LETTER_ENABLED). Every sentence is invented."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

from orion.curiosity.mind_change import TOLD_CHANGES_SQL
from orion.orion_day.brief import brief_from_material
from orion.orion_day.changes_day import CHANGES_HEADING, CHANGES_SHOWN, SENTENCE_CHARS
from orion.orion_day.gather import gather_orion_day
from orion.orion_day.tests import fixtures as fx
from orion.schemas.orion_day import OrionDayMaterialV1

DAY = date(2026, 9, 29)
AT = datetime(2026, 9, 29, 18, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc)


class Conn(fx.FakeConn):
    def __init__(self, changes=(), broken=False):
        super().__init__()
        self.changes, self.broken, self.asked = list(changes), broken, 0

    async def fetch(self, sql, *args):
        if sql == TOLD_CHANGES_SQL:
            self.asked += 1
            if self.broken:
                raise RuntimeError("no such table")
            return self.changes
        return await super().fetch(sql, *args)


def change(n=0, **kw):
    return {"change_id": f"mc_{n}", "node_key": "finding:f", "kind": "words", "old_words": f"Nine minutes {n}", "new_words": f"Ten minutes {n}", "new_status": None,
            "made_by": "run", "between_from": AT, "between_to": AT, "created_at": AT + timedelta(minutes=n), "reason": None, **kw}


def material(conn, **kw):
    return asyncio.run(gather_orion_day(conn, DAY, now=LATER, **kw))


def test_off_the_table_is_not_read_and_the_letter_is_the_same():
    conn = Conn([change()])
    off, before = material(conn), material(fx.FakeConn())
    assert conn.asked == 0 and off == before and off.mind_changes is None and "mind_changes" not in off.sources
    assert brief_from_material(off).llm_view == brief_from_material(before).llm_view


def test_on_a_change_is_told_with_its_old_words():
    m = material(Conn([change()]), mind_changes=True)
    view = brief_from_material(m).llm_view
    assert f'{CHANGES_HEADING}\n- Changed a finding. Before: "Nine minutes 0" Now: "Ten minutes 0" Why: no reason given' in view.digest_md
    assert view.source_chars["mind_changes"] and OrionDayMaterialV1.model_validate_json(m.model_dump_json()) == m


def test_a_long_sentence_is_cut_at_a_word_and_many_changes_say_how_many_are_left_out():
    m = material(Conn([change(n, old_words="word " * 500) for n in range(CHANGES_SHOWN + 3)]), mind_changes=True)
    digest = brief_from_material(m).llm_view.digest_md
    assert "3 more, earlier in the day, are not shown here." in digest and "Ten minutes 0\"" not in digest
    assert all(len(i.text) < SENTENCE_CHARS + 200 and "word …" in i.text for i in m.mind_changes.items)


def test_a_day_without_one_says_nothing_and_a_failed_read_is_named():
    assert CHANGES_HEADING not in brief_from_material(material(Conn(), mind_changes=True)).llm_view.digest_md
    assert "mind_changes (RuntimeError" in brief_from_material(material(Conn(broken=True), mind_changes=True)).llm_view.digest_md


def test_a_change_by_an_unknown_hand_is_never_told_as_orions_own():
    digest = brief_from_material(material(Conn([change(made_by="unknown")]), mind_changes=True)).llm_view.digest_md
    told = digest.split(CHANGES_HEADING)[1].split("\n## ")[0]
    assert "by an unknown hand, between" in told
    assert " I " not in f"{CHANGES_HEADING} {told}" and " my mind" not in CHANGES_HEADING
