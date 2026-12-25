"""Whose chat it is, which day a message is on, and which days are worth showing."""

from __future__ import annotations

import base64
import json
from datetime import date, datetime, timezone

import pytest

from orion.memory.threads.source import day_bounds, host_fetch, is_juniper_chat, people_from_rows, pick_days, read_day, source_counts

HUB = "6b1f0c52-0000-4000-8000-000000000001"


def row(prompt="hello", source="hub_orion", session=HUB, origin=None, at="2026-03-02T16:00:00", **meta):
    return {"correlation_id": f"c-{at}", "source": source, "session_id": session, "turn_origin": origin, "client_meta": meta or None, "created_at": at,
            "prompt": prompt, "response": "hi", "has_prompt": bool(prompt), "has_reply": True}


def unasked(sender=None, session=HUB, **meta):
    r = row("", None, session, unsolicited=True, **meta)
    return r | {"client_meta": {**r["client_meta"], **({"source": sender} if sender else {})}}


@pytest.mark.parametrize("r", [
    row(), row(source="hub_ws"), row(source="hub_http"), row(source="hub_rest_note"),
    row(source=None) | {"client_meta": {"origin": "https://hub"}},          # her browser, before rows had a source
    row(in_reply_to="m1"), row() | {"client_meta": "{}"}, row() | {"response": "", "has_reply": False},
    unasked(), unasked(outreach_provenance={"schema": "outreach_provenance.v1"}), unasked("curiosity_outreach"), unasked("reading_finding_outreach"),
    unasked("intention_carry", session="orion_outreach"),
], ids=str)
def test_it_is_hers(r):
    assert is_juniper_chat(r)


@pytest.mark.parametrize("r", [
    row(source="retro_guest"),                                               # never seen for real: no such row was ever saved
    unasked("retro_commentary", retro_sitting_id="s"), unasked("retro_commentary"),
    row("", None, external_room={"platform": "aitown"}, room_claude=True), row(external_room={"platform": "aitown"}),
    unasked("consult_brief", session="consult-1", consult_id="1"), unasked(session="consult-1"), unasked(session="retro-guest-1"),
    row(origin="car_voice"), row(origin="typed"), row("", None, origin="car_clock"), row(audio_origin="car"),
    row(source="collapse_mirror_reply"), row(source="hub"), row(source=None), row(source="something_new"), row(unsolicited=True),
    row("", None), unasked("a_new_sender"), row("", None) | {"client_meta": {"source": "orion_paint"}},
    row() | {"client_meta": "not json"}, row() | {"client_meta": ["a"]},
], ids=str)
def test_it_is_not_hers_or_nobody_can_tell(r):
    assert not is_juniper_chat(r)


# Review focus 4: the day is Denver's.
@pytest.mark.parametrize("day, start, hours", [
    (date(2026, 3, 2), datetime(2026, 3, 2, 7, tzinfo=timezone.utc), 24),
    (date(2026, 3, 8), datetime(2026, 3, 8, 7, tzinfo=timezone.utc), 23),
    (date(2026, 11, 1), datetime(2026, 11, 1, 6, tzinfo=timezone.utc), 25),
])
def test_a_day_is_midnight_to_midnight_in_denver(day, start, hours):
    a, b = day_bounds(day)
    assert a == start and (b - a).total_seconds() == hours * 3600


def test_a_day_is_read_in_order_without_what_is_not_hers():
    asked = []

    def fetch(sql):
        asked.append(sql)
        return [row("late", at="2026-03-03T06:30:00"), row("early"), row("a guest", "retro_guest"), row("only hers", at="2026-03-02T17:00:00") | {"response": ""}]

    turns = read_day(fetch, date(2026, 3, 2))
    assert [t.juniper for t in turns] == ["early", "only hers", "late"] and turns[1].orion == ""       # review focus 3: her half stays
    assert "'2026-03-02T07:00:00'" in asked[0] and "'2026-03-03T07:00:00'" in asked[0]


def test_days_are_picked_by_counts_and_no_text_is_asked_for():
    asked = []

    def fetch(sql):
        asked.append(sql)
        busy = [row(at=f"2026-03-02T{h}:00:00") for h in (15, 16, 20, 23)] + [row(at="2026-03-03T05:30:00")]    # the last is still 2 March in Denver
        quiet = [row(at="2026-03-04T16:00:00"), unasked() | {"created_at": "2026-03-04T17:00:00"}]
        return [{k: v for k, v in r.items() if k not in ("prompt", "response")} for r in busy + quiet]

    first, second = pick_days(fetch, datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert (first.day, first.turns, first.long_gaps) == (date(2026, 3, 2), 5, 3) and (second.turns, second.unasked, second.long_gaps) == (1, 1, 0)
    assert "AS prompt" not in asked[0] and "response" not in asked[0]


def test_the_counts_name_kinds_and_not_words():
    got = source_counts(lambda sql: [row("private words"), unasked(), unasked("retro_commentary", retro_sitting_id="s")])
    assert got == {"typed:hub_orion": {"rows": 1, "hers": 1}, "unasked:no label": {"rows": 1, "hers": 1}, "game": {"rows": 1, "hers": 0}}


def test_a_merged_name_is_another_name():
    [p] = people_from_rows([{"person_id": "a", "display_name": "Ada", "merged_into": None, "pronouns": "she/her"},
                            {"person_id": "b", "display_name": "Adda", "merged_into": "a", "pronouns": None}])
    assert (p.name, p.aliases, p.pronouns) == ("Ada", ("Adda",), "she/her")


def test_the_host_read_keeps_a_line_separator_and_hides_the_error(monkeypatch):
    from orion.evals.model_replay import sandbox

    said = "one" + chr(0x2028) + "two"
    coded = base64.encodebytes(json.dumps([{"prompt": said}], ensure_ascii=False).encode()).decode()
    monkeypatch.setattr(sandbox.ReadOnlyPsql, "run", lambda self, sql, flags: (coded, 0))
    assert host_fetch()("SELECT 1") == [{"prompt": said}]
    monkeypatch.setattr(sandbox.ReadOnlyPsql, "run", lambda self, sql, flags: ("ERROR: private words", 1))
    with pytest.raises(RuntimeError) as error:
        host_fetch()("SELECT 1")
    assert "private" not in str(error.value)
