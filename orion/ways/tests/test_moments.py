"""Why a way's title is missing, and when a moment waits (Risks 7, 13, 14, 18 and 19 of PR #6040)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.dig import wiki
from orion.orion_day import gather as day_gather
from orion.orion_day.day_input import render_day_input
from orion.orion_day.tests import fixtures as fx
from orion.orion_day.ways_day import WAYS_HEADING, gather_ways_day, ways_section
from orion.schemas.orion_day import OrionDayMaterialV1
from orion.temporal_self.sources import adapt
from orion.ways.moments import HOLD_FOR, WITHHELD_WORDS, read_way_moments

REPO = Path(__file__).resolve().parents[3]
ON = {"ORION_WAYS_ENABLED": "true", "ORION_DIG_NOW_ROOT": str(REPO)}
AT = datetime(2026, 12, 29, 6, tzinfo=timezone.utc)
LO, HI = AT - timedelta(hours=1), AT + timedelta(hours=1)


def _version(root: Path, ver: int, turn: str, title: str, *, at: datetime = AT, slug: str = "a-way", saved: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    text = f"wiki:{slug} v{ver} turn:{turn} written:{at:%Y-%m-%dT%H:%M:%SZ} kind:way topic:thing\n{title}\nbody\n"
    (root / f"{slug}.md").write_text(text, encoding="utf-8")
    if saved:
        (root / f"{slug}.v{ver}.md").write_text(text, encoding="utf-8")


def _unread(_turns):
    raise wiki.MarksUnread("rc=2")


def test_each_version_is_judged_by_the_turn_that_wrote_it(tmp_path):
    """v2 is clean and is the current page. v1 came from a marked turn, and its title must not come out with v2's."""
    _version(tmp_path, 1, "t-web", "From a web page")
    _version(tmp_path, 2, "t-own", "In my own words", at=AT + timedelta(minutes=5))

    rows = read_way_moments(tmp_path, LO, HI, marks=lambda _t: {"t-web": True, "t-own": False}, environ=ON)

    assert [(r["version"], r["title"], r["title_withheld"]) for r in rows] == [
        (1, None, "marked"), (2, "In my own words", None)]


def test_a_later_marked_version_does_not_hide_the_clean_one_before_it(tmp_path):
    _version(tmp_path, 1, "t-own", "In my own words")
    _version(tmp_path, 2, "t-web", "From a web page", at=AT + timedelta(minutes=5))

    rows = read_way_moments(tmp_path, LO, HI, marks=lambda _t: {"t-web": True, "t-own": False}, environ=ON)

    assert [r["title"] for r in rows] == ["In my own words", None]


def test_a_version_juniper_cleared_shows_its_title_and_no_other_version_does(tmp_path):
    _version(tmp_path / "wiki", 1, "t-web", "One")
    _version(tmp_path / "wiki", 2, "t-web", "Two", at=AT + timedelta(minutes=5))
    clears = tmp_path / "clears.jsonl"
    clears.write_text('{"slug": "a-way", "version": 1}\n', encoding="utf-8")

    rows = read_way_moments(tmp_path / "wiki", LO, HI, marks=lambda _t: {"t-web": True},
                            environ={**ON, "ORION_WIKI_CLEARS_FILE": str(clears)})

    assert [r["title"] for r in rows] == ["One", None]


@pytest.mark.parametrize(
    ("marks", "environ", "why", "waits"),
    [
        (lambda _t: {"t1": True}, ON, "marked", False),
        (lambda _t: {"t1": None}, ON, "not_judged", False),  # its record is there, and nobody could judge what it read
        (lambda _t: {}, ON, "not_judged", True),  # the turn may still be running
        (_unread, ON, "marks_unread", True),
        (lambda _t: {"t1": False}, {**ON, "ORION_DIG_NOW_ROOT": "/nowhere"}, "terms_unread", True),
    ],
    ids=["marked", "unchecked", "no-record", "marks-unread", "terms-unread"],
)
def test_a_missing_title_says_why_and_a_moment_waits_only_for_an_answer_that_may_come(tmp_path, marks, environ, why, waits):
    _version(tmp_path, 1, "t1", "A title")
    read = lambda now, **kw: read_way_moments(tmp_path, LO, HI, marks=marks, now=now, environ=environ, **kw)  # noqa: E731

    young, old = AT + timedelta(minutes=10), AT + HOLD_FOR
    assert [(r["title"], r["title_withheld"]) for r in read(young)] == [(None, why)]  # the letter does not wait
    note: dict = {}
    held = read(young, hold_unjudged=True, receipt=note)
    assert held == [] if waits else held[0]["title_withheld"] == why
    assert list(note["held"]) == (["a-way@v1:born"] if waits else [])
    [row] = read(old, hold_unjudged=True)
    assert row["title_withheld"] == why and why in WITHHELD_WORDS
    [event] = adapt("way_moment", [row])
    assert event.payload["title"] is None and event.payload["title_withheld"] == why


@pytest.mark.parametrize(("turn_marked", "clears", "said"), [
    (True, None, True),          # no path set: orion-durable-runs today
    (True, "gone/c.jsonl", True),  # set, but the folder is not mounted
    (True, "c.jsonl", False),    # read, and she cleared nothing
    (False, None, False),        # nothing withheld
])
def test_a_withheld_title_says_when_her_clears_could_not_be_read(tmp_path, turn_marked, clears, said):
    _version(tmp_path / "wiki", 1, "t1", "A title")
    environ = {**ON, **({"ORION_WIKI_CLEARS_FILE": str(tmp_path / clears)} if clears else {})}
    [row] = read_way_moments(tmp_path / "wiki", LO, HI, marks=lambda _t: {"t1": turn_marked}, environ=environ)
    [event] = adapt("way_moment", [row])
    assert event.payload.get("clears_unread", False) is said


def test_a_personal_word_in_a_title_withholds_it_also_from_a_clean_turn(tmp_path, monkeypatch):
    _version(tmp_path, 1, "t1", "A title")
    monkeypatch.setattr(wiki, "_hit_lines", lambda _text, _hashes: [1])
    [row] = read_way_moments(tmp_path, LO, HI, hold_unjudged=True, marks=lambda _t: {"t1": False}, now=AT, environ=ON)
    assert row["title"] is None and row["title_withheld"] == "personal_terms"


def test_a_clean_title_has_no_reason(tmp_path):
    _version(tmp_path, 1, "t1", "A title")
    [row] = read_way_moments(tmp_path, LO, HI, hold_unjudged=True, marks=lambda _t: {"t1": False}, now=AT, environ=ON)
    [event] = adapt("way_moment", [row])
    assert event.payload["title"] == "A title" and "title_withheld" not in event.payload


def test_the_receipt_tells_off_missing_and_read_apart_and_counts_a_way_written_by_hand(tmp_path):
    def receipt(root, environ=ON):
        note: dict = {}
        read_way_moments(root, LO, HI, marks=lambda _t: {}, environ=environ, receipt=note)
        return note

    assert receipt(tmp_path, {**ON, "ORION_WAYS_ENABLED": "0"}) == {"status": "off"}
    assert receipt(tmp_path / "nowhere") == {"status": "missing"}
    empty = {"status": "read", "way_versions": 0, "unversioned": 0, "held": {}}
    assert receipt(tmp_path) == {**empty, "clears": "unconfigured", "clears_seen": {"file": False, "versions": 0}}
    # An empty folder says ok, whether she cleared nothing or the mount is wrong. Only the count proves that a clear arrived.
    clears = tmp_path.parent / f"{tmp_path.name}-clears" / "clears.jsonl"
    clears.parent.mkdir()
    env = {**ON, "ORION_WIKI_CLEARS_FILE": str(clears)}
    assert receipt(tmp_path, env) == {**empty, "clears": "ok", "clears_seen": {"file": False, "versions": 0}}
    clears.write_text('{"slug": "a-way", "version": 1}\n', encoding="utf-8")
    assert receipt(tmp_path, env)["clears_seen"] == {"file": True, "versions": 1}
    _version(tmp_path, 1, "t1", "Saved with the command")
    _version(tmp_path, 1, "t1", "Written straight to disk", slug="by-hand", saved=False)
    got = receipt(tmp_path)
    assert (got["way_versions"], got["unversioned"]) == (1, 1)


def test_the_letter_says_why_a_title_is_missing(tmp_path):
    _version(tmp_path, 1, "t1", "From a web page")
    said = ways_section(gather_ways_day(tmp_path, LO, HI, marks=lambda _t: {"t1": True}, environ=ON))
    assert "- Wrote a new way [[a-way]] (v1) (title not shown: the turn that wrote it took in outside content)" in said
    assert "From a web page" not in said


def _day_material(monkeypatch, home: Path) -> OrionDayMaterialV1:
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    monkeypatch.setenv("ORION_WAYS_ENABLED", "true")
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(REPO))
    monkeypatch.setattr(wiki, "turn_marks", lambda ts: {t: False for t in ts})
    return asyncio.run(day_gather.gather_orion_day(fx.FakeConn(), fx.LETTER_DATE))


def test_an_old_day_renders_the_same_after_the_wiki_changed(tmp_path, monkeypatch):
    start = day_gather.orion_day_window(fx.LETTER_DATE).window_start
    _version(tmp_path / "wiki", 1, "t1", "As it was that day", at=start + timedelta(hours=3))
    material = _day_material(monkeypatch, tmp_path)
    stored = OrionDayMaterialV1.model_validate_json(material.model_dump_json())
    before = render_day_input(stored)
    digest = getattr(before, "digest_md", None) or str(before)
    assert WAYS_HEADING in digest and "As it was that day" in digest

    _version(tmp_path / "wiki", 1, "t1", "Changed later", at=start + timedelta(hours=3))
    assert render_day_input(stored) == before


def test_a_letter_names_the_gap_when_the_wiki_is_not_there(tmp_path, monkeypatch):
    material = _day_material(monkeypatch, tmp_path)
    assert material.ways is None and material.sources["ways"].status == "error"


def test_a_letter_from_before_this_field_still_loads(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    material = _day_material(monkeypatch, tmp_path)
    assert material.sources["ways"].status == "empty"
    old = material.model_dump(mode="json")
    del old["ways"]
    assert OrionDayMaterialV1.model_validate(old).ways is None
