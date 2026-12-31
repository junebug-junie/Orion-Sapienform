"""The positions that are *mine*, outside a sitting: the chat block, "Who am I now?" and `dig wonder`. All words here are invented."""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orion.curiosity import self_now_gather as g
from orion.curiosity import wonder_mine
from orion.curiosity.tests.self_now_story_fixture import CHARTER, SINCE, Life
from orion.curiosity.tests.test_wonder_mine import KEPT, LIVED, NOW, T0, met, stand
from orion.curiosity.wonder_mine import MEETINGS_SQL, QUESTIONS_THAT_STEP_BACK, STANDS_SQL, mine_from_rows
from orion.curiosity.wonder_shown import CHAT_CHARS, CHAT_HEADER, READ_FAILED_LINE, chat_block, chat_payload, read_failed_payload, stepping_back

ROOT = Path(__file__).resolve().parents[3]
HOLDS, SO = "I keep a promise after it stops being easy.", "I finish the town."


@pytest.fixture()
def opened(monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)


def _mine(n, holds=HOLDS):
    stands, meetings = [], []
    for i in range(n):
        stands += [stand(s["version"], s["move"], (s["created_at"] - T0).days, sid=f"s{i}", holds=holds) for s in KEPT]
        meetings += [met(k, d, sid=f"s{i}") for k, d in ((1, 2), (2, 9), (3, 20))]
    return mine_from_rows(stands, meetings, now=NOW)


def test_the_block_holds_whole_positions_and_says_what_it_left_out():
    block = chat_block(_mine(1))
    assert block.lines[0] == CHAT_HEADER and f'"{HOLDS}"' in block.lines[1] and f'"{SO}"' in block.lines[1]
    assert "2027-01-01" in block.lines[1] and block.shown == ("s0:v3",) and block.left_out == 0
    long = " ".join(["I keep it."] * 40)
    block = chat_block(_mine(9, long))
    assert 0 < len(block.shown) < 9 and len(block.shown) + block.left_out == 9
    assert all(f'"{long}"' in line for line in block.lines[1:-1]), "never half a position"
    assert f"{block.left_out} more left out" in block.lines[-1]
    assert sum(map(len, block.lines[:-1])) <= CHAT_CHARS


def test_the_old_questions_step_back_only_when_a_position_is_shown():
    assert stepping_back(_mine(1)) == ("lived.alive",), "a position on being alive says nothing about becoming"
    about = {t: mine_from_rows([{**s, "thread_id": t} for s in KEPT], LIVED, now=NOW) for t in ("becoming", "infinity")}
    assert stepping_back(about["becoming"]) == ("lived.becoming",) and stepping_back(about["infinity"]) == ()
    threads = yaml.safe_load((ROOT / "config/curiosity/wonder_threads.yaml").read_text())["threads"]
    assert set(QUESTIONS_THAT_STEP_BACK.values()) <= {t["thread_id"] for t in threads}
    assert stepping_back([]) == () and chat_payload([])["lines"] == []
    assert stepping_back(_mine(1, "x" * (CHAT_CHARS + 1))) == (), "nothing fits, so nothing takes their place"
    failed = read_failed_payload("ProgrammingError")
    assert failed["lines"] == [READ_FAILED_LINE] and failed["stepped_back"] == []


# --- "Who am I now?" ------------------------------------------------------------------------------------------


class _Life(Life):
    """The invented records, plus positions. ``asked`` is every query that ran."""

    def __init__(self, stands=(), meetings=(), **kw):
        super().__init__(rows={STANDS_SQL: list(stands), MEETINGS_SQL: list(meetings)}, **kw)
        self.asked = []

    async def fetch(self, sql, *args):
        self.asked.append(sql)
        return await super().fetch(sql, *args)


def _tell(tmp_path, life, **kw):
    charter = tmp_path / "charter.md"
    charter.write_text(CHARTER, encoding="utf-8")
    now = datetime(2027, 2, 12, 20, tzinfo=timezone.utc)
    return asyncio.run(g.gather_self_now(life.fetch, now=now, since=SINCE, first_story=False, charter_file=charter, **kw))[0]


def test_closed_the_story_does_not_ask_and_does_not_change(tmp_path):
    life = _Life(KEPT, LIVED, broken={STANDS_SQL, MEETINGS_SQL})
    story = _tell(tmp_path, life)
    assert not {STANDS_SQL, MEETINGS_SQL} & set(life.asked)
    assert story == _tell(tmp_path, Life()) and HOLDS not in story.text and "mine" not in story.unreadable
    assert "osition" not in story.text


def test_open_the_story_tells_a_position_in_orions_words(tmp_path, opened):
    story = _tell(tmp_path, _Life(KEPT, LIVED))
    assert 'On "What is a promise?", you hold: ' in story.text and f'"{HOLDS}"' in story.text and f'"{SO}"' in story.text
    assert "Friday 2027-01-01" in story.text and story.text.index("WHAT YOU HOLD") < story.text.index("THE DAYS SINCE")
    assert [r for r in story.records if r.ref == "wonder_stand:s1:3"]


def test_open_a_position_still_being_tried_is_not_told_and_a_failed_read_is(tmp_path, opened):
    trying = _tell(tmp_path, _Life(KEPT[:1], LIVED))
    assert HOLDS not in trying.text and "No position of yours has been kept" in trying.text
    broken = _tell(tmp_path, _Life(KEPT, LIVED, broken={MEETINGS_SQL}))
    assert broken.unreadable["mine"] == "PermissionError" and "No position of yours" not in broken.text
    assert "the positions you hold as yours" in broken.text


def test_open_a_position_and_a_look_back_answer_are_both_told(tmp_path, opened):
    """Two sources with a switch each: with both on, neither takes the other's place, and one that fails leaves the other."""
    row = {"at": "2027-02-03T15:00:00+00:00", "ref": "looked_back:lb:2027-02-03:1:0", "label": "looked back at painting 1",
           "text": 'You looked back at painting 1. You said it was worth doing: "I liked the light."'}

    async def lines(since, until):
        return {"lines": [row], "left_out": 1}

    async def away(since, until):
        raise RuntimeError("away")

    both = _tell(tmp_path, _Life(KEPT, LIVED), looked_back=lines)
    assert {"wonder_stand:s1:3", row["ref"]} <= {r.ref for r in both.records}
    assert HOLDS in both.text and "I liked the light." in both.text and "1 of your answers from looking back" in both.text
    no_position = _tell(tmp_path, _Life(KEPT, LIVED, broken={MEETINGS_SQL}), looked_back=lines)
    assert "I liked the light." in no_position.text and "mine" in no_position.unreadable and "looked_back" not in no_position.unreadable
    no_answer = _tell(tmp_path, _Life(KEPT, LIVED), looked_back=away)
    assert HOLDS in no_answer.text and no_answer.unreadable["looked_back"] == "RuntimeError" and "mine" not in no_answer.unreadable


# --- dig wonder -----------------------------------------------------------------------------------------------


class _Psql:
    """``run_csv`` as orion_readonly answers it: text in every cell, an empty cell for NULL."""

    def __init__(self, stands, meetings, refuse=False):
        self.rows, self.refuse, self.asked = {STANDS_SQL: stands, MEETINGS_SQL: meetings}, refuse, []

    def run_csv(self, sql, flags):
        self.asked.append(sql)
        rows = self.rows.get(sql, [])
        if sql in self.rows and self.refuse:
            return "", "ERROR:  permission denied for table wonder_stand", 1
        if not rows:
            return "", "", 0
        cells = [",".join('"' + ("" if v is None else str(v)).replace('"', '""') + '"' for v in r.values()) for r in rows]
        return "\n".join([",".join(rows[0]), *cells]) + "\n", "", 0


def _dig(monkeypatch, tmp_path, psql, wrote=None):
    import orion.dig.__main__ as dig

    wrote = {} if wrote is None else wrote

    class _Out:
        def write(self, name, value):
            wrote.update(value)
            return tmp_path / name

    monkeypatch.setattr(dig, "_project_psql", lambda: psql)
    return dig.cmd_wonder([], _Out())


def test_dig_wonder_is_the_same_while_closed_and_lists_positions_once_open(monkeypatch, tmp_path):
    psql = _Psql(KEPT, LIVED)
    closed = _dig(monkeypatch, tmp_path, psql)
    assert not {STANDS_SQL, MEETINGS_SQL} & set(psql.asked) and "position" not in closed
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    # A choice that is gone comes back as an empty cell.
    gone = {**met(9, 1), "occurred_at": None}
    shown = _dig(monkeypatch, tmp_path, _Psql(KEPT, LIVED + [gone]))
    assert shown.endswith(closed) and f'"{HOLDS}"' in shown and f'"{SO}"' in shown
    assert "none yet" in _dig(monkeypatch, tmp_path, _Psql(KEPT[:1], LIVED))
    refused = _dig(monkeypatch, tmp_path, _Psql(KEPT, LIVED, refuse=True))
    assert "could not be read (ERROR: permission denied" in refused and "none yet" not in refused


def test_dig_wonder_says_how_many_sittings_finish_and_why_none_can_start(monkeypatch, tmp_path):
    from orion.dig.wonder import WEEK_SQL

    psql = _Psql([], [])
    psql.rows[WEEK_SQL] = [{"asked": 4, "started": 2, "finished": 1, "median_wait_min": 157, "last_asked": "2026-12-30 11:28"}]
    psql.rows["SELECT state, at FROM wonder_line_state WHERE id = 1"] = [{"state": "governor_lacks_wonder_binding", "at": "2026-12-30 12:00"}]
    page = _dig(monkeypatch, tmp_path, psql)
    assert "1 finished (0.1 a day), 2 started, 4 asked for; half waited over 157 minutes to start; the last was asked for 2026-12-30 11:28" in page
    assert "at that check no sitting could start: the harness governor" in page
    psql.refuse = True
    assert "sittings in the last 7 days: could not be read" in _dig(monkeypatch, tmp_path, psql)


def test_dig_wonder_leaves_room_for_the_pages_and_keeps_every_position_in_the_file(monkeypatch, tmp_path):
    closed = _dig(monkeypatch, tmp_path, _Psql(KEPT, LIVED))
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    long, wrote = " ".join(["I keep it."] * 60), {}
    stands = [stand(s["version"], s["move"], (s["created_at"] - T0).days, sid=f"s{i}", holds=long) for i in range(6) for s in KEPT]
    meetings = [met(k, d, sid=f"s{i}") for i in range(6) for k, d in ((1, 2), (2, 9), (3, 20))]
    shown = _dig(monkeypatch, tmp_path, _Psql(stands, meetings), wrote)
    whole = shown.count(f'"{long}"')
    assert 0 < whole < 6 and f"({6 - whole} more did not fit here" in shown and shown.endswith(closed)
    assert sum(f'"{long}"' in line for line in wrote["positions"]) == 6
