"""`dig play`: Orion's own action-bet ledger, in ordinary words, with row ids."""

from __future__ import annotations

import csv
import http.client
import io
import json
from pathlib import Path

import pytest

import orion.dig.__main__ as dig
from orion.dig import play
from orion.dig.brief import DIG_BRIEF_LINE

BET = "retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26"
SKILLS = [
    {"skill": "hold", "successes": "76", "failures": "0", "placed": "0", "newest_bet_id": "retro:zelda:aaa:1:1"},
    {"skill": "traverse", "successes": "2372", "failures": "119", "placed": "2058", "newest_bet_id": BET},
]
MISSES = [
    {"bet_id": BET, "skill": "traverse", "place": "", "p": "0.42261562", "shadow_p": "2.4e-05",
     "settled_at": "2026-12-13 03:05:43+00", "session_id": "6721c530-e74a-4704-aaa9-4348d050a188"},
]
SHADOW = [{"recent": "100", "recent_with": "97", "newest_bet_id": BET, "newest_at": "2026-12-13 03:05:43+00",
           "newest_tag": "zelda-body-v1:t1"}]
STATUS = [{"n": "2567", "open": "0", "never_settled": "0", "void": "0", "settled": "2567",
           "last_placed": "2026-12-13 03:04:00+00"}]
ROOMS = [
    {"place": "zelda:0:73:N", "skill": "traverse", "successes": "3", "failures": "41", "newest_bet_id": "retro:zelda:n:1", "groups": "68", "rooms": "41"},
    {"place": "zelda:0:118:E", "skill": "traverse", "successes": "0", "failures": "1", "newest_bet_id": BET, "groups": "68", "rooms": "41"},
]
NO_SHADOW = [{"recent": "0", "recent_with": "0", "newest_bet_id": "", "newest_at": "", "newest_tag": ""}]
PARTS = {play.STATUS_SQL: "status", play.SKILLS_SQL: "skills", play.MISSES_SQL: "misses", play.SHADOW_SQL: "shadow",
         play.ROOMS_SQL: "rooms"}


def _page(verdict="worse", loaded=True, **over):
    """The live page's shape (services/orion-prediction/app/action_bets.py:ActionBets.live)."""
    return {"skills": [{"skill": "traverse", "successes": 900.0, "failures": 100.0, "mean": 0.9}],
            "shadow_verdict": {"model": "transition_mlp", "baseline": "served", "n_scored": 4133, "n_independent": 43,
                               "rel_mse": 1.572, "verdict": verdict, "tags": ["zelda-body-v1:t1"], **over},
            "world_model_shadow": {"loaded": loaded, "tag": "zelda-body-v1:t1" if loaded else None,
                                   "error": None if loaded else "missing"},
            "last_bets": [{"bet_id": BET, "action": {"goal": "SECRET-GOAL"}, "detail": {"rule": "SECRET-RULE"}}]}


def _csv(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


class Runner:
    """Answers each of the dig's reads by its exact text. The SQL itself runs in tests/test_play_ledger_pg.py."""

    def __init__(self, *, skills=SKILLS, misses=MISSES, shadow=SHADOW, status=STATUS, rooms=ROOMS, fail=None, fail_parts=()):
        self.data = {"skills": skills, "misses": misses, "shadow": shadow, "status": status, "rooms": rooms}
        self.fields = {"skills": SKILLS, "misses": MISSES, "shadow": SHADOW, "status": STATUS, "rooms": ROOMS}
        self.fail, self.fail_parts, self.seen = fail, fail_parts, []

    def run(self, sql, flags):
        self.seen.append(sql)
        part = PARTS[sql]
        if self.fail and (not self.fail_parts or part in self.fail_parts):
            return self.fail, 1
        return _csv(self.data[part], list(self.fields[part][0])), 0


def _play(runner=None, page=None):
    return dig.cmd_play(dig.Out("t"), runner=runner or Runner(), get_json=lambda url: page or _page())


def _no_page(url):
    raise OSError("connection refused")


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))


def test_play_prints_the_live_pages_chance_beside_the_raw_count():
    text = _play()
    assert "traverse: chance about 90 in 100; worked 2372 of 2491 settled tries." in text
    assert f"[newest of these: prediction_action_bet:{BET}]" in text
    assert "hold: worked 76 of 76 settled tries." in text  # not on the page: the raw count alone
    assert "The chance is the live page's number, and the one to quote" in text


def _rooms_block(text):
    return text.split("Rooms that missed", 1)[1].split("Last misses", 1)[0]


def test_play_prints_the_rooms_that_missed_as_worked_counts():
    block = _rooms_block(_play())
    assert "raw all-time counts, not the chance a bet there was served" in block
    assert "The 2 with the most misses, of 68 place-and-skill groups that missed." in block
    assert "41 rooms" in block
    assert block.index("traverse at zelda:0:73:N: worked 3 of 44 settled tries. [prediction_action_bet:retro:zelda:n:1]") \
        < block.index(f"traverse at zelda:0:118:E: worked 0 of 1 settled tries. [prediction_action_bet:{BET}]")
    assert "chance about" not in block and "no place named" not in block


def test_the_room_list_says_how_much_of_the_play_it_can_see():
    # 76 + 2491 settled tries; hold never records a place (Orion's review of PR #6134, question 1).
    assert "2058 of 2567 settled tries name a place; the rest cannot be in this list. Never with a place: hold." in _rooms_block(_play())
    unread = _play(Runner(fail="ERROR:  timeout", fail_parts=("skills",)))
    assert "How many tries name a place is UNREAD" in _rooms_block(unread) and "0 of 0" not in unread


def test_no_room_miss_is_said_plainly():
    assert "no try that names a place missed." in _rooms_block(_play(Runner(rooms=[])))


def test_no_named_place_at_all_is_not_a_clean_record():
    block = _rooms_block(_play(Runner(rooms=[], skills=[{**SKILLS[0], "placed": "0"}])))
    assert "no settled try names a place yet, so there is nothing to list." in block and "missed." not in block


def test_a_cut_print_still_shows_the_shadow_grade_and_the_file():
    rooms = [{**ROOMS[0], "newest_bet_id": "retro:zelda:" + "x" * 800} for _ in range(play.ROOM_LIMIT)]
    text = _play(Runner(rooms=rooms))
    assert len(text) <= dig.MAX_CHARS and "(cut at 4000 chars; the rest is in the file)" in text
    assert "worse than the served chance" in text and "Its weights are loaded now:" in text
    assert "full play ledger: " in text.splitlines()[-1]


def test_tonights_ledger_prints_whole_rooms_misses_and_grade():
    """The live ledger of 2027-01-01. Eight rooms and eight misses went past the 4,000-char cap, and six of the eight
    misses were lost (Orion's review of PR #6134, question 5)."""
    rooms = [
        {"place": place, "skill": "traverse", "successes": won, "failures": lost, "newest_bet_id": bet, "groups": "68", "rooms": "41"}
        for place, won, lost, bet in (
            ("zelda:0:73:N", "3", "41", "retro:zelda:09c7b90c-2b5f-4e32-9852-2b9d267b779f:2:11"),
            ("zelda:0:88:E", "7", "6", "retro:zelda:7c4d9708-ee7d-44cb-ad3f-8fb619a6891a:2:15"),
            ("zelda:0:43:E", "5", "5", "retro:zelda:ed3a6301-bba1-49ce-aa35-8cb1d5ea6ab1:2:89"),
            ("zelda:0:104:E", "8", "4", "retro:zelda:4fe10bc8-1cfa-459b-be06-b751fe7c0a60:2:43"),
            ("zelda:0:102:W", "10", "4", "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:11"))
    ]
    assert len(rooms) == play.ROOM_LIMIT
    misses = [
        {"bet_id": f"retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:{n}", "skill": "traverse", "place": "",
         "p": "0.40", "shadow_p": "2e-05", "settled_at": "2026-12-27 17:55:34.915104+00",
         "session_id": "fc9b4e07-20c6-4352-aad1-f378ca4fdb72"}
        for n in range(8, 0, -1)
    ]
    skills = [
        {"skill": "acquire", "placed": "0", "successes": "38", "failures": "35",
         "newest_bet_id": "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:1"},
        {"skill": "engage", "placed": "0", "successes": "88", "failures": "87",
         "newest_bet_id": "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:10"},
        {"skill": "enter", "placed": "0", "successes": "69", "failures": "168",
         "newest_bet_id": "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:8"},
        {"skill": "hold", "placed": "0", "successes": "76", "failures": "0",
         "newest_bet_id": "retro:zelda:e17c02c5-e897-4d97-89f8-f5fc1e09552a:8:20"},
        {"skill": "traverse", "placed": "2058", "successes": "4160", "failures": "260",
         "newest_bet_id": "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:16"},
        {"skill": "withdraw", "placed": "0", "successes": "233", "failures": "3",
         "newest_bet_id": "retro:zelda:fc9b4e07-20c6-4352-aad1-f378ca4fdb72:2:9"},
    ]
    page = {
        "skills": [
            {"skill": "acquire", "mean": 0.52}, {"skill": "engage", "mean": 0.50},
            {"skill": "enter", "mean": 0.29}, {"skill": "hold", "mean": 0.99},
            {"skill": "traverse", "mean": 0.95}, {"skill": "withdraw", "mean": 0.98},
        ],
        "shadow_verdict": {"model": "transition_mlp", "baseline": "served", "n_scored": 4341, "n_independent": 49,
                           "rel_mse": 1.49, "verdict": "worse", "tags": ["zelda-body-v1:581932rows:20261028T222311Z"]},
        "world_model_shadow": {"loaded": True, "tag": "zelda-body-v1:581932rows:20261028T222311Z", "error": None},
        "last_bets": [],
    }
    text = _play(Runner(skills=skills, rooms=rooms, misses=misses), page)
    assert len(text) <= dig.MAX_CHARS and "(cut at" not in text and "(showing" not in text
    assert all(f"prediction_action_bet:{row['newest_bet_id']}]" in text for row in rooms)
    assert f"Last misses (newest {play.MISS_SHOWN}; the file has the newest 8):" in text
    block = text.split("Last misses", 1)[1].split("World-model shadow", 1)[0]
    assert [row["bet_id"] for row in misses if f"prediction_action_bet:{row['bet_id']}]" in block] == [row["bet_id"] for row in misses[:play.MISS_SHOWN]]
    saved = json.loads(Path(text.rsplit(": ", 1)[1].strip()).read_text())
    assert [row["bet_id"] for row in saved["misses"]] == [row["bet_id"] for row in misses]
    assert "worse than the served chance" in text
    assert "Its weights are loaded now:" in text


def test_play_prints_last_misses_with_bet_ids():
    text = _play()
    assert f"traverse at no place named: served chance 0.42, shadow chance 2.4e-05, settled 2026-12-13 03:05:43+00 [prediction_action_bet:{BET}]" in text


@pytest.mark.parametrize("verdict, words", [
    ("worse", "worse than the served chance"), ("better", "better than the served chance"),
    ("unclear", "no clear difference from the served chance"), ("pending", "pending, too few sessions to say"),
    ("odd", "odd (a word this command does not know)"),
])
def test_the_shadow_line_says_the_live_pages_verdict_and_nothing_else(verdict, words):
    text = _play(page=_page(verdict))
    assert f"as the live page grades it: {words} (4133 bets in 43 sessions; its error is 1.57 times the served error)." in text
    assert "beating" not in text


def test_a_large_error_with_too_few_sessions_is_still_pending():
    # The first version pooled the errors and would have said "not beating" here (Orion, PR #5977 question 3).
    text = _play(page=_page("pending", n_scored=900, n_independent=3, rel_mse=5.0))
    assert "pending, too few sessions to say (900 bets in 3 sessions" in text
    assert "worse than the served chance" not in text


def test_losing_and_dark_read_differently():
    lit = _play()
    assert "97 of the newest 100 settled acquire, hold, traverse bets carry a shadow chance" in lit
    assert "Its weights are loaded now: zelda-body-v1:t1." in lit
    assert "Newest settled bet with one: 2026-12-13 03:05:43+00, weights zelda-body-v1:t1" in lit
    dark = _play(Runner(shadow=[{**SHADOW[0], "recent_with": "0"}]), _page(loaded=False))
    assert "The shadow is DARK now: no weights loaded (missing). The grade above is from older bets." in dark
    assert "0 of the newest 100" in dark


def test_the_skills_named_as_shadowed_are_the_ones_the_world_model_scores():
    from orion.embodiment.transition import success_p

    heads = {"place_changed": 0.5, "item_gained": 0.5, "health_lost": 0.5, "died": 0.5}
    known = ("traverse", "engage", "withdraw", "acquire", "enter", "hold")
    assert sorted(s for s in known if success_p(s, heads) is not None) == sorted(play.SHADOW_SKILLS)


def test_an_unread_live_page_is_named_and_leaves_no_verdict():
    text = dig.cmd_play(dig.Out("t"), runner=Runner(), get_json=_no_page)
    assert "UNREAD graded numbers: http://orion-athena-prediction:8132/action-bets/live?body=retro&expire=false: OSError: connection refused" in text
    assert "the grade is UNREAD" in text and "than the served chance" not in text
    assert "traverse: worked 2372 of 2491 settled tries." in text


def test_a_page_without_a_verdict_is_unread_not_a_verdict():
    text = dig.cmd_play(dig.Out("t"), runner=Runner(), get_json=lambda url: {"detail": "starting"})
    assert "UNREAD graded numbers" in text and "the grade is UNREAD" in text


def _raises(exc):
    def get(url):
        raise exc
    return get


@pytest.mark.parametrize("get", [
    _raises(http.client.IncompleteRead(b"{")), _raises(http.client.InvalidURL("bad port")),
    lambda url: [], lambda url: _page(tags=5), lambda url: {**_page(), "skills": 5},
    lambda url: {**_page(), "shadow_verdict": {}},
    lambda url: {k: v for k, v in _page().items() if k != "world_model_shadow"},
], ids=["cut-short", "bad-url", "not-an-object", "tags", "skills", "no-verdict", "no-shadow-key"])
def test_a_broken_page_is_unread_and_the_rows_still_print(get):
    text = dig.cmd_play(dig.Out("t"), runner=Runner(), get_json=get)
    assert "UNREAD graded numbers" in text and "the grade is UNREAD" in text and "switched off" not in text
    assert "traverse: worked 2372 of 2491 settled tries." in text


def test_numbers_that_are_not_numbers_do_not_stop_the_print():
    page = {**_page(n_scored=float("inf"), rel_mse=float("nan")), "skills": [{"skill": "traverse", "mean": float("nan")}]}
    text = _play(page=page)
    assert "traverse: worked 2372 of 2491 settled tries." in text and "nan" not in text


def test_the_shadow_switched_off_is_said():
    assert "The shadow is switched off now." in _play(page={**_page(), "world_model_shadow": None})


def test_a_blank_database_answer_is_not_an_empty_ledger():
    class Blank(Runner):
        def run(self, sql, flags):
            return ("\n", 0) if PARTS[sql] in ("status", "shadow") else super().run(sql, flags)

    text = _play(Blank())
    assert "UNREAD counts: the database answered with no row" in text and "UNREAD shadow rows:" in text
    assert "No play bets" not in text and "settled 0 of 0" not in text


@pytest.mark.parametrize("part, name", [("misses", "misses"), ("shadow", "shadow rows"), ("skills", "skills"),
                                        ("status", "counts"), ("rooms", "rooms")])
def test_one_failed_read_is_named_and_the_rest_still_prints(part, name):
    text = _play(Runner(fail="ERROR:  canceling statement due to statement timeout", fail_parts=(part,)))
    assert f"UNREAD {name}: " in text and "statement timeout" in text
    assert "Last misses:" in text or part == "misses"
    assert "worse than the served chance" in text
    assert "no settled success or failure yet" not in text and "No play bets" not in text


def test_a_result_word_nobody_knows_is_counted_out_loud():
    text = _play(Runner(status=[{**STATUS[0], "n": "2570"}]))
    assert "3 rows carry a result this command does not know" in text
    assert "does not know" not in _play()


def test_empty_ledger_is_not_a_zero_skill_chance():
    empty = [{"n": "0", "open": "0", "never_settled": "0", "void": "0", "settled": "0", "last_placed": ""}]
    text = _play(Runner(skills=[], misses=[], shadow=NO_SHADOW, status=empty, rooms=[]))
    assert "no play bets" in text.lower()
    assert "worked 0 of 0" not in text


def test_void_only_ledger_is_not_empty():
    void = [{"n": "3", "open": "0", "never_settled": "3", "void": "3", "settled": "0",
             "last_placed": "2026-12-13 03:04:00+00"}]
    text = _play(Runner(skills=[], misses=[], shadow=NO_SHADOW, status=void, rooms=[]), {**_page("pending"), "skills": []})
    assert "no play bets" not in text.lower()
    assert "3 void, of them 3 never settled (all-time)" in text
    assert "no settled success or failure yet" in text


DENIED = "ERROR:  permission denied for table prediction_action_bet"


def test_a_closed_table_names_the_grant_and_the_live_page_still_prints():
    runner = Runner(fail=DENIED)
    text = _play(runner)
    assert len(runner.seen) == 1 and text.count("UNREAD") == 1  # one answer, not four
    assert "UNREAD the ledger's rows: " in text and "2026-12-25_grant_orion_readonly_prediction_action_bet.sql" in text
    assert "traverse: chance about 90 in 100." in text and "worse than the served chance" in text
    assert "No play bets" not in text and "Last misses:" not in text and "worked" not in text.lower()


def test_every_read_failing_still_prints_the_live_page():
    text = _play(Runner(fail="ERROR:  timeout"))
    assert "UNREAD the ledger's rows: " in text and "timeout" in text and "The grant that would open it" not in text
    assert "traverse: chance about 90 in 100." in text


def test_neither_source_answering_says_could_not_look_and_why():
    with pytest.raises(dig.DigError, match="could not look") as caught:
        dig.cmd_play(dig.Out("t"), runner=Runner(fail=DENIED), get_json=_no_page)
    assert play.GRANT_FILE in str(caught.value) and "connection refused" in str(caught.value)


def test_the_saved_file_keeps_the_rows_and_drops_what_the_grant_leaves_closed():
    text = _play()
    saved = Path(text.rsplit(": ", 1)[1].strip()).read_text()
    payload = json.loads(saved)
    assert payload["skills"][0]["skill"] == "hold" and payload["misses"][0]["bet_id"] == BET
    assert payload["rooms"][0]["place"] == "zelda:0:73:N" and payload["rooms"][0]["failures"] == "41"
    assert payload["live"]["shadow_verdict"]["verdict"] == "worse"
    assert "SECRET" not in saved and "last_bets" not in saved


def test_help_lists_play():
    assert "play" in dig.HELP
    assert "rooms that missed" in dig.HELP
    assert "skill" in dig.HELP.lower() or "play ledger" in dig.HELP.lower()


def test_main_routes_play(monkeypatch):
    seen = {}
    monkeypatch.setattr(dig, "cmd_play", lambda out: seen.setdefault("ok", True) or "ok")
    assert dig.main(["play"]) == 0
    assert seen["ok"] is True


def test_the_live_fetch_asks_the_page_not_to_expire_bets():
    seen = []

    def get(url):
        seen.append(url)
        return _page()

    dig.cmd_play(dig.Out("t"), runner=Runner(), get_json=get)
    assert seen == ["http://orion-athena-prediction:8132/action-bets/live?body=retro&expire=false"]


def test_brief_names_play():
    assert "`orion.dig play`" in DIG_BRIEF_LINE
