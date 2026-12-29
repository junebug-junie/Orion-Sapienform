"""The paper trial of the expeditions: its records can not leak, its two ways are fair, and a stopped run goes on. No model and no database."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import expeditions_records as lib  # noqa: E402
import run_expeditions_paper_trial as trial  # noqa: E402

UTC = timezone.utc
PLACED = datetime(2026, 12, 10, 12, tzinfo=UTC)
LANES = ("fast", "agent-deep")


def bet(sql, days=3, **more):
    return {"run_id": "aaaabbbbcccc", "placed_at": PLACED, "deadline": PLACED + timedelta(days=days), "observable": sql, "why": "", "prior_ids": None, **more}


# --- records -----------------------------------------------------------------------------------------------------------------------------------------------


def test_every_time_in_the_sql_moves_back():
    sql = ("SELECT count(*) FROM dreams WHERE created_at > '2026-12-10T12:00:00+00' AND created_at < make_timestamp(2026,12,13,0,0,0) "
           "AND created_at > to_timestamp(1796903011) AND created_at < now()")
    got = lib.moved(sql, timedelta(days=3), PLACED)
    assert "2026-12-07T12:00:00" in got and "2026-12-10T00:00:00" in got and str(1796903011 - 3 * 86400) in got
    assert "now()" not in got and "'2026-12-10T12:00:00.000000+00:00'::timestamptz" in got
    assert "2026-12-13" not in got and "make_timestamp" not in got


def test_a_table_is_cut_off_and_rows_changed_later_are_dropped():
    got = lib.cut("SELECT count(*) FROM public.vision_percept_expectation WHERE status = 'met'", PLACED - timedelta(days=3), PLACED)
    assert "emitted_at <= '2026-12-07T12:00" in got and "scored_at <= '2026-12-10T12:00" in got
    assert got.count("public.vision_percept_expectation") == 1 and re.search(r"\) SELECT count\(\*\) FROM vision_percept_expectation", got)


def test_a_with_query_keeps_its_own_parts():
    got = lib.cut("WITH s AS (SELECT 1 FROM dreams) SELECT count(*) FROM s", PLACED, PLACED)
    assert got.startswith("WITH dreams AS (SELECT * FROM dreams WHERE") and got.count("WITH") == 1 and ", s AS (" in got


@pytest.mark.parametrize("sql", ["SELECT count(*) FROM vision_motion_story", "SELECT n_live_tup FROM pg_stat_user_tables WHERE relname = 'world_pulse_read_seed'",
                                 "SELECT has_table_privilege('x', 'y', 'SELECT')::int"])
def test_what_can_not_be_dated_is_left_out(sql):
    with pytest.raises(lib.NoRecord):
        lib.cut(sql, PLACED, PLACED)


def reader(oldest="2026-11-01T00:00:00+00:00", n=100, late=0, value=7):
    asked = []

    def read(sql):
        asked.append(sql)
        return [{"oldest": oldest, "n": n, "late": late}] if "AS oldest" in sql else [{"count": value}]
    read.asked = asked
    return read


def test_no_window_ends_after_the_bet():
    b = bet("SELECT count(*) FROM dreams WHERE created_at > now() - interval '3 days'")
    for back in (1, 2, 6):
        r = lib.measure(b, back, reader())
        assert r.until <= lib._t(PLACED) and r.value == 7 and "7" not in r.label.split(" UTC")[1]
    with pytest.raises(lib.NoRecord, match="after the bet"):
        lib.measure(b, 0, reader())


def test_a_window_with_deleted_or_changed_rows_is_left_out():
    b = bet("SELECT count(*) FROM gpu_pool_events WHERE created_at > now() - interval '3 days'")
    with pytest.raises(lib.NoRecord, match="deleted"):
        lib.measure(b, 1, reader(oldest="2026-12-09T00:00:00+00:00"))
    with pytest.raises(lib.NoRecord, match="after the bet"):
        lib.measure(b, 1, reader(late=3))
    assert lib.measure(b, 1, reader(late=2)).value == 7


def test_an_empty_table_is_said_to_be_empty_once():
    b, read = bet("SELECT count(*) FROM explore_talk_tick_log"), reader(oldest="2026-12-20T00:00:00+00:00", n=0, value=0)
    assert "had no rows yet" in lib.measure(b, 1, read).words
    with pytest.raises(lib.NoRecord, match="no rows yet"):
        lib.measure(b, 2, read)


def test_a_record_that_holds_the_bet_is_found():
    b = bet("SELECT 1 FROM dreams", why="one two three four five six seven eight nine")
    made = [lib.Record("newest", "l", w, None, lib._t(PLACED)) for w in ("run aaaabbbbcccc", "x two three four five six seven eight nine y", "clean")]
    assert lib.leaks(b, made) == ["R1 holds the run id", "R2 quotes the why"]
    assert lib.leaks(b, [lib.Record("newest", "l", "clean", None, lib._t(PLACED + timedelta(seconds=1)))]) == ["R1 is dated after the bet"]


# --- the two ways -------------------------------------------------------------------------------------------------------------------------------------------


def question(records=True):
    made = [lib.Record("measure", f"number {n}", f"number {n}: {n}", float(n), "") for n in range(1, 4)] + [
        lib.Record("days", "rows a day", "rows a day\n2026-12-01: 12 rows", None, "")]
    return trial.Question("aaaabbbbcccc", "SELECT count(*) FROM dreams", "> 0", "then", "later", [lib.as_dict(r) for r in made] if records else [])


def model(quote="2026-12-01: 12 rows", bad=()):
    """A model that answers by what it is asked. ``bad``: words of a prompt that get an unusable answer."""
    seen = []

    def send(lane, prompt, max_tokens, *, seed):
        seen.append((lane, prompt))
        if any(b in prompt for b in bad):
            return "no json here", lane
        if "opposite answers and be tested" in prompt:
            got = {"answer": "yes", "because": "it always was so before", "chance_yes": 0.7}
        elif "strongest reason" in prompt:
            got = {"because": "something was switched off last week", "chance_yes": 0.5}
        elif "Propose up to" in prompt:
            got = {"tests": [{"place": "P1", "rule": "> 0"}, {"place": "P2", "rule": "> 5"}, {"place": "P3", "rule": "> 0"},
                             {"place": "P4", "ask": "Were there more than ten rows on the first day?"}]}
        elif "SUPPOSE YOUR ANSWER IS RIGHT" in prompt:
            high = 'You hold the answer "yes"' in prompt
            got = {t: {"shows": "as before", "test_answer": "yes" if high else "no", "sure": 0.8 if high else 0.7} for t in re.findall(r"^(T\d+):", prompt, re.M)}
        elif "You read one record" in prompt:
            got = {"answer": "yes", "quote": quote}
        elif "COULD BE OPENED NEXT" in prompt:
            got = {"claim": "it will hold as it did", "would_be_false_if": "a window with none at all", "open": ["O1"]}
        else:
            got = {"verdict": "yes", "claim": "it held before", "for": ["R1"], "against": [], "chance_yes": 0.9}
        return json.dumps(got), lane
    send.seen = seen
    return send


def calls(tmp_path, send, name="aaaabbbbcccc"):
    at = [PLACED]

    def now():
        at[0] += timedelta(seconds=1)
        return at[0]
    return trial.Calls(tmp_path / name, send, now)


def test_a_chance_that_contradicts_the_answer_is_asked_again():
    for answer, p in (("no", 0.95), ("yes", 0.1)):
        with pytest.raises(trial.Unusable, match="how likely YES is"):
            trial.agrees(answer, p)
    trial.agrees("no", 0.2), trial.agrees("unclear", 0.9)


def test_a_guess_is_an_answer_and_how_sure():
    assert trial.guessed({"test_answer": "yes", "sure": 0.8}, "T1") == 0.8
    assert trial.guessed({"test_answer": "no", "sure": 0.9}, "T1") == pytest.approx(0.1)
    for bad in ({"test_answer": "no", "sure": 0.1}, {"test_answer": "maybe", "sure": 0.9}, {"test_answer": "yes"}):
        with pytest.raises(trial.Unusable):
            trial.guessed(bad, "T1")


def test_no_prompt_shows_a_number_that_could_be_copied():
    for text in (trial.FIRST, trial.SECOND, trial.CHECKER_END):
        assert not re.search(r"\d\.\d", text)


def test_the_rivals_guess_before_a_place_is_opened(tmp_path):
    got = trial.way_three(question(), LANES, calls(tmp_path, model()))
    stored = json.loads((tmp_path / "aaaabbbbcccc/three-guesses-stored.json").read_text())["stored_at"]
    opened = [json.loads(p.read_text())["stored_at"] for p in (tmp_path / "aaaabbbbcccc").glob("three-open-*.json")]
    assert opened and min(opened) > stored and got["opened"] == len(opened)
    assert got["p"] != got["start"] and got["unusable"] == 0


def test_no_place_says_what_it_holds_before_it_is_opened(tmp_path):
    send = model()
    trial.way_three(question(), LANES, calls(tmp_path, send))
    before = [p for _, p in send.seen if "You read one record" not in p]
    assert before and not any(re.search(r"number \d: \d|12 rows", p) for p in before)


def test_the_reader_is_not_told_of_the_sides(tmp_path):
    send = model()
    trial.way_three(question(), LANES, calls(tmp_path, send))
    read = [p for _, p in send.seen if "You read one record" in p]
    assert read and not any(re.search(r"Red|Blue|worker|hold the answer|dreams", p) for p in read)


def test_swapping_red_and_blue_changes_no_reading(tmp_path):
    a = trial.way_three(question(), LANES, calls(tmp_path / "a", model()))
    b = trial.way_three(question(), LANES, calls(tmp_path / "b", model()), swap=True)
    assert a["outcomes"] == b["outcomes"] and a["p"] == pytest.approx(b["p"]) and a["ending"] == b["ending"]


def test_a_quote_that_is_not_in_the_record_moves_nothing(tmp_path):
    good = trial.way_three(question(), LANES, calls(tmp_path / "a", model()))
    bad = trial.way_three(question(), LANES, calls(tmp_path / "b", model(quote="2026-12-01: 99 rows")))
    text = [t for t, o in bad["outcomes"].items() if o == "unclear"]
    assert len(text) == 1 and bad["unusable"] == 1 and good["unusable"] == 0 and bad["graded"] == good["graded"] - 1


def test_with_nothing_to_open_it_ends_with_no_difference(tmp_path):
    got = trial.way_three(question(records=False), LANES, calls(tmp_path, model()))
    assert got["ending"] == "no_difference" and got["calls"] == 2 and got["p"] == pytest.approx(0.6)
    two = trial.way_two(question(records=False), LANES, calls(tmp_path, model()), 2)
    assert two["calls"] == 2 and two["checkers"] == 1


def test_an_unusable_answer_is_scored_as_a_coin(tmp_path):
    three = trial.way_three(question(), LANES, calls(tmp_path / "a", model(bad=("opposite answers and be tested",))))
    assert three["unusable"] == 1 and three["start"] == pytest.approx(0.5)
    two = trial.way_two(question(), LANES, calls(tmp_path / "b", model(bad=("Give your answer in this shape",))), 8)
    assert two["p"] == pytest.approx(0.5) and two["unusable"] == two["checkers"]


@pytest.mark.parametrize("n", range(6, 13))
def test_both_ways_get_the_same_number_of_calls(n, tmp_path):
    assert sum(trial.shares(n)) == n and set(trial.shares(n)) <= {3, 4}
    got = trial.way_two(question(), LANES, calls(tmp_path, model()), n)
    assert got["calls"] == n


def test_the_checkers_take_turns_on_the_cards(tmp_path):
    send = model()
    trial.way_two(question(), LANES, calls(tmp_path, send), 8)
    assert {lane for lane, _ in send.seen} == set(LANES)


def test_a_stopped_run_goes_on_and_repeats_no_call(tmp_path):
    whole = trial.way_three(question(), LANES, calls(tmp_path / "a", model()))
    inner, left = model(), [4]

    def stops(*a, **k):
        if left[0] == 0:
            raise trial.Stop("the stop file is there")
        left[0] -= 1
        return inner(*a, **k)
    with pytest.raises(trial.Stop):
        trial.way_three(question(), LANES, calls(tmp_path / "b", stops))
    rest = model()
    assert trial.way_three(question(), LANES, calls(tmp_path / "b", rest)) == whole
    assert len(inner.seen) == 4 and not {p for _, p in inner.seen} & {p for _, p in rest.seen}


def test_a_changed_prompt_stops_the_run(tmp_path):
    c = calls(tmp_path, model())
    c.ask("x", "fast", "You read one record")
    with pytest.raises(trial.Stop, match="changed"):
        c.ask("x", "fast", "You read another record")


def test_the_library_may_not_hold_the_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "HOME", tmp_path)
    trial.save(tmp_path / "library/x.json", {"run_id": "x", "sql": "", "rule": "", "placed": "", "deadline": "", "records": [], "stated_p": 0.9})
    with pytest.raises(trial.Stop, match="should not"):
        trial.Question.load("x")


# --- the numbers --------------------------------------------------------------------------------------------------------------------------------------------


def test_the_base_rate_does_not_see_its_own_bet():
    assert trial.base_rate([True, True, True, False]) == pytest.approx([2 / 3, 2 / 3, 2 / 3, 0.98])


def test_the_test_turns_whole_clusters():
    assert trial.flip_test([-1.0] * 10, list(range(10)), flips=4000) < 0.01
    assert trial.flip_test([-1.0] * 10, [1] * 10, flips=4000) == 1.0          # one cluster can show nothing
    assert trial.flip_test([0.0] * 5, list(range(5)), flips=100) == 1.0


def test_bets_that_can_come_out_alike_are_one_cluster():
    a = bet("SELECT count(*) FROM want_ledger WHERE x > 1")
    later = {"placed_at": PLACED + timedelta(days=9), "deadline": PLACED + timedelta(days=12)}
    got = trial.clusters_of([a, bet("SELECT max(y) FROM public.want_ledger"), bet("SELECT count(*) FROM want_ledger WHERE x > 2", **later),
                             bet("SELECT max(z) FROM want_ledger", **later), bet("SELECT 1 FROM dreams")])
    assert got[0] == got[1] == got[2] == got[3] != got[4]


def test_the_verdict_follows_the_rules_fixed_before():
    def row(n, hit, stated, two, three):
        return {"hit": hit, "stated_p": stated, "cluster": n, "two": {"p": two, "first": two, "unusable": 0, "calls": 1}, "earlier": 0.5,
                "three": {"p": three, "start": 0.5, "even": 0.5, "ending": "one_held", "unusable": 0, "calls": 1}}
    better = trial.verdict([row(n, n % 5 > 0, 0.7, 0.6, 0.9 if n % 5 else 0.1) for n in range(20)])
    assert better["rivals_earn_their_place"] and not better["stop_and_ask_juniper"]
    same = trial.verdict([row(n, n % 5 > 0, 0.7, 0.7, 0.7) for n in range(20)])
    assert not same["rivals_earn_their_place"] and same["stop_and_ask_juniper"]


def test_the_frozen_list_is_the_design_s_and_holds_no_text():
    got = json.loads(trial.FREEZE.read_text())
    assert (got["design_77"]["bets"], got["design_77"]["true"], got["design_77"]["not"]) == (77, 61, 16)
    assert not {r["run_id"] for r in got["bets"]} & {*got["void"], *got["not_graded"]}
    assert set(got["bets"][0]) == {"run_id", "hit", "stated_p", "cluster", "design_77"}


# --- the cards ----------------------------------------------------------------------------------------------------------------------------------------------


def pool(monkeypatch, leases, status="confirmed", lent=False):
    class Got:
        def raise_for_status(self):
            return self

        def json(self):
            return {"leases": leases, "cards": [{"card": "gpu", "lendable": False, "lent": False}, {"card": "hecate", "lendable": True, "lent": lent}],
                    "roles": [{"role": r, "status": status, "slots": 2, "cards": ["hecate" if r == "agent-deep" else "gpu"]} for r in trial.Pool.LANES]}
    monkeypatch.setattr(trial.httpx, "get", lambda *a, **k: Got())
    return trial.Pool("http://pool")


def lease(work_class, priority, status="queued", role=None):
    return {"work_class": work_class, "priority": priority, "status": status, "role": role}


def test_it_waits_while_other_work_wants_the_card(monkeypatch):
    assert pool(monkeypatch, [lease("fast", "interactive")]).busy("fast")
    assert pool(monkeypatch, [lease("metacog", "system")]).busy("fast")
    assert pool(monkeypatch, [lease("metacog", "background")]).busy("fast")
    one = lease("fast", "system", "granted", "fast")
    assert pool(monkeypatch, [one, one]).busy("fast") == "the card is full"
    assert pool(monkeypatch, [lease("chat", "interactive"), one, lease("operator_fast", "background")]).busy("fast") is None
    assert pool(monkeypatch, []).busy("agent-deep") == "Juniper has not lent this card"
    assert pool(monkeypatch, [], lent=True).busy("agent-deep") is None
    assert pool(monkeypatch, [], status="evicted").busy("agent-gpu2")


def test_it_never_uses_chats_card(monkeypatch):
    p = pool(monkeypatch, [])
    for lane in ("chat", "prime", "operator_chat", "any"):
        with pytest.raises(trial.Stop):
            p(lane, "x", 10, seed=1)


def test_the_stop_file_stops_it(monkeypatch, tmp_path):
    monkeypatch.setattr(trial, "HOME", tmp_path)
    (tmp_path / "STOP").touch()
    with pytest.raises(trial.Stop, match="stop file"):
        pool(monkeypatch, [])("fast", "x", 10, seed=1)
