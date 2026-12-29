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


@pytest.fixture(autouse=True)
def _few_flips(monkeypatch):
    monkeypatch.setattr(trial, "FLIPS", 2000)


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
    assert "held no rows" in lib.measure(b, 1, read).words
    with pytest.raises(lib.NoRecord, match="no rows yet"):
        lib.measure(b, 2, read)


def test_day_lists_and_newest_rows_end_at_the_bet():
    b, asked = bet("SELECT count(*) FROM vision_percept_expectation"), []

    def read(sql, gone=0):
        asked.append(sql)
        if "AS oldest" in sql:
            return [{"oldest": "2026-11-01T00:00:00+00:00", "n": 9, "late": 0}]
        if "row_to_json" in sql:
            return [{"words": "{a row}", "at": "2026-12-10T11:00:00+00:00"}]
        return [{"n": gone}] if "GROUP BY" not in sql else [{"day": "2026-12-09", "n": 4}]
    made = lib.newest("vision_percept_expectation", b, read), lib.days("vision_percept_expectation", b, read)
    assert "{a row}" in made[0].words and "a row" not in made[0].label and "2026-12-09: 4 rows" in made[1].words
    for sql in asked:
        assert "emitted_at <= '2026-12-10T12:00:00" in sql and "scored_at <= '2026-12-10T12:00:00" in sql
    with pytest.raises(lib.NoRecord, match="changed after the bet"):
        lib.newest("vision_percept_expectation", b, lambda sql: read(sql, gone=1))


def test_a_table_that_was_changed_or_pruned_against_the_lists_is_found():
    def says(table, upd, dele):
        return lib.check_never_changed(lambda sql: [{"relname": table, "n_tup_upd": upd, "n_tup_del": dele}])
    assert says("dreams", 0, 0) == [] and says("episode_memory", 5, 0) == [] and says("gpu_pool_events", 0, 5) == []
    assert says("dreams", 1, 0) == ["dreams: 1 updates"] and says("dreams", 0, 2) == ["dreams: 2 deletes"]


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


def model(quote="2026-12-01: 12 rows", bad=(), first="yes", stops=False):
    """A model that answers by what it is asked. ``bad``: words of a prompt that get an unusable answer."""
    seen = []

    def send(lane, prompt, max_tokens, *, seed):
        seen.append((lane, prompt))
        if any(b in prompt for b in bad):
            return "no json here", lane
        if "opposite answers and be tested" in prompt:
            got = {"answer": first, "because": "it always was so before", "chance_yes": 0.7 if first == "yes" else 0.3}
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
            got = {"claim": "it will hold as it did", "would_be_false_if": "a window with none at all", "open": [] if stops else ["O1"]}
        else:
            got = {"verdict": "yes", "claim": "it held before", "for": ["R1"] if "R1:" in prompt else [], "against": [], "chance_yes": 0.9}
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
    assert got["ending"] == "nothing_to_open" and got["calls"] == 2 and got["p"] == pytest.approx(0.6)
    two = trial.way_two(question(records=False), LANES, calls(tmp_path, model()), 2)
    assert two["calls"] == 2 and two["checkers"] == 1


def test_an_unusable_answer_is_scored_as_a_coin(tmp_path):
    three = trial.way_three(question(), LANES, calls(tmp_path / "a", model(bad=("opposite answers and be tested",))))
    assert three["unusable"] == 1 and three["start"] == pytest.approx(0.5)
    two = trial.way_two(question(), LANES, calls(tmp_path / "b", model(bad=("Give your answer in this shape",))), 8)
    assert two["p"] == pytest.approx(0.5) and two["unusable"] == two["checkers"]


@pytest.mark.parametrize("stops", (False, True))
@pytest.mark.parametrize("n", range(6, 13))
def test_both_ways_get_the_same_number_of_calls(n, stops, tmp_path):
    got = trial.way_two(question(), LANES, calls(tmp_path, model(stops=stops)), n)
    assert n - got["calls"] in ((0, 1) if stops else (0,))


def test_the_first_checker_is_the_one_that_was_built(tmp_path):
    for n in range(6, 13):
        assert trial.size(n) == trial.CHECKER_CALLS == 4
    c = calls(tmp_path, model())
    trial.way_two(question(), LANES, c, 6)
    assert {p.name for p in c.where.glob("two-1-*")} == {"two-1-look1-1.json", "two-1-look2-1.json", "two-1-look3-1.json", "two-1-end-1.json"}


def test_way_two_is_the_mean_of_its_checkers_in_log_odds(tmp_path, monkeypatch):
    said = iter([0.9, 0.5])
    monkeypatch.setattr(trial, "checker", lambda *a: {"lane": "x", "p": next(said), "used": 4, "opened": 0})
    got = trial.way_two(question(), LANES, None, 8)
    assert got["p"] == pytest.approx(0.75) and got["first"] == 0.9       # odds 9 and 1: their mean in logs is 3


@pytest.mark.parametrize("first, start, end", (("yes", 0.6, 0.8904), ("no", 0.4, 0.7831)))
def test_the_final_chance_by_hand_whoever_goes_first(first, start, end, tmp_path):
    # Whoever holds "yes" says 0.8 on each test, whoever holds "no" 0.3. The readings are yes, no, yes, yes: odds times 8/3, 2/7, 8/3, 8/3.
    got = trial.way_three(question(), LANES, calls(tmp_path, model(first=first)))
    assert got["start"] == pytest.approx(start) and sorted(got["outcomes"].values()) == ["no", "yes", "yes", "yes"]
    assert got["p"] == pytest.approx(end, abs=1e-3) and got["even"] == pytest.approx(0.8442, abs=1e-3)


def test_no_more_texts_are_read_than_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "READINGS_MAX", 0)
    got = trial.way_three(question(), LANES, calls(tmp_path, model()))
    assert got["calls"] == 6 and len(got["outcomes"]) < 4


def test_a_quote_of_the_title_is_no_quote(tmp_path):
    title = next(r["label"] for r in question().records if r["kind"] != "measure")
    got = trial.way_three(question(), LANES, calls(tmp_path, model(quote=title)))
    assert got["unusable"] > 0 and "unclear" in got["outcomes"].values()


def test_unusable_guesses_leave_the_start_and_are_counted_apart(tmp_path):
    got = trial.way_three(question(), LANES, calls(tmp_path, model(bad=("SUPPOSE YOUR ANSWER",))))
    assert got["ending"] == "no_usable_guess" and got["p"] == got["start"] and got["unusable"] == 2


def test_the_checker_sees_every_record_s_words_as_an_option(tmp_path):
    send = model()
    trial.checker(question(), "two-1", "fast", calls(tmp_path, send), 4)
    first = send.seen[0][1]
    assert [n for n in range(1, 9) if f"\nO{n}: " in first] == [1, 2, 3, 4] and "number 2: 2" in first and "12 rows" in first


def ends(tmp_path, **said):
    """The end of one checker that opened R1, for a verdict it may not give."""
    inner = model()

    def send(lane, prompt, max_tokens, *, seed):
        if "Give your answer in this shape" in prompt:
            return json.dumps({"verdict": "yes", "claim": "it held before", "for": ["R1"], "against": [], "chance_yes": 0.9, **said}), lane
        return inner(lane, prompt, max_tokens, seed=seed)
    return trial.checker(question(), "two-1", "fast", calls(tmp_path, send), 4)["p"]


def test_a_checker_s_end_rests_on_what_it_opened(tmp_path):
    assert ends(tmp_path / "a") == 0.9
    for n, bad in enumerate(({"for": []}, {"for": ["R9"]}, {"claim": "R9 shows it"}, {"chance_yes": 0.1}, {"verdict": "no", "chance_yes": 0.1, "for": []})):
        assert ends(tmp_path / str(n), **bad) is None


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


def test_a_shared_belief_makes_one_cluster():
    a, b = bet("SELECT 1 FROM dreams", prior_ids=["x"]), bet("SELECT 1 FROM work_chain", prior_ids=["x", "y"])
    assert trial.clusters_of([a, b]) == [1, 1] and trial.clusters_of([a, bet("SELECT 1 FROM work_chain", prior_ids=["y"])]) == [1, 2]


def test_the_rescaled_chances_do_not_reward_hedging():
    hits, sure = [n % 5 > 0 for n in range(40)], [0.98 if n % 4 else 0.02 for n in range(40)]
    half = [1 / (1 + ((1 - p) / p) ** 0.5) for p in sure]
    each = list(range(40))
    raw = sum(trial.loss(a, h) - trial.loss(b, h) for a, b, h in zip(half, sure, hits)) / 40
    a, b = trial.rescaled(half, hits, each), trial.rescaled(sure, hits, each)
    after = sum(trial.loss(x, h) - trial.loss(y, h) for x, y, h in zip(a, b, hits)) / 40
    assert raw < -0.3 and abs(after) < 0.03
    assert trial.auc(half, hits) == trial.auc(sure, hits) and trial.auc([0.9, 0.1], [True, False]) == 1.0


def test_the_verdict_follows_the_rules_fixed_before():
    def row(n, hit, stated, two, three):
        return {"hit": hit, "stated_p": stated, "cluster": n, "two": {"p": two, "first": two, "unusable": 0, "calls": 1}, "earlier": 0.5,
                "three": {"p": three, "start": 0.5, "even": 0.5, "ending": "one_held", "unusable": 0, "calls": 1}}
    better = trial.verdict([row(n, n % 5 > 0, 0.7, 0.6, 0.9 if n % 5 else 0.1) for n in range(20)])
    assert better["rivals_earn_their_place"] and not better["stop_and_ask_juniper"]
    assert not better["but_only_less_sure"]
    weak = trial.verdict([row(n, n % 3 > 0, 0.7, 0.6 if n % 3 else 0.42, 0.602 if n % 3 else 0.418) for n in range(20)])
    assert weak["tests"]["rivals_vs_one_checker"]["nats_a_bet"] < 0 and weak["rivals_earn_their_place"] == (weak["tests"]["rivals_vs_one_checker"]["p"] < 0.05)
    hedge = trial.verdict([row(n, n % 5 > 0, 0.7, 0.98 if n % 4 else 0.02, 0.5) for n in range(40)])
    assert hedge["rivals_earn_their_place"] and hedge["but_only_less_sure"]
    chance_only = trial.verdict([row(n, n % 5 > 0, 0.7, 0.6, 0.62 if n in (1, 2) else 0.6) for n in range(20)])
    assert chance_only["tests"]["rivals_vs_one_checker"]["nats_a_bet"] < 0 and not chance_only["rivals_earn_their_place"]      # better, by two bets: not shown
    same = trial.verdict([row(n, n % 5 > 0, 0.7, 0.7, 0.7) for n in range(20)])
    assert not same["rivals_earn_their_place"] and same["stop_and_ask_juniper"]


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A list of two bets with records, a finished run, and everything as it was when the run began."""
    monkeypatch.setattr(trial, "HOME", tmp_path)
    monkeypatch.setattr(trial, "FREEZE", tmp_path / "freeze.json")
    bets, library = [], {}
    for n, run_id in enumerate(("aa", "bb")):
        trial.save(tmp_path / f"library/{run_id}.json", {"run_id": run_id, "sql": "", "rule": "> 0", "placed": "", "deadline": "", "records": []})
        library[run_id] = {"sha256": trial.hashlib.sha256((tmp_path / f"library/{run_id}.json").read_bytes()).hexdigest()}
        bets.append({"run_id": run_id, "hit": n == 0, "stated_p": 0.8, "cluster": n, "design_77": True})
        way = {"p": 0.7, "first": 0.7, "start": 0.5, "even": 0.5, "unusable": 0, "calls": 2, "ending": "not_settled"}
        trial.save(tmp_path / f"scored/results/{run_id}.json", {"run_id": run_id, "two": way, "three": way})
    trial.save(trial.FREEZE, {"bets": bets, "library": library})
    trial.save(tmp_path / "scored/setup.json", {"code": trial.code_now()})
    monkeypatch.setattr(trial, "verdict", len)
    return tmp_path


def test_nothing_is_scored_before_every_bet_is_done(frozen):
    assert [b["run_id"] for b in trial.score(frozen / "scored")["bets"]] == ["aa", "bb"]
    (frozen / "scored/results/bb.json").unlink()
    with pytest.raises(SystemExit, match="bb is not done"):
        trial.score(frozen / "scored")


def test_other_records_or_other_code_are_not_scored(frozen):
    (frozen / "library/aa.json").write_text("{}")
    with pytest.raises(SystemExit, match="not those of the run"):
        trial.score(frozen / "scored")


def test_a_scored_run_starts_only_as_the_protocol_says(frozen, monkeypatch):
    a, got = trial.argparse.Namespace(lanes=["fast", "agent-deep"], scored=True, dry=None), json.loads(trial.FREEZE.read_text())
    lanes, clean = [None], [True]
    monkeypatch.setattr(trial, "chosen_lanes", lambda: lanes[0])
    monkeypatch.setattr(trial, "committed", lambda p: clean[0])
    monkeypatch.delenv("EXPEDITIONS_SCORED_RUN", raising=False)
    assert "EXPEDITIONS_SCORED_RUN" in trial.refusal(a, got)
    monkeypatch.setenv("EXPEDITIONS_SCORED_RUN", "yes")
    assert "protocol" in trial.refusal(a, got)
    lanes[0] = ["fast", "agent-deep"]
    assert trial.refusal(a, got) is None
    clean[0] = False
    assert "not committed" in trial.refusal(a, got)
    clean[0] = True
    (frozen / "library/bb.json").write_text("{}")
    assert "bb" in trial.refusal(a, got)
    a.lanes = ["fast", "fast"]
    assert "two different cards" in trial.refusal(a, got)


def test_a_dry_run_takes_no_bet_that_will_be_scored(frozen):
    got = json.loads(trial.FREEZE.read_text())
    ask = lambda *ids: trial.refusal(trial.argparse.Namespace(lanes=["fast", "agent"], scored=False, dry=list(ids)), got)      # noqa: E731
    assert ask("x", "y", "z") is None and ask("x", "aa") and ask("w", "x", "y", "z")


def test_the_cards_come_from_the_protocol(tmp_path):
    p = tmp_path / "p.md"
    p.write_text("Cards for the scored run: not chosen yet.\n")
    assert trial.chosen_lanes(p) is None
    p.write_text("x\nCards for the scored run: `fast` and `agent-deep`.\n")
    assert trial.chosen_lanes(p) == ["fast", "agent-deep"]


def test_a_card_that_can_not_do_the_work_ends_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "HOME", tmp_path)
    monkeypatch.setattr(trial, "JUDGE_AFTER", 2)
    for run_id in ("aa", "bb"):
        q = question()
        trial.save(tmp_path / f"library/{run_id}.json", {**q.__dict__, "run_id": run_id})
    with pytest.raises(trial.Stop, match="can not do the work"):
        trial.run(["aa", "bb"], LANES, tmp_path / "scored", model(bad=("SUPPOSE YOUR ANSWER",)))
    assert len(trial.run(["aa", "bb"], LANES, tmp_path / "fine", model())) == 2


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


def replied(text="{}", model="small", finish="stop"):
    return {"model": model, "choices": [{"message": {"content": text}, "finish_reason": finish}]}


def test_a_lane_keeps_its_model_and_an_empty_reply_ends_the_run(monkeypatch):
    p, kept = pool(monkeypatch, []), []
    p.on_model = kept.append
    assert p.said("fast", replied()) == ("{}", "small") and kept == [{"fast": "small"}]
    for lane, reply in (("fast", replied(model="other")), ("agent-deep", replied()), ("fast", replied(text=" ")), ("fast", replied(model=""))):
        with pytest.raises(trial.Stop):
            p.said(lane, reply)
    assert p.said("agent-deep", replied(model="big"))[1] == "big" and p.said("fast", replied('{"a": 1}', finish="length"))[0] == "(cut off)"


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
