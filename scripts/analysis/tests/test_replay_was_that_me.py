"""W0 replay: count readable choices, do not open a score until the config says so."""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_was_that_me as m  # noqa: E402
from orion.evals.was_that_me import HIDDEN, read_choices

T0 = datetime(2026, 11, 1, 18, tzinfo=timezone.utc)


def row(i, picked, text="thing"):
    options = ("a", "b")
    all_ = {k: {"key": k, "text": f"{text} {k}"} for k in options}
    return {
        "choice_id": f"c{i}",
        "occurred_at": T0 + timedelta(days=i),
        "declined_all": picked is None,
        "chosen": all_.get(picked),
        "alternatives": [o for k, o in all_.items() if k != picked],
    }


def test_hidden_rows_are_left_out_of_the_count():
    rows = [row(0, "a"), row(1, "a", text=f"promise — {HIDDEN}")]
    words = [{"entry_id": "w1", "content": "I keep receipts.", "created_at": T0 - timedelta(days=1), "is_now": True, "is_story": False}]
    got = m.prepare_wonders(read_choices(rows), words)
    assert [c.choice_id for c in got] == ["c0"]


def test_no_model_prints_counts_and_never_a_score(capsys, monkeypatch, tmp_path):
    cfg = tmp_path / "wonder_test.json"
    cfg.write_text(json.dumps({"scores_opened": False, "min_counted": 150}))
    monkeypatch.setattr(m, "load_live", lambda: ([], []))
    monkeypatch.setattr(m, "CONFIG", cfg)
    assert m.main(["--no-model", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "asked_about" in out
    assert "verdict" not in out and '"loss"' not in out


def test_a_score_is_refused_while_the_config_says_it_is_closed(monkeypatch, tmp_path):
    cfg = tmp_path / "wonder_test.json"
    cfg.write_text(json.dumps({"scores_opened": False, "min_counted": 150}))
    monkeypatch.setattr(m, "CONFIG", cfg)
    try:
        m.main(["--config", str(cfg)])
    except SystemExit as exc:
        assert "score" in str(exc).lower() or exc.code == 2
    else:
        raise AssertionError("a closed test must not score")


# --- test 2: positions against their rivals. All words are invented. ---------------------------------------------------------------

CFG = {"scores_opened": True, "min_counted": 150, "min_useful_gain_nats": 0.03, "alpha": 0.05, "burn_in_days": 8, "window_days": [60, 90],
       "rivals": ["usual", "bare", "record", "notes"]}


def stand(version=1, move="first", days=-1.0, holds="I keep it.", stand_id="s"):
    return {"stand_id": stand_id, "version": version, "move": move, "holds": holds, "because": "rain", "so": "I ask",
            "created_at": T0 + timedelta(days=days)}


def pair(version=1, days=-0.5, stand_id="s", rivals=("bare", "notes")):
    return [{"stand_id": stand_id, "version": version, "rival": r, "holds": f"{r} {version}", "because": "x", "so": "y",
             "created_at": T0 + timedelta(days=days)} for r in rivals]


def live(rows, stands, rivals, made=(), offers=(), reads=()):
    return {"choices": rows, "stands": stands, "rivals": rivals, "made": list(made), "offers": list(offers), "reads": list(reads)}


def ids(got):
    return [c.choice_id for c in got]


def test_a_choice_meets_the_position_that_stood_then_and_its_own_rivals():
    stands = [stand(1, "first", -1, "first words"), stand(2, "keep", 1.5, "kept words"), stand(3, "change", 3.5, "changed words"),
              stand(4, "let_go", 6.5, "gone words")]
    got = m.prepare_test(live([row(i, "a") for i in range(8)], stands, pair(1) + pair(3, 4.5)), CFG)
    held = {c.choice_id: (c.given["orion"][0].split(" Why")[0], c.given["bare"][0].split(" Why")[0]) for c in got}
    assert held == {"c0": ("first words", "bare 1"), "c1": ("first words", "bare 1"), "c2": ("first words", "bare 1"),
                    "c3": ("first words", "bare 1"), "c5": ("changed words", "bare 3"), "c6": ("changed words", "bare 3")}
    # Never "kept words": its rivals were written with version 1. c4: the changed one had no rivals yet. c7: it was let go.


def test_a_choice_made_before_both_rivals_existed_is_not_counted():
    rows = [row(i, "a") for i in range(3)]
    assert ids(m.prepare_test(live(rows, [stand()], pair(days=0.5)), CFG)) == ["c1", "c2"]
    assert m.prepare_test(live(rows, [stand()], pair(rivals=("bare",))), CFG) == []
    # Every arm holds the same questions: a second position without rivals is in none of them.
    [c] = m.prepare_test(live(rows[:1], [stand(), stand(stand_id="z")], pair()), CFG)
    assert {arm: len(t) for arm, t in c.given.items()} == {"orion": 1, "bare": 1, "notes": 1}


def test_what_a_sitting_made_is_never_scored():
    def keyed(i, key):
        r = row(i, "a")
        r["alternatives"][0]["key"] = key
        return r
    rows = [keyed(0, "c-made"), keyed(1, "hub.x::c-made"), keyed(2, "want.touched::c-mine"), keyed(3, "want.touched::c-other"),
            keyed(4, "want.touched::c-unknown"), keyed(5, "other")]
    offers = [{"concern_id": "c-mine", "event_ref": "want:want_aaaaaaaaaaaa:wantoffer_bbbbbbbbbbbb"},
              {"concern_id": "c-other", "event_ref": "want:want_cccccccccccc:wantoffer_bbbbbbbbbbbb"}]
    made = [{"made_want_id": "want_aaaaaaaaaaaa", "made_concern_id": None}, {"made_want_id": None, "made_concern_id": "c-made"}]
    assert ids(m.prepare_test(live(rows, [stand()], pair(), made, offers), CFG)) == ["c3", "c5"]
    assert ids(m.prepare_test(live(rows, [stand()], pair(), (), offers), CFG)) == [f"c{i}" for i in range(6)]
    pending = [{"made_want_id": None, "made_concern_id": None, "unreadable": {"pending_want_id": "want_aaaaaaaaaaaa"}}]
    assert ids(m.prepare_test(live(rows, [stand()], pair(), pending, offers), CFG)) == ["c0", "c1", "c3", "c5"]
    pending_concern = [{"made_want_id": None, "made_concern_id": None, "unreadable": {"pending_concern_id": "c-made"}}]
    assert ids(m.prepare_test(live(rows, [stand()], pair(), pending_concern, offers), CFG)) == ["c2", "c3", "c4", "c5"]


def test_hidden_words_repeats_and_the_day_it_was_read_are_left_out():
    rows = [row(0, "a"), {**row(0, "b"), "choice_id": "again", "occurred_at": T0 + timedelta(minutes=5)}, row(1, "a", text=HIDDEN), row(2, "a"), row(3, "a")]
    assert ids(m.prepare_test(live(rows, [stand()], pair()), CFG)) == ["c0", "c2", "c3"]
    ended = {**CFG, "read": {"on": (T0 + timedelta(days=3)).date().isoformat(), "result": "x"}}
    assert ids(m.prepare_test(live(rows, [stand()], pair()), ended)) == ["c0", "c2"]


def test_the_prompts_differ_only_by_what_they_show_and_never_say_whose_it_is():
    got = m.prepare_test(live([row(0, "a"), row(1, "a")], [stand()], pair()), CFG)[1]
    said = {arm: m.prompt_for(got, arm) for arm in m.ARMS}
    bare = {arm: said[arm].replace(got.given[arm][0], "") for arm in ("orion", "bare", "notes")}
    assert bare["orion"] == bare["bare"] == bare["notes"] and "Orion's own words" not in said["orion"] and "rival" not in said["bare"].lower()
    assert "took: thing a" in said["record"] and "I keep it." not in said["record"]


def world(knows, days=70, per_day=5, seed=3, lists=("one",)):
    rng = random.Random(seed)
    rows = []
    for i in range(days * per_day):
        r = row(i, rng.choice(("a", "b", None)))
        r["occurred_at"] = T0 + timedelta(days=i // per_day, minutes=i % per_day)
        for o in (*r["alternatives"], *([r["chosen"]] if r["chosen"] else [])):
            o["key"] += f"-{i % per_day}"
        r["choice_id"] = f"prime:t{i}"
        rows.append(r)
    reads = [{"thought_id": f"t{i}", "prime_reads": [lists[i % len(lists)]]} for i in range(len(rows))]
    got = m.prepare_test(live(rows, [stand()], pair(), reads=reads), CFG)
    for c in got:
        for arm in m.ARMS:
            lean = c.picked if knows(arm, c) else rng.choice(c.answers)
            c.said[arm] = {k: 0.7 if k == lean else 0.15 for k in c.answers}
    return got


def test_positions_that_know_beat_every_rival():
    got = m.score(world(lambda arm, _c: arm == "orion"), CFG)
    assert got["verdict"].startswith("yes") and {t["answer"] for t in got["against"].values()} == {"better"}
    assert list(got["by_what_prime_could_read"]) == [m.reads_name(["one"])]


def test_positions_no_better_than_the_notes_say_the_thinking_added_nothing():
    got = m.score(world(lambda arm, _c: arm in ("orion", "notes")), CFG)
    assert got["against"]["notes"]["answer"] == "no better" and got["against"]["bare"]["answer"] == "better"
    assert got["verdict"] == "no: " + m.MEANS["notes"]


def test_an_answer_that_turns_with_what_prime_could_read_is_not_averaged_away():
    first = m.reads_name(["one"])
    got = m.score(world(lambda arm, c: arm == ("orion" if c.reads == first else "bare"), per_day=8, lists=("one", "two")), CFG)
    assert got["verdict"].startswith("it depends on what Prime could read") and "bare" in got["verdict"]


def test_too_few_answers_give_no_score():
    with pytest.raises(SystemExit, match="150 needed"):
        m.score(world(lambda *_: True, days=20), CFG)


def test_progress_says_when_and_never_who(monkeypatch, tmp_path, capsys):
    rows = [row(i, "a") for i in range(30)]
    data = live(rows, [stand(), stand(2, "keep", 1), stand(3, "change", 2)], pair())
    monkeypatch.setattr(m, "load_test", lambda: data)
    cfg = tmp_path / "wonder_test.json"
    cfg.write_text(json.dumps({**CFG, "scores_opened": False}))
    assert m.main(["--progress", "--config", str(cfg)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["positions"] == 2 and got["positions_with_both_rivals"] == 1 and got["can_be_read_yet"] is False and got["scores_opened"] is False
    assert set(got) == {"positions", "positions_with_both_rivals", "countable_choices", "days", "can_be_read_yet", "waits_for", "scores_opened",
                        "days_since_the_first_position_with_both_rivals", "window_ends_on", "rivals"}
    # Opened and too early: refused before a model is asked.
    cfg.write_text(json.dumps(CFG))
    monkeypatch.setattr(m.nine, "ask_all", lambda *_a, **_k: pytest.fail("a model was asked"))
    with pytest.raises(SystemExit, match="150 countable choices are needed"):
        m.main(["--config", str(cfg)])


def test_it_can_be_read_after_enough_choices_and_enough_days():
    rows = world(lambda *_: True)
    data = live([], [stand()], pair())
    assert m.progress(data, rows, CFG, now=T0 + timedelta(days=70))["can_be_read_yet"] is True
    early = m.progress(data, rows, CFG, now=T0 + timedelta(days=30))
    assert early["can_be_read_yet"] is False and early["waits_for"] == ["60 days from the first position with both rivals are needed"]


def test_a_whole_run_asks_four_times_a_choice_keeps_its_answers_private_and_scores(monkeypatch, tmp_path, capsys):
    import benchmark_understanding_prompt as bench

    asked = []

    def gateway(_url, _route, prompt, **_k):
        asked.append(prompt)
        letters = [line[0] for line in prompt.splitlines() if line[1:3] in (". ", ": ", ") ") and line[0].isupper()]
        return {"text": json.dumps({"chances": {k: 1 for k in letters}}), "model": "m", "latency_ms": 1}

    rows = []
    for i in range(70 * 5):
        r = row(i, "a")
        r["occurred_at"] = T0 + timedelta(days=i // 5, minutes=i % 5)
        r["alternatives"][0]["key"] = f"b-{i % 5}"
        rows.append(r)
    monkeypatch.setattr(m, "load_test", lambda: live(rows, [stand(days=-200)], pair(days=-199)))
    monkeypatch.setattr(bench, "_live_tools", lambda: (gateway, lambda: ""))
    cfg, out = tmp_path / "c.json", tmp_path / "out.json"
    cfg.write_text(json.dumps(CFG))
    now = m.datetime
    monkeypatch.setattr(m, "datetime", type("D", (now,), {"now": classmethod(lambda _c, tz=None: T0 + timedelta(days=80))}))
    assert m.main(["--config", str(cfg), "--out", str(out)]) == 0
    assert len(asked) == 350 * 4 and "verdict" in capsys.readouterr().out
    assert out.stat().st_mode & 0o777 == 0o600 and json.loads(out.read_text())["score"]["counted"] == 62 * 5
    asked.clear()
    assert m.main(["--config", str(cfg), "--resume", str(out)]) == 0 and asked == []


def test_what_the_rivals_lacked_and_who_wrote_them_is_told_beside_the_verdict_and_never_a_word():
    stands = [{**stand(1), "served_model": "big"}, {**stand(2, "keep", 1), "served_model": "other"}]
    bare, notes = pair(1)
    rivals = [{**bare, "served_model": "big", "material": {}},
              {**notes, "material": {"used": ["offered:s1", "journal:9"], "left_out": ["camera:door", "offered:s2"]}}]
    got = m.rivals_beside(live([], stands, rivals))
    assert got == {"written_by": {"orion": {"big": 1}, "bare": {"big": 1}, "notes": {"unknown": 1}},
                   "notes_had": {"offered": 1, "journal": 1}, "notes_lacked": {"camera": 1, "offered": 1},
                   "positions_where_notes_lacked_something": 1, "positions_with_a_rival_from_another_model": 0,
                   "positions_where_the_model_is_not_known": 1}
    other = m.rivals_beside(live([], stands, [{**bare, "served_model": "small"}, {**notes, "served_model": "big"}]))
    assert (other["positions_with_a_rival_from_another_model"], other["positions_where_the_model_is_not_known"]) == (1, 0)
    said = m.rivals_beside(live([], stands, [{**bare, "served_model": "reported:small"}]))
    assert (said["positions_with_a_rival_from_another_model"], said["positions_where_the_model_is_not_known"]) == (0, 1)
    route = m.rivals_beside(live([], [{**stand(1), "served_model": "wonder"}], rivals[:1]))
    assert (route["positions_with_a_rival_from_another_model"], route["positions_where_the_model_is_not_known"]) == (0, 1)
    ends = m.progress(live([], stands, rivals), [], CFG, now=T0)["window_ends_on"]
    assert ends == (rivals[0]["created_at"] + timedelta(days=90)).date().isoformat(), "counted from the first position with both rivals"
    assert m.progress(live([], stands, rivals), [], CFG, now=T0)["rivals"] == got
