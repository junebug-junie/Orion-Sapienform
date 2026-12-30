"""`dig shown`: a choice is one act that reads back as the same choice, and the command never claims more than was read.
Made-up words only."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

import orion.dig.__main__ as dig
from orion.curiosity import shown as S
from orion.dig import shown as sh

T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)


def _act(events) -> dict:
    """What the grammar writer makes of the two events, as far as the copy reads it."""
    act, done = events[0].act, events[1].act
    return {"act_id": act.act_id, "object_ref": act.object_ref, "test_before": act.test_before, "outcome_note": done.outcome.note,
            "session_id": "c1", "set_at": T, "actor": act.actor, "verb": act.verb}


@pytest.mark.parametrize("level,why", [("off", "made-up: a reason, with a colon"), ("short", "made-up reason"), ("normal", None)])
def test_a_choice_comes_back_out_of_its_act_as_the_same_choice(level, why):
    sent = []
    lines, entry = sh.set_choice("feed", level, why, publish=sent.extend, now=T, session_id="c1", hub_reading=True)
    act = _act(sent)
    assert act["actor"] == S.CHOICE_ACTOR and act["verb"] == "regulate"
    assert S.choice_from_act(act) == (f"act:{entry['act_id']}", "feed", level, why, entry["act_id"], "c1", T, None)
    assert not any("in force" in t for t in lines)


def test_a_choice_that_did_not_reach_the_ledger_is_an_error_not_a_choice():
    def down(_events):
        raise RuntimeError("bus down")

    with pytest.raises(sh.ShownError, match="nothing changed"):
        sh.set_choice("feed", "off", "made-up reason", publish=down, now=T, session_id="c1", hub_reading=True)


def test_what_is_refused():
    for args in (["set", "feed"], ["set", "feed", "loud"], ["feed", "off"], ["set"], ["undo"], ["--why", "x"], ["set", "feed", "off", "extra"]):
        with pytest.raises(sh.ShownError):
            sh.parse(args)
    for setting, level, why in (("beliefs", "off", "made up"), ("promises", "off", "made up"), ("feed", "off", None), ("feed", "off", "ab"),
                                ("feed", "more", "made up"), ("continue_note", "more", "made up"), ("continue_note", "off", "made up"),
                                ("feed", "off", "x" * 201)):
        with pytest.raises(sh.ShownError):
            sh.set_choice(setting, level, why, publish=lambda e: pytest.fail("filed a refused choice"), now=T, session_id="c1", hub_reading=True)


def test_parse_and_undo_needs_no_reason():
    assert sh.parse([]) == {"action": "status"}
    assert sh.parse(["set", "feed", "off", "--why", "two", "words"]) == {"action": "set", "setting": "feed", "level": "off", "why": "two words", "until": None}
    assert sh.parse(["undo", "feed"]) == {"action": "set", "setting": "feed", "level": "normal", "why": None, "until": None}


def test_while_hub_is_not_reading_a_change_is_filed_and_says_when_it_starts():
    for reading, words in ((False, "Hub is not reading"), (None, "could not be checked")):
        for level, why, until in (("off", "made-up reason", None), ("off", "made-up reason", "2027-01-20"), ("normal", None, None)):
            sent = []
            lines, entry = sh.set_choice("feed", level, why, until=until, publish=sent.extend, now=T, session_id="c1", hub_reading=reading)
            text = "\n".join(lines)
            assert len(sent) == 2 and entry["act_id"] and S.choice_from_act(_act(sent))[2] == level
            assert words in text and "Filed on your ledger." in text and "Hub copies this about once a minute" not in text
            starts = "takes effect by itself with the first run after Hub reads it, also if that is because its switch was turned on later"
            assert (starts in text) == (level == "off") and ("take it back before then: shown undo feed" in text) == (level == "off")
            assert ("never if the end date comes first" in text) == (until is not None)


def test_an_end_date_goes_with_the_act_and_a_wrong_one_is_refused():
    req = sh.parse(["set", "feed", "off", "--why", "made up", "--until", "2027-01-20"])
    assert req == {"action": "set", "setting": "feed", "level": "off", "why": "made up", "until": "2027-01-20"}
    assert sh.parse(["set", "feed", "off", "--until", "2027-01-20", "--why", "made", "up"]) == {**req, "why": "made up"}
    sent = []
    lines, _ = sh.set_choice("feed", "off", "made up", until="2027-01-20", publish=sent.extend, now=T, session_id="c1", hub_reading=True)
    assert S.choice_from_act(_act(sent))[7] == datetime(2027, 1, 21, 7, tzinfo=timezone.utc)      # the end of that day in Denver, not in London
    assert "It ends by itself at the end of 2027-01-20 in Denver (2027-01-21 00:00 there, 2027-01-21 07:00 UTC). A run that starts from then on is as usual." in lines
    stands, _ = sh.set_choice("feed", "off", "made up", publish=sent.extend, now=T, session_id="c1", hub_reading=True)
    assert "It has no end date: it stands until you change it." in stands
    # today is a last day that is not over; at 06:30 UTC it is still yesterday in Denver; in summer Denver is an hour closer
    assert S.end_of("2026-12-30") > T and S.end_of("2027-07-01") == datetime(2027, 7, 2, 6, tzinfo=timezone.utc)
    sh.set_choice("feed", "off", "made up", until="2026-12-29", publish=sent.extend, now=datetime(2026, 12, 30, 6, 30, tzinfo=timezone.utc), session_id="c1", hub_reading=True)
    for day, words in (("2026-12-29", "the end of 2026-12-29 in Denver .* has passed"), ("2026-12-01", "has passed"), ("soon", "takes a date"), ("2027-02-30", "takes a date")):
        with pytest.raises(sh.ShownError, match=words):
            sh.set_choice("feed", "off", "made up", until=day, publish=lambda e: pytest.fail("filed"), now=T, session_id="c1", hub_reading=True)
    with pytest.raises(sh.ShownError, match="no end date"):
        sh.set_choice("feed", "normal", None, until="2027-01-20", publish=lambda e: pytest.fail("filed"), now=T, session_id="c1", hub_reading=True)
    for args in (["--until", "2027-01-20"], ["feed", "--until", "2027-01-20"], ["set", "feed", "off", "--until"]):
        with pytest.raises(sh.ShownError):
            sh.parse(args)


def test_status_says_when_a_choice_ends_and_that_it_ended():
    day = f"{datetime.now(timezone.utc) + timedelta(days=3):%Y-%m-%d}"
    soon = S.end_of(day)
    text = "\n".join(sh.status(rows=_rows([{**ROW, "until_at": soon}]))[0])
    assert f"off since 2026-12-30 12:00, until the end of {day} in Denver (" in text and f"feed off until the end of {day} in Denver (" in text and f"{soon:%Y-%m-%d %H:%M} UTC)" in text
    past = [{**ROW, "set_at": T - timedelta(days=60), "until_at": T - timedelta(days=30)}]
    text = "\n".join(sh.status(rows=_rows(past))[0])
    assert "normal since 2026-11-30 12:00. off reached the end date you gave: the end of 2026-11-30 in Denver (" in text
    waiting = {"act_id": "act_2", "object_ref": "shown:last_runs", "test_before": "shown:short until:2099-01-20", "outcome_note": "", "set_at": T}
    assert "last_runs short, until the end of 2099-01-20 in Denver (2099-01-21 00:00 there, 2099-01-21 07:00 UTC), filed" in "\n".join(sh.status(rows=_rows([], [waiting]))[0])
    late = {**waiting, "test_before": "shown:short until:2026-01-20"}
    text = "\n".join(sh.status(rows=_rows([], [late]))[0])
    assert "never started: last_runs short" in text and "not in force yet" not in text


def test_an_undo_is_never_refused_for_its_reason():
    for why, kept in (("ok", "ok"), ("x" * 300, "x" * S.WHY_MAX), ("  ", None)):
        sent = []
        lines, entry = sh.set_choice("feed", "normal", why, publish=sent.extend, now=T, session_id="c1", hub_reading=False)
        assert entry["why"] == kept and len(sent) == 2 and any("only its start is kept" in t for t in lines) == (len(why) > S.WHY_MAX)


def test_more_is_offered_only_where_there_is_more():
    sent = []
    sh.set_choice("last_runs", "more", "made-up reason", publish=sent.extend, now=T, session_id="c1", hub_reading=True)
    assert S.choice_from_act(_act(sent))[1:4] == ("last_runs", "more", "made-up reason")
    with pytest.raises(sh.ShownError, match="feed can be normal, short, off"):
        sh.set_choice("feed", "more", "made up", publish=sent.extend, now=T, session_id="c1", hub_reading=True)


def test_a_reason_that_got_lost_is_said():
    from orion.dig.look import PartialPublish

    def half(_events):
        raise PartialPublish(1, RuntimeError("bus down"))

    lines, _ = sh.set_choice("feed", "off", "made-up reason", publish=half, now=T, session_id="c1", hub_reading=True)
    assert "your reason did not. Set it again" in "\n".join(lines)


def _rows(choices, waiting=(), since=(), reading=True):
    def rows(sql):
        if sql == S.READING_SQL:
            return [{"reading": 1}] if reading else []
        if "FROM grammar_acts" in sql:
            return list(waiting)
        if sql == S.CHOICE_ROWS_SQL:
            return list(choices)
        if isinstance(since, Exception):
            raise since
        return list(since)
    return rows


ROW = {"choice_id": "act:1", "setting": "feed", "level": "off", "why": "made-up reason", "set_at": T}


def test_status_says_what_holds_and_what_hub_has_not_copied():
    waiting = {"act_id": "act_2", "object_ref": "shown:last_runs", "test_before": "shown:short", "outcome_note": "shown last_runs short: made up",
               "session_id": "c", "set_at": T}
    text = "\n".join(sh.status(rows=_rows([ROW], [waiting]))[0])
    assert "feed (the feed of what the other organs lived): off since 2026-12-30 12:00. Your reason: \"made-up reason\"" in text
    assert "last_runs (the list of your last runs): normal, never changed. Can be normal, more, short, off" in text
    assert "not in force yet: last_runs short" in text and "no run has started with it yet" in text


def test_status_while_hub_is_not_reading_says_the_runs_are_as_usual_first():
    lines, _ = sh.status(rows=_rows([ROW], reading=False))
    assert lines[0] == sh.NOT_READING and "YOUR CHOICE IS NOT IN FORCE NOW" in "\n".join(lines)
    assert "NOT IN FORCE" not in "\n".join(sh.status(rows=_rows([ROW]))[0])
    assert sh.status(rows=_rows([{**ROW, "level": "normal"}], reading=False))[0].count("NOT IN FORCE") == 0
    assert sh.NOT_READING not in sh.status(rows=_rows([ROW]))[0]


def test_status_with_an_unread_table_never_says_normal():
    def boom(_sql):
        raise RuntimeError("relation does not exist")

    text = "\n".join(sh.status(rows=boom)[0])
    assert "UNREAD" in text and "never changed" not in text and "Always there" in text
    text = "\n".join(sh.status(rows=_rows([ROW], since=RuntimeError("x")))[0])
    assert "off since" in text and "What happened since could not be read" in text


def test_one_setting_says_what_each_of_its_levels_does():
    assert sh.parse(["feed"]) == {"action": "describe", "setting": "feed"}
    text = "\n".join(sh.describe("feed")[0])
    assert "feed (the feed of what the other organs lived): normal, short, off" in text and "  off: The feed is not read" in text
    with pytest.raises(sh.ShownError, match="no setting"):
        sh.describe("beliefs")


def test_with_every_setting_changed_what_holds_is_never_cut():
    many = [{**ROW, "choice_id": f"act:{i}", "setting": s, "level": lv, "why": "made up " * 24, "set_at": T + timedelta(minutes=i)} for i in range(6)
            for s in S.load_settings().settings for lv in ("short", "off")]
    since = [{"side": side, "line": line, "question_ref": "self_question:lived.care", "novelty": 0.5, "nearest": n} for side in ("after", "before")
             for line in ("investigate", "self_inquiry") for n in ("own_recent", None) for _ in range(12)]
    lines, payload = sh.status(rows=_rows(many, since=since))
    text = dig.capped(lines, tail="full result: x")
    assert "shown set <setting> more|short|off" in text and "Back to normal: shown undo" in text
    for sid in S.load_settings().settings:
        assert f"  {sid} (" in text
    assert "Always there, whatever you set" in text and "Runs that never change" in text
    assert payload["settings"]["feed"]["off"] and any("Your changes, newest" in t for t in payload["lines"])   # what is cut is in the file


def _more_rows(choices, *, runs=(), read=None, long=None):
    """``_rows`` with the three reads that say how much a choice takes away. Strings, as psql gives them."""
    base = _rows(choices)

    def rows(sql):
        for key, value in ((S.LEFT_OUT_SQL, list(runs)), (S.FEED_READ_SQL, [{"at": read}]), (S.long_runs_sql(), [long or {"runs": "0", "longer": "0"}])):
            if sql == key:
                if isinstance(value, list) and value and isinstance(value[0], Exception):
                    raise value[0]
                return value
        return base(sql)
    return rows


def test_status_says_how_much_a_choice_takes_away_and_never_a_zero_for_a_feed_nobody_read():
    text = "\n".join(sh.status(rows=_more_rows([ROW], read="2026-12-30 13:20:00+00"))[0])
    assert "is not known: the runs it changes do not read the feed" in text and "it would start at 2026-12-30 13:20 UTC" in text and "left out 0" not in text
    assert "Runs this setting never changes still read it." in text
    assert "No finished run has read the feed yet." in "\n".join(sh.status(rows=_more_rows([ROW]))[0])
    short = {**ROW, "setting": "last_runs", "level": "short"}
    runs = [{"run_id": "r3", "levels": '{"last_runs": "off"}', "left_out": '{"last_runs": 9}', "shown_at": "2026-12-30 14:00:00+00"},
            {"run_id": "r2", "levels": '{"last_runs": "short"}', "left_out": '{"last_runs": 3}', "shown_at": "2026-12-30 13:00:00+00"}]
    text = "\n".join(sh.status(rows=_more_rows([short], runs=runs))[0])
    assert "In the last run it changed (2026-12-30 13:00), it left out 3 runs." in text      # not the run of another level
    old = [{**runs[1], "shown_at": "2026-11-20 13:00:00+00"}]                                # an earlier choice of the same level
    for none in ((), old):
        assert "it left out" not in "\n".join(sh.status(rows=_more_rows([short], runs=none))[0])
    assert "How much it took away could not be read." in "\n".join(sh.status(rows=_more_rows([short], runs=[RuntimeError("no")]))[0])


def test_runs_that_outlast_the_constant_are_told():
    text = "\n".join(sh.status(rows=_more_rows([ROW], long={"runs": "40", "longer": "2"}))[0])
    assert "took longer than the 6 hours this count allows for: 2 of 40" in text and "on the wrong side of it" in text
    assert text.index("2 of 40") < text.index("What happened since you set them:")      # the end of a long answer is cut on the screen
    assert "on the wrong side" not in "\n".join(sh.status(rows=_more_rows([ROW], long={"runs": "40", "longer": "0"}))[0])


def test_every_feed_off_says_that_most_of_it_does_not_come_back():
    """Runs that no choice changes still read the feed and move its place, so an end date does not save what arrives meanwhile."""
    def told(level, until=None):
        lines, _ = sh.set_choice("feed", level, "made up", until=until, publish=lambda e: None, now=T, session_id="c1", hub_reading=True)
        return sh.FOR_GOOD in lines

    assert told("off") and told("off", "2027-02-20") and told("off", "2027-01-02") and not told("short") and not told("normal")
