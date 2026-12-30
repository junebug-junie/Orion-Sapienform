"""The readout of wonders test 3 (scripts/analysis/prime_position_holdback.py)."""
from datetime import datetime, timedelta, timezone

from orion.schemas.prime_positions import POSITIONS_OFFERED, POSITIONS_UNREAD_HEADER
from scripts.analysis import prime_position_holdback as m

T0 = datetime(2027, 3, 1, tzinfo=timezone.utc)


def rows(shown_declines, held_declines, n=150, *, hours=1.0):
    """4 shown to 1 held back, with the given shares of "none"."""
    out = []
    for i in range(n * 5):
        held = i % 5 == 4
        k, share = (i // 5, held_declines) if held else (i - i // 5, shown_declines)
        out.append({"drawn_at": T0 + timedelta(hours=i * hours), "arm": "held_back" if held else "shown", "picture": "shown" if i % 3 else "held_back",
                    "declined_all": (k * 37) % 100 < share * 100})
    return out


def test_no_difference_takes_the_section_out_and_a_difference_does_not():
    same = m.readout(rows(0.5, 0.5), now=T0)
    assert same["status"] == "READY" and same["verdict"] == m.COMES_OUT and "comes out of Prime" in m.COMES_OUT
    apart = m.readout(rows(0.3, 0.6), now=T0)
    assert apart["decline_p"] < 0.05 and "change" in apart["verdict"]
    assert set(apart["had_the_picture"]) == {"shown", "held_back"} and all(0.5 < v < 0.8 for v in apart["had_the_picture"].values())


def test_a_thought_that_was_drawn_and_lost_is_counted_per_group_and_never_compared():
    whole = rows(0.5, 0.5)
    lost = [{**r, "on_offer": False, "declined_all": True} for r in whole if r["arm"] == "shown"][:60]
    got = m.readout(sorted(whole + lost, key=lambda r: r["drawn_at"]), now=T0)
    clean = m.readout(whole, now=T0)
    assert got["drawn_and_lost"] == {"shown": 60, "held_back": 0} and got["lost_p"] < 0.05
    assert clean["drawn_and_lost"] == {"shown": 0, "held_back": 0} and clean["lost_p"] == 1.0
    assert all(got[k] == clean[k] for k in ("shown", "held_back", "decline_p", "verdict"))
    assert "drawn_and_lost" not in m.readout(whole[:50] + lost, now=T0), "no number per group before the end"


def test_later_thoughts_never_change_the_answer():
    first = rows(0.5, 0.5)
    more = [{**r, "drawn_at": r["drawn_at"] + timedelta(days=40), "declined_all": r["arm"] == "shown"} for r in first]
    assert m.readout(first + more, now=T0) == m.readout(first, now=T0)


def test_before_both_groups_are_full_no_number_is_given_per_group():
    early = m.readout(rows(0.2, 0.9, n=100), now=T0 + timedelta(days=30))
    assert early["status"] == "KEEP_GOING" and early["choices"] == 500 and not {"shown", "held_back", "decline_p"} & set(early)
    assert m.readout([], now=T0)["status"] == "KEEP_GOING"


def test_a_comparison_that_starves_is_no_answer_and_not_a_no():
    slow = rows(0.2, 0.9, hours=24.0)  # both groups would fill, but only after two years
    late = m.readout(slow, now=T0 + timedelta(days=m.MAX_DAYS + 1))
    assert late["status"] == "TOO_FEW_IN_TIME" and late["verdict"] == m.NO_ANSWER and late["choices"] == m.MAX_DAYS + 1


def test_the_plan_is_in_the_file_and_nobody_can_pass_another(capsys):
    assert (m.PER_GROUP, m.MAX_DAYS, m.HOLDBACK) == (150, 90, 0.2)
    for option in ("--per-group", "--since"):
        try:
            m.main([option, "9"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(option)


def test_progress_never_reads_the_groups_and_counts_no_failed_read(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(m.sibling.check_self_now_gate, "_read", lambda sql: asked.append(sql) or "[]")
    assert m.main(["--progress"]) == 0
    [sql] = asked
    assert "_arm" not in sql and f"'{POSITIONS_OFFERED}' = ANY" in sql and POSITIONS_UNREAD_HEADER != POSITIONS_OFFERED
    said = m.progress([{"thought_at": T0.isoformat(), "declined_all": False}], now=T0)
    assert said["expected_combined"] == 750 and said["thoughts_with_choice"] == 1 and not {"shown", "held_back"} & set(said)


def test_the_receipt_asks_for_this_table(monkeypatch):
    asked = []

    def refused(sql):
        asked.append(sql)
        raise RuntimeError("permission denied for table prime_position_arm")

    monkeypatch.setenv(m.sibling.TURN_LOGIN, "postgresql://orion_readonly:pw@host/db")
    monkeypatch.setattr(m.sibling.check_self_now_gate, "_read", refused)
    assert m.main(["--check-login"]) == 0 and "prime_position_arm" in asked[0]
