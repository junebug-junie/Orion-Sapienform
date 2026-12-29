"""Tests for PrimeSelfReadV1, format_prime_self_text, and scripts/analysis/prime_self_holdback.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.prime_self import PrimeSelfReadV1, SELF_HEADER, format_prime_self_text
from scripts.analysis import prime_self_holdback as m


def test_prime_self_read_validation():
    assert PrimeSelfReadV1(offered=True, text="hi").offered is True
    assert PrimeSelfReadV1(offered=True, text=None).text is None  # held_back
    assert PrimeSelfReadV1(offered=False, reason="switch_off").reason == "switch_off"
    with pytest.raises(ValueError):
        PrimeSelfReadV1(offered=False)
    with pytest.raises(ValueError):
        PrimeSelfReadV1(offered=False, reason="switch_off", text="oops")
    with pytest.raises(ValueError):
        PrimeSelfReadV1(offered=True, reason="switch_off")


def test_format_prime_self_text_never_cuts_and_marks_old():
    now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    long_text = "I am Orion. " * 120
    definition = {
        "entry_id": "self-definition:r1",
        "content": long_text,
        "version": 151,
        "evidence_refs": ["e1", "e2"],
        "created_at": now - timedelta(days=45),
    }
    showing = {
        "entry_id": "self-showing:p1",
        "content": "In Prime I pause before acting.",
        "version": 2,
        "evidence_refs": [],
        "created_at": now - timedelta(days=1),
    }
    text, age_days, showing_age_days = format_prime_self_text(definition, showing, now=now)
    assert text is not None
    assert long_text.strip() in text
    assert "old" in text
    assert "How I show up in Prime" in text
    assert "In Prime I pause before acting." in text
    assert age_days == pytest.approx(45.0, abs=0.2)
    assert showing_age_days == pytest.approx(1.0, abs=0.2)


def test_progress_sql_never_touches_blind_table():
    assert "prime_self_arm" not in m.PROGRESS_SQL and "arm" not in m.PROGRESS_SQL


def test_summarize_respects_fixed_horizon_and_shared_window():
    # Below horizon -> KEEP_GOING
    few = [{"arm": "shown", "declined_all": False, "picked": "curiosity::c1", "self_age_days": 1.0}] * 10
    few += [{"arm": "held_back", "declined_all": True, "picked": None, "self_age_days": 1.0}] * 10
    res_few = m.summarize(few, per_group=20)
    assert res_few["status"] == "KEEP_GOING"

    # Under 70/30 split, shown keeps accumulating until held_back reaches per_group (shared calendar window)
    rows = []
    for i in range(50):
        rows.append({"arm": "shown", "declined_all": i < 5, "picked": "curiosity::c1", "self_age_days": 2.0})
        rows.append({"arm": "shown", "declined_all": i < 5, "picked": "want:1", "self_age_days": 2.0})
        rows.append({"arm": "held_back", "declined_all": i < 35, "picked": "curiosity::c1", "self_age_days": 2.0})
    # Add opposing rows past the stopping row; they must not change the result
    extra = [{"arm": "shown", "declined_all": True, "picked": None, "self_age_days": 2.0}] * 50
    res_exact = m.summarize(rows, per_group=50)
    res_with_extra = m.summarize(rows + extra, per_group=50)
    assert res_exact == res_with_extra
    assert res_exact["status"] == "READY"
    assert res_exact["counts"] == {"shown": 100, "held_back": 50}
    assert res_exact["shown"]["chosen_families"] == {"curiosity": 45, "bare": 45}
    assert res_exact["verdict"] == "DIFFERENCE_FOUND"
    assert res_exact["decline_p"] < 0.001


def test_summarize_no_effect_remove_at_live_base_rate_and_default_per_group():
    # Live 44% decline rate under 70/30 split with default PER_GROUP=150 (~350 shown, 150 held_back):
    # NO_EFFECT_REMOVE must be reachable when both arms are identical.
    rows = []
    for i in range(150):
        # 2 or 3 shown per held_back -> 350 shown, 150 held_back
        n_shown = 3 if i < 50 else 2
        for j in range(n_shown):
            idx = i * 3 + j
            fam = "curiosity::c1" if (idx % 2 == 0) else "want::w1"
            rows.append({"arm": "shown", "declined_all": (idx % 25) < 11, "picked": fam, "self_age_days": 1.0})
        fam_h = "curiosity::c1" if (i % 2 == 0) else "want::w1"
        rows.append({"arm": "held_back", "declined_all": (i % 25) < 11, "picked": fam_h, "self_age_days": 1.0})
    res = m.summarize(rows)
    assert res["status"] == "READY"
    assert res["verdict"] == "NO_EFFECT_REMOVE"
    assert max(abs(res["decline_ci_95"][0]), abs(res["decline_ci_95"][1])) <= m.SMALL_GAP


def test_summarize_counts_no_choice_thoughts_per_arm():
    rows = []
    for i in range(50):
        rows.append({"arm": "shown", "declined_all": i < 20, "picked": "c1", "self_age_days": 1.0})
        rows.append({"arm": "held_back", "declined_all": i < 20, "picked": "c1", "self_age_days": 1.0})
    # Insert 25 no-choice thoughts in shown and 5 in held_back inside the window (before the 50th choice)
    no_choices = (
        [{"arm": "shown", "declined_all": None, "picked": None, "self_age_days": 1.0}] * 25
        + [{"arm": "held_back", "declined_all": None, "picked": None, "self_age_days": 1.0}] * 5
    )
    res = m.summarize(no_choices + rows, per_group=50)
    assert res["status"] == "READY"
    assert res["shown"]["thoughts_total"] == 75 and res["shown"]["no_choice"] == 25
    assert res["held_back"]["thoughts_total"] == 55 and res["held_back"]["no_choice"] == 5
    assert res["no_choice_p"] < 0.01


def test_progress_summary_never_mentions_arms_and_flags_stall():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    rows = [
        {"thought_id": "t1", "thought_at": "2026-12-28T00:00:00Z", "declined_all": False},
        {"thought_id": "t2", "thought_at": "2026-12-28T01:00:00Z", "declined_all": None},
    ]
    prog = m.progress_summary(rows, per_group=150, now=now)
    assert prog["offered_thoughts"] == 2
    assert prog["thoughts_with_choice"] == 1
    assert prog["expected_combined"] == 500
    assert prog["ready_hint"] is False
    assert prog["stalled"] is True
    assert prog["hours_since_last_offered"] == pytest.approx(59.0, abs=0.2)


@pytest.mark.parametrize("in_turn, arm_says, ok", [
    (True, "permission denied for table prime_self_arm", True),
    (True, None, False),
    (True, 'relation "prime_self_arm" does not exist', False),
    (False, "permission denied for table prime_self_arm", False),
])
def test_check_login_receipt(monkeypatch, in_turn, arm_says, ok):
    if in_turn:
        monkeypatch.setenv(m.TURN_LOGIN, "postgresql://orion_readonly:pw@host/db")
    else:
        monkeypatch.delenv(m.TURN_LOGIN, raising=False)

    def fake_read(sql):
        assert "prime_self_arm" in sql
        if arm_says:
            raise RuntimeError(arm_says)
        return "0"

    monkeypatch.setattr(m.check_self_now_gate, "_read", fake_read)
    assert (m.check_login() == 0) is ok
