"""Layer 2 live features (Patch 4): kept features only, channel rule, null, outage handling."""
from __future__ import annotations

import numpy as np

from orion.substrate import whole_body_structure_live as live

SPAN = 7 * 288


def _body(rng, n=6, rows=SPAN, coupled=True):
    shared = rng.standard_normal(rows)
    x = rng.standard_normal((rows, n))
    if coupled:
        x = x + 1.5 * shared[:, None]
    return x


def test_coupled_body_beats_null_and_independent_body_does_not():
    rng = np.random.default_rng(1)
    names = [f"body:c{i}" for i in range(6)]
    on, why = live.body_coupling(_body(rng), names, rng=np.random.default_rng(2))
    assert why is None and on is not None
    z, p = on.z_and_p_real()
    assert p == 1.0 and z is not None and z > 5
    off, _ = live.body_coupling(_body(rng, coupled=False), names, rng=np.random.default_rng(2))
    z_off, _ = off.z_and_p_real()
    assert abs(z_off) < 3  # independent channels read near chance


def test_coupling_that_lives_only_in_the_window_is_found_and_old_coupling_is_not():
    """The observed value is the last 24 h, the null draws from the whole span."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((SPAN, 5))
    shared = rng.standard_normal(SPAN)
    late = x.copy()
    late[-288:] += 2.0 * shared[-288:, None]
    early = x.copy()
    early[:288] += 2.0 * shared[:288, None]
    names = [f"body:c{i}" for i in range(5)]
    r_late, _ = live.body_coupling(late, names, rng=np.random.default_rng(4))
    r_early, _ = live.body_coupling(early, names, rng=np.random.default_rng(4))
    assert r_late.z_and_p_real()[1] == 1.0
    assert r_early.observed < r_late.observed


def test_body_block_uses_only_body_pressures_not_bus_biometrics():
    rng = np.random.default_rng(5)
    x = np.concatenate([_body(rng, n=4), rng.standard_normal((SPAN, 3))], axis=1)
    names = [f"body:c{i}" for i in range(4)] + ["bus:orion:biometrics:summary", "bus:x", "mind:turns"]
    r, _ = live.body_coupling(x, names, rng=np.random.default_rng(6))
    assert r.channels == 4 and r.channels_by_group == {"body": 4}


def test_outage_in_the_last_day_drops_the_channel_instead_of_reading_decoupled():
    rng = np.random.default_rng(7)
    x = _body(rng, n=5)
    x[-160:, 0] = np.nan  # 13 h of the last 24 h missing: under the 75% window rule
    names = [f"body:c{i}" for i in range(5)]
    r, _ = live.body_coupling(x, names, rng=np.random.default_rng(8))
    assert r.channels == 4
    y = _body(rng, n=5)
    y[-40:, 0] = np.nan  # 3 h missing: a routine gap keeps the channel
    r2, _ = live.body_coupling(y, names, rng=np.random.default_rng(8))
    assert r2.channels == 5


def test_too_few_body_channels_returns_a_reason_not_a_number():
    rng = np.random.default_rng(9)
    r, why = live.body_coupling(rng.standard_normal((SPAN, 2)), ["body:a", "bus:b"], rng=rng)
    assert r is None and "fewer than 2 body channels" in why


def test_body_mind_coupling_reads_cross_group_links():
    rng = np.random.default_rng(10)
    body = rng.standard_normal((SPAN, 3))
    mind = rng.standard_normal((SPAN, 3)) + 1.2 * body[:, :1]
    res = np.concatenate([body, mind], axis=1)
    raw = np.abs(res) + 1.0  # counts that are always nonzero pass the activity rule
    names = ["body:a", "body:b", "body:c", "mind:x", "mind:y", "bus:z"]
    group = {"body:a": "body", "body:b": "body", "body:c": "body", "mind:x": "mind", "mind:y": "mind", "bus:z": "mind"}
    r, why = live.body_mind_coupling(raw, res, names, group, rng=np.random.default_rng(11))
    assert why is None
    assert r.channels_by_group == {"body": 3, "mind": 3, "world": 0}
    assert r.z_and_p_real()[1] == 1.0
    indep = np.concatenate([body, rng.standard_normal((SPAN, 3))], axis=1)
    r0, _ = live.body_mind_coupling(raw, indep, names, group, rng=np.random.default_rng(11))
    assert r0.observed < r.observed


def test_body_mind_needs_both_groups():
    rng = np.random.default_rng(12)
    res = rng.standard_normal((SPAN, 3))
    raw = np.ones_like(res)
    names = ["body:a", "body:b", "mind:x"]
    group = {"body:a": "body", "body:b": "body", "mind:x": "mind"}
    raw[:, 2] = 0  # mind count never active -> fails the activity rule
    r, why = live.body_mind_coupling(raw, res, names, group, rng=rng)
    assert r is None and "needs both groups" in why


def test_activity_rule_matches_the_replay():
    assert live.is_active(np.zeros(10), "body:cpu")  # levels pass
    assert live.is_active(np.zeros(10), "world:cooling_watts")
    assert not live.is_active(np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1.0]), "mind:turns")
    assert live.is_active(np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1.0]), "mind:turns")


def test_which_channels_enter_body_mind_and_set_changes_show_in_the_hash():
    """Orion's round 3: pin which channels enter, and make a membership change visible."""
    rng = np.random.default_rng(11)
    shared = rng.standard_normal(SPAN)
    body = rng.standard_normal((SPAN, 3)) + shared[:, None]
    bus = rng.standard_normal((SPAN, 2)) + 0.8 * shared[:, None]
    turns_raw = (rng.random(SPAN) > 0.2).astype(float)  # zero in ~20% of buckets, like live turns
    turns_res = rng.standard_normal(SPAN)
    names = ["body:c0", "body:c1", "body:c2", "bus:orion:a", "bus:orion:b", "mind:turns"]
    group = {n: ("body" if n.startswith("body:") else "mind") for n in names}
    res = np.column_stack([body, bus, turns_res])
    raw = res.copy()
    raw[:, 5] = turns_raw
    sparse, _ = live.body_mind_coupling(raw, res, names, group, rng=np.random.default_rng(12))
    assert sparse.channels_by_group == {"body": 3, "mind": 2, "world": 0}  # turns stays out
    raw[:, 5] = 1.0  # turns nonzero everywhere -> active -> enters
    dense, _ = live.body_mind_coupling(raw, res, names, group, rng=np.random.default_rng(12))
    assert dense.channels_by_group["mind"] == 3
    assert sparse.channel_set_hash and dense.channel_set_hash
    assert sparse.channel_set_hash != dense.channel_set_hash
    assert live.channel_set_hash(["b", "a"]) == live.channel_set_hash(["a", "b"])


def test_body_mind_names_its_strongest_pairs():
    """Issue #4869: the number says how tied, the pairs say what drove it."""
    rng = np.random.default_rng(20)
    body = rng.standard_normal((SPAN, 4))
    mind = rng.standard_normal((SPAN, 4))
    mind[-288:, 1] -= 2.0 * body[-288:, 2]  # a negative tie that lives only in the scored day
    copy = mind[:, 1] + 1e-4 * rng.standard_normal(SPAN)
    res = np.column_stack([body, mind, copy])
    names = [f"body:{i}" for i in range(4)] + ["bus:a", "bus:orion:effect:*", "bus:c", "bus:d", "bus:copy"]
    group = {n: ("body" if n.startswith("body:") else "mind") for n in names}
    r, _ = live.body_mind_coupling(np.abs(res) + 1, res, names, group, rng=np.random.default_rng(21))
    assert len(r.top_pairs) == live.TOP_PAIRS  # 4 x 4 pairs, cut to 10
    top = r.top_pairs[0]
    assert (top.body, top.mind) == ("body:2", "bus:orion:effect:*(+1 copies)")
    assert top.r < -0.7
    assert top.mind_members == ("bus:orion:effect:*", "bus:copy") and top.wildcard
    assert not any(p.wildcard for p in r.top_pairs if "effect" not in p.mind)
    assert [abs(p.r) for p in r.top_pairs] == sorted((abs(p.r) for p in r.top_pairs), reverse=True)


def test_a_new_member_of_a_pooled_channel_reads_as_surprise_for_14_days_then_fades():
    """`orion:signals:*` counts every signal channel as one. When a member joins, the level steps up
    and the 14-day profile calls that surprise until the profile is made of the new level. This pins
    the known limit that the pair's `wildcard` flag warns about."""
    from orion.substrate.whole_body_structure import BUCKETS_PER_DAY, PROFILE_DAYS, tod_residuals

    days, joined = 40, 20
    idx = np.arange(days * BUCKETS_PER_DAY)
    count = np.where(idx // BUCKETS_PER_DAY < joined, 10.0, 30.0)
    res = tod_residuals(np.log1p(count)[:, None], idx)[:, 0].reshape(days, -1).mean(axis=1)
    step = np.log1p(30) - np.log1p(10)
    assert abs(res[joined - 1]) < 1e-9
    assert np.isclose(res[joined], step)
    assert np.isclose(res[joined + PROFILE_DAYS // 2], step / 2)
    assert abs(res[joined + PROFILE_DAYS]) < 1e-9


def test_a_channel_both_sides_send_is_left_out_of_body_mind_coupling():
    """Issue #5650: orion-equilibrium-service sends half of orion:spark:signal (filed as body) and all
    of orion:equilibrium:snapshot (mind), so one clock read as body and mind moving together."""
    rng = np.random.default_rng(21)
    clock = rng.standard_normal(SPAN)
    x = rng.standard_normal((SPAN, 6))
    names = ["body:a", "body:b", "bus:orion:spark:signal", "bus:orion:equilibrium:snapshot", "mind:c", "mind:d"]
    x[:, 2] = clock + 0.4 * x[:, 2]
    x[:, 3] = clock + 0.4 * x[:, 3]
    group = dict(zip(names, ["body", "body", "body", "mind", "mind", "mind"]))
    kw = dict(rng=np.random.default_rng(22))
    r, why = live.body_mind_coupling(x + 10, x, names, group, **kw)
    assert why is None
    assert r.channels_by_group == {"body": 2, "mind": 3, "world": 0}
    assert all("spark:signal" not in m for p in r.top_pairs for m in p.body_members)
    assert abs(r.z_and_p_real()[0]) < 3
    # The same data under another name is read as strong coupling: the exclusion is what removes it.
    other = ["bus:orion:other" if n == "bus:orion:spark:signal" else n for n in names]
    kept, _ = live.body_mind_coupling(x + 10, x, other, dict(zip(other, group.values())), rng=np.random.default_rng(22))
    assert kept.z_and_p_real()[0] > 5


def test_the_pooled_signals_channel_is_left_out_of_body_mind_coupling():
    """Issue #5674: it copies camera, body and mind messages into one count that was filed as mind."""
    rng = np.random.default_rng(23)
    x = rng.standard_normal((SPAN, 4))
    x[:, 2] = x[:, 0] + 0.4 * x[:, 2]
    names = ["body:a", "body:b", "bus:orion:signals:*", "mind:c"]
    group = dict(zip(names, ["body", "body", "mind", "mind"]))
    r, why = live.body_mind_coupling(x + 10, x, names, group, rng=np.random.default_rng(24))
    assert why is None and r.channels_by_group == {"body": 2, "mind": 1, "world": 0}
    other = ["bus:orion:other" if n == "bus:orion:signals:*" else n for n in names]
    kept, _ = live.body_mind_coupling(x + 10, x, other, dict(zip(other, group.values())), rng=np.random.default_rng(24))
    assert kept.z_and_p_real()[0] > 5 > r.z_and_p_real()[0]
