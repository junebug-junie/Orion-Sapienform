"""C8 and C10 (issue #5157): the next step, the six findings and the two checks that join earlier ones."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from orion.exploration import findings
from orion.exploration.findings import Draft, EvidenceNotOpened, Touch, as_finding
from orion.exploration.trail import Opened, StoredLink, Trail
from orion.schemas.exploration import ExplorationFindingV1, ExplorationStepV1
from orion.schemas.scout import ScoutLookV1

NOW = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def opened(ref, *ends, at=NOW, degree=None, **facts):
    return Opened(ref, links=[StoredLink(ref, e, ref) for e in ends], degree=degree or {}, facts={"at": at, **facts})


def trail(*records):
    t = Trail(records[0].ref)
    for r in records:
        t.add(r)
    return t


# --- the next step ------------------------------------------------------------------------------------------------------


def test_the_next_step_is_the_option_with_most_separate_links_and_ties_go_to_the_least_visited():
    t = trail(opened("m:a", "referent:x", "referent:y", "referent:z"))
    assert t.next_step({"referent:x": 2, "referent:y": 1, "referent:z": 1}) == "referent:y"
    t.add(opened("referent:x", "m:far"))
    t.add(opened("referent:y", "m:far", "m:one"))
    assert t.routes("m:far") == 2 and t.routes("m:one") == 1
    assert t.next_step({"m:far": 50}) == "m:far"           # two separate links beat any number of visits
    t.add(opened("m:far"))
    assert t.next_step({}) not in t.opened                 # what this work opened is not an option


def test_routes_that_share_a_link_count_once():
    t = trail(opened("m:a", "referent:x"), opened("referent:x", "m:b", "m:c"), opened("m:b", "m:d"), opened("m:c", "m:d"))
    assert t.routes("m:d") == 1
    # The same join, read from both its ends, is one link.
    two = trail(opened("m:a", "referent:x"), opened("referent:x", "m:a"))
    assert len(two.links) == 2 and two.routes("referent:x") == 1


def test_a_hub_is_neither_an_option_nor_a_way_through():
    t = trail(opened("m:a", "referent:juniper", "referent:x", degree={"referent:juniper": 31, "referent:x": 30}))
    options, hubs = t.options("m:a", {})
    assert [o.ref for o in options] == ["referent:x"] and hubs == 1
    t.add(opened("m:b", "referent:juniper", degree={"referent:juniper": 31}))
    assert t.routes("m:b") == 0 and t.path("m:a", "m:b") == [] and findings.connection(t) is None


def test_the_same_hour_is_an_option_but_not_a_link():
    got = opened("energy_hour:athena:1", "referent:x")
    got.same_time = ["gpu_wait:1"]
    t = trail(got)
    options, _ = t.options(got.ref, {})
    assert [(o.ref, o.links, o.via) for o in options] == [("referent:x", 1, "link"), ("gpu_wait:1", 0, "time")]
    t.add(opened("referent:x"))
    assert t.next_step({}) == "gpu_wait:1"
    assert t.path("energy_hour:athena:1", "gpu_wait:1") == []


def test_a_failed_read_adds_nothing_and_says_so():
    t = trail(opened("m:a", "referent:x"))
    t.add(Opened("referent:x", status="unavailable", reason="timeout"))
    assert "referent:x" not in t.opened
    assert t.next_step({}, skip={"referent:x"}) is None
    with pytest.raises(ValidationError):
        ExplorationStepV1(n=1, at=NOW, ref="a:b", status="unavailable", db_seconds=0)
    with pytest.raises(ValidationError):
        ExplorationStepV1(n=1, at=NOW, ref="a:b", status="unavailable", reason="x", db_seconds=0,
                          options=[{"ref": "c:d", "links": 1, "visits": 0}])


# --- the six kinds ------------------------------------------------------------------------------------------------------


def test_connection_is_a_stored_path_between_two_opened_records():
    t = trail(opened("memory_episode:old", "referent:x", at=NOW - 21 * DAY), opened("referent:x", "chat_turn:new"),
              opened("chat_turn:new"))
    got = findings.connection(t)
    assert got.things == ["chat_turn:new", "referent:x", "memory_episode:old"]
    assert got.detail["days_apart"] == 21 and got.measure == 1 and set(got.evidence) <= set(t.opened)
    direct = trail(opened("memory_episode:old", "chat_turn:new"), opened("chat_turn:new"))
    assert findings.connection(direct) is None             # already stored: nothing is found
    one_talk = trail(opened("memory_episode:a", "chat_turn:t"), opened("chat_turn:t", "memory_episode:b"), opened("memory_episode:b"))
    assert findings.connection(one_talk) is None           # two memories of one talk
    for part, whole in (("project_step", "project:p"), ("orion_want", "want:w"), ("curiosity_run", "organ:curiosity_run")):
        a, b = f"{part}:a", f"{part}:b"
        assert findings.connection(trail(opened(a, whole), opened(whole, a, b), opened(b, whole))) is None
    visit = trail(opened("vision_percept:a", "office_session:v"), opened("office_session:v", "vision_percept:b", "presence_transition:c"),
                  opened("vision_percept:b"), opened("presence_transition:c"))
    assert findings.connection(visit) is None              # two sightings of one visit, or a sighting and who came
    across = trail(opened("vision_percept:a", "office_session:v"), opened("office_session:v", "memory_episode:m"), opened("memory_episode:m"))
    assert findings.connection(across) is not None         # what was seen, and a memory that names the visit
    about = trail(opened("memory_episode:a", "project:p"), opened("project:p", "memory_episode:b"), opened("memory_episode:b"))
    assert findings.connection(about) is not None          # two memories about one project


def test_contradiction_needs_both_records_open():
    later = opened("memory_episode:new", "memory_episode:old", corrects=["memory_episode:old"], corrects_why="update")
    assert findings.contradiction(trail(later)) is None
    got = findings.contradiction(trail(later, opened("memory_episode:old", at=NOW - 3 * DAY)))
    assert got.evidence == ["memory_episode:new", "memory_episode:old"] and got.measure == 3


def test_gap_is_silence_past_the_items_own_usual_pace():
    hour = 3600.0
    item = dict(last_touch=NOW - 10 * DAY, own_gaps=[], kind_gaps=[])
    assert findings.gap(trail(opened("want:a", open_item=item)), NOW) is None      # too little history: no answer
    item.update(kind_gaps=[float(i) * hour for i in range(1, 41)])
    got = findings.gap(trail(opened("want:a", open_item=item)), NOW)
    assert got.detail["usual_from"] == "kind" and got.measure > 6
    item.update(own_gaps=[24 * hour * 12] * 5)                                     # its own pace is slower than its kind's
    assert findings.gap(trail(opened("want:a", open_item=item)), NOW) is None


def test_a_sentinels_changed_look_makes_no_finding_in_shadow():
    look = ScoutLookV1(look_id="l", scout="organ", region_id="organ:reading_turn", upstream="u", forecast_json={},
                       forecast_at=NOW, read_at=NOW, status="changed", surprise_nats=4.0, raw_nats=5.0, reach=1,
                       picked_by="explore", grading_json={"a": 1}, independent=True)
    look = look.model_dump()
    assert findings.deviation(look, shadow=True) is None
    got = findings.deviation(look, shadow=False)
    assert got.measure == 4.0 and got.evidence == ["scout_look:l"] and got.upstream == "u"
    assert findings.deviation({**look, "status": "inconclusive"}, shadow=False) is None


def test_bridge_needs_a_third_thing_and_no_direct_link_and_thin_beats_thick():
    mine, earlier = {"m:1": ["referent:a", "referent:thin", "referent:thick"]}, {"m:2": ["referent:thin", "referent:c"],
                                                                                "m:3": ["referent:thick", "referent:d"]}
    degree = {"referent:thin": 2, "referent:thick": 30}
    got = findings.bridges(["referent:a"], mine, earlier, degree)
    assert [d.detail["ends"][1] for d in got] == ["referent:c", "referent:d"]
    assert got[0].evidence == ["m:1", "m:2"] and got[0].measure > got[1].measure
    joined = {**earlier, "m:4": ["referent:a", "referent:c"], "m:5": ["referent:a", "referent:d"]}
    assert findings.bridges(["referent:a"], mine, joined, degree) == []
    # A hub is never a middle.
    assert findings.bridges(["referent:a"], mine, {"m:3": ["referent:thick", "referent:d"]}, {"referent:thick": 31}) == []


def test_records_fed_by_one_record_have_one_source():
    got = findings.one_source(["a", "b", "c", "d"], [("a", "turn"), ("b", "a"), ("d", "other")])
    assert got["a"] == got["b"] and len({got["a"], got["c"], got["d"]}) == 3


def touches(*rows):
    return [Touch(f"r:{organ}:{i}", organ, NOW - timedelta(hours=h), source or f"s:{organ}:{i}")
            for i, (organ, h, source) in enumerate(rows)]


def test_convergence_needs_independent_organs_more_than_shuffled_time_gives():
    met = touches(("memory", 1, None), ("reading", 2, None), ("dream", 3, None))
    got = findings.convergence("referent:x", met, [t.record for t in met], NOW)
    assert got.measure == 3 and got.detail["shuffled_share"] <= 0.05 and len(got.evidence) == 3
    # Two organs fed by one record count once.
    fed = touches(("memory", 1, "chat_turn:1"), ("reverie", 2, "chat_turn:1"), ("dream", 3, "chat_turn:1"))
    assert findings.convergence("referent:x", fed, [t.record for t in fed], NOW) is None
    # Organs that are always there meet by chance too.
    always = touches(*[(o, h, None) for o in ("memory", "reading") for h in range(1, 24 * 28, 24)])
    assert findings.convergence("referent:x", always, [t.record for t in always], NOW) is None
    # Nothing from a second organ was opened: no evidence, no finding.
    assert findings.convergence("referent:x", met, [met[0].record], NOW) is None


def test_shuffled_time_rarely_converges_by_the_rule():
    """Three organs that touch a thing five times each at random times: the rule may fire in about 1 of 20, not more."""
    rng, fired = random.Random(5), 0
    for _ in range(60):
        ts = touches(*[(o, rng.uniform(0, 24 * 28), None) for o in ("a", "b", "c") for _ in range(5)])
        fired += findings.convergence("referent:x", ts, [t.record for t in ts], NOW) is not None
    assert fired <= 7


# --- evidence -------------------------------------------------------------------------------------------------------------


def store(draft, opened=(), earlier=(), earlier_opened=(), fid="f1"):
    return as_finding(draft, finding_id=fid, chain_id="c", found_at=NOW, opened=opened, earlier=earlier,
                      earlier_opened=earlier_opened, work_id="w")


def test_evidence_the_work_did_not_open_is_refused():
    with pytest.raises(EvidenceNotOpened):
        store(Draft("connection", ["m:a"], ["m:a"], 1), opened=["m:b"], earlier_opened=["m:a"])
    with pytest.raises(EvidenceNotOpened):
        store(Draft("gap", ["m:a"], [], 1), opened=["m:a"])
    with pytest.raises(EvidenceNotOpened):
        store(Draft("bridge", ["m:a"], ["m:z"], 1), opened=["m:b"], earlier_opened=["m:a"])
    assert store(Draft("bridge", ["m:a"], ["m:a", "m:b"], 1), opened=["m:b"], earlier_opened=["m:a"]).kind == "bridge"
    with pytest.raises(ValidationError):
        ExplorationFindingV1(finding_id="f", kind="gap", things=["a"], evidence_refs=["a"], measure=1, measure_json={},
                             chain_id="c", upstream="u", found_at=NOW)


def test_the_same_finding_is_stored_once_and_new_evidence_replaces_it_by_a_new_one():
    first = store(Draft("connection", ["m:a", "referent:x"], ["m:a"], 1), opened=["m:a"])
    assert store(Draft("connection", ["m:a", "referent:x"], ["m:a"], 1), opened=["m:a"], earlier=[first], fid="f2") is None
    second = store(Draft("connection", ["m:a", "referent:x"], ["m:b"], 1), opened=["m:b"], earlier=[first], fid="f2")
    assert second.replaces == "f1" and second.shares_with == []
    other = store(Draft("gap", ["m:a"], ["m:a"], 2), opened=["m:a"], earlier=[first, second], fid="f3")
    assert other.replaces is None and other.shares_with == ["f1", "f2"]
