"""The Mind view's map (config/mind_view/mind_map.yaml) and its rules (orion/integration/mind_map.py): the repo's own
map is true, each way it can drift fails and names its fix, and a replay never hides a lost step."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.integration import mind_map as mm  # noqa: E402
from scripts import check_integration_seam as seam  # noqa: E402


def _yaml(path):
    return yaml.safe_load((REPO / path).read_text(encoding="utf-8"))


@pytest.fixture()
def repo():
    chans = [c["name"] for c in _yaml("orion/bus/channels.yaml")["channels"]]
    return {"raw": copy.deepcopy(_yaml(mm.MAP)), "organs": copy.deepcopy(_yaml(mm.ORGANS)), "writers": _yaml(mm.WRITERS),
            "producers": seam._producers(_yaml("orion/bus/channels.yaml")), "channels": chans, "services": [p.name for p in (REPO / "services").iterdir() if p.is_dir()], "root": REPO}


def errs(repo):
    return mm.check_map(repo["raw"], repo["organs"], repo["writers"], channels=repo["channels"],
                        services=repo["services"], root=repo["root"], producers=repo["producers"])


def test_the_repo_map_is_true_and_places_every_organ_without_an_exemption(repo):
    assert errs(repo) == []
    placed = [o for p in repo["raw"]["parts"].values() for o in p.get("organs") or []]
    assert sorted(placed) == sorted(repo["organs"]["organs"]) and repo["raw"]["exempt_parts"] == {}


def test_a_new_organ_fails_until_it_is_placed_or_exempt_with_a_reason(repo):
    repo["organs"]["organs"]["smell"] = {"temporal_sources": [], "exempt_emit": "new"}
    assert len(errs(repo)) == 1 and "'smell' is in no part" in errs(repo)[0] and mm.MAP in errs(repo)[0]
    repo["raw"]["exempt_parts"] = {"smell": ""}
    assert len(errs(repo)) == 1
    repo["raw"]["exempt_parts"] = {"smell": "Orion disputes the placement"}
    assert errs(repo) == []


@pytest.mark.parametrize("change, says", [
    (lambda p: p["sleep"].update(organs=["dream"]), "organ 'dream' is in 2 places"),
    (lambda p: p["place"]["kinds"].append("attention_row"), "kind 'attention_row' is in 2 places"),
    (lambda p: p["place"]["kinds"].append("no_such_kind"), "which no organ declares"),
    (lambda p: p["self"]["tables"].update(person_fact={"at": "created_at"}), "table 'person_fact' is in 2 places"),
    (lambda p: p["self"]["tables"].update(no_such_table={"at": "created_at"}), "has no writer"),
    (lambda p: p["self"]["tables"].update(self_concept_history={"at": "now(); drop"}), "needs at: a column name"),
    (lambda p: p["temporal"]["tables"]["temporal_self_arc"].update(label="subject_label"), "has no column 'subject_label'"),
    (lambda p: p["place"].pop("kinds"), "part 'place' has no feed"),
    (lambda p: p["expecting"].update(proposal="docs/nope.md"), "does not exist"),
    (lambda p: p["place"].update(proposal="README.md"), "is a proposal and has a feed"),
    (lambda p: p["sleep"]["channels"].append("orion:attention:schema"), "channel 'orion:attention:schema' is in 2 places"),
    (lambda p: p["sleep"]["channels"].append("orion:no:such"), "is not in orion/bus/channels.yaml"),
    (lambda p: p["sleep"]["services"].append("no-such"), "has no folder under services/"),
    (lambda p: p["sleep"].pop("ask"), "has no ask"),
])
def test_each_way_to_drift_fails(repo, change, says):
    change(repo["raw"]["parts"])
    assert any(says in e for e in errs(repo)), errs(repo)


def test_a_retired_kind_must_be_real_and_dated(repo):
    repo["raw"]["retired_kinds"] = {"no_such_kind": {"last": "2026-11-24", "why": "x"}}
    assert len(errs(repo)) == 2 and "no organ declares" in errs(repo)[0] and "needs last" in errs(repo)[1]


def test_a_join_to_nowhere_fails_and_a_turn_step_is_a_place(repo):
    assert ["prime", "t3", "a head start", "not_built"] in repo["raw"]["joins"]
    repo["raw"]["joins"].append(["prime", "t99", "x", "not_built"])
    assert errs(repo) == [f"join prime -> t99 in {mm.MAP} names 't99', which is no part and no step."]


@pytest.mark.parametrize("join, says", [
    (["replicants", "sleep", "x", "built"], "names no proof"),
    (["replicants", "sleep", "x", "built", "no_such_query"], "names no proof"),
    (["replicants", "sleep", "x", "not_built", "no_such_proof"], "does not say built"),
    (["replicants", "sleep", "x", "maybe"], "must be [from, to"),
])
def test_a_join_is_built_only_with_a_query_that_can_find_its_row(repo, join, says):
    repo["raw"]["joins"].append(join)
    assert len(errs(repo)) == 1 and says in errs(repo)[0]


def test_what_orion_disputed_is_not_drawn_as_built(repo):
    """Review of PR #5931: sleep's service writes no person, self or habit row. The arrow to acting stays, on parent_act_id."""
    state = {(j[0], j[1]): j[3:] for j in repo["raw"]["joins"]}
    assert state[("sleep", "people")] == state[("sleep", "habits")] == ["not_built"] and state[("sleep", "self")] == ["unproven"]
    assert state[("prime", "acting")] == ["built", "act_with_prime_parent"]
    assert "parent_act_id" in mm.PROOFS["act_with_prime_parent"][2]


def test_every_table_the_view_reads_is_one_hub_may_read(repo):
    """Found live 2026-12-25: orion_hub had no SELECT on three understanding tables, so every page load would have failed. The dev
    server hid it, because it logs in as the superuser."""
    assert {"understanding_claim", "temporal_self_event", "chat_history_log", "temporal_self_arc"} <= mm.tables_read(mm.load_map(REPO))
    writers = copy.deepcopy(repo["writers"])
    writers["services"]["orion-hub"]["reads"].remove("public.understanding_claim")
    repo["writers"] = writers
    assert len(errs(repo)) == 1 and "public.understanding_claim to orion-hub's reads" in errs(repo)[0]


def test_feeds_are_derived_and_a_taken_kind_leaves_its_organ():
    m = mm.load_map(REPO)
    of = {f.key: f for f in m.feeds}
    assert len(of) == len(m.feeds)
    assert of["attention_row"].part == "thought" and of["metacog_observation"].part == "organs"
    assert of["reverie_chain"].retired == "2026-11-24" and of["reverie_question"].retired is None
    # Understanding stores each picture in its table, and Temporal Self hears of it by an event of the same name: one light, not two.
    assert of["understanding_version"].table == "understanding_version" and of["understanding_version"].kind is None
    assert "understanding_version" in yaml.safe_load((REPO / mm.ORGANS).read_text())["organs"]["understanding"]["temporal_sources"]
    assert of["orion_biometrics_cluster"].writer == "sql-writer" and of["prediction_weather_hourly"].at == "fetched_at"


# --------------------------------------------------------------------------- status

USUAL = dict(now=10_000.0, last=9_500.0, rows_28d=500, gap_p99=300.0, delay_p99=360.0, writer_last=9_990.0, writer_known=True)


def test_a_busy_feed_whose_rows_arrive_six_minutes_late_is_running():
    assert mm.feed_status(**USUAL) == mm.RUNNING  # 500 s old: over the gap alone, inside gap + delay
    assert mm.feed_status(**{**USUAL, "delay_p99": 0.0}) == mm.QUIET


@pytest.mark.parametrize("change, status", [
    (dict(last=9_000.0), mm.QUIET),
    (dict(last=9_000.0, writer_last=6_000.0), mm.WRITER_UNSEEN),
    (dict(last=9_000.0, writer_last=None), mm.WRITER_UNSEEN),
    (dict(last=9_000.0, writer_last=None, writer_known=False), mm.NOT_KNOWN),
    (dict(rows_28d=29), mm.RARE),
    (dict(delay_p99=90_000.0), mm.RARE),
    (dict(last=None), mm.NEVER),
    (dict(now=100_000.0, last=10_000.0, gap_p99=600_000.0, writer_last=99_990.0), mm.RARE),  # 25 h old, usual within a week: not "running"
    (dict(now=100_000.0, last=50_000.0, gap_p99=600_000.0), mm.RUNNING),
    (dict(now=900_000.0, last=10_000.0, gap_p99=600_000.0, writer_last=899_990.0), mm.QUIET),
    (dict(last=None, retired=True), mm.RETIRED),
])
def test_status(change, status):
    assert mm.feed_status(**{**USUAL, **change}) == status


# --------------------------------------------------------------------------- replay


@pytest.mark.parametrize("channel, service, where", [
    ("orion:mind:llm:reply:0a1b", "llm-gateway", ("turn", "t3")),  # the channel decides before the door
    ("orion:harness:run:request:agent", "orion-hub", ("turn", "t5")),  # a longer name falls back to its family
    ("orion:harness:run:step", "orion-harness-governor", ("turn", "t6")),
    ("orion:grammar:event", "orion-harness-governor", ("turn", "t6")),  # a shared channel asks the service
    ("orion:grammar:event", "hub", ("shared", None)),
    ("orion:llm:call:usage", "llm-gateway", ("outside", None)),
    ("orion:harness:run:x", "http:anthropic", ("outside", None)),
    ("orion:harness:run:x", "operator:claude", ("outside", None)),
    ("orion:vision:x", "vision-retina-office", ("sensors", None)),
    ("orion:harness:runner", "who", ("unmapped", None)),  # not a ":" boundary
])
def test_a_step_is_placed_by_channel_then_service(channel, service, where):
    assert mm.place(mm.load_map(REPO), channel, service) == where


def _step(ms, channel, organ="hub"):
    return {"offset_ms": ms, "channel": channel, "organ": organ}


def test_a_pause_is_not_a_cut_and_every_step_is_counted():
    first = {"start": 100.0, "end": 104.0, "truncated": True, "step_count": 5, "steps": [
        _step(0, "orion:thought:request"), _step(1000, "orion:thought:request"), _step(2000, "orion:cockpit:hop"),
        _step(4000, "orion:who:knows", "stranger")]}
    second = {"start": 400.0, "end": 401.0, "truncated": False, "step_count": 1, "steps": [_step(500, "orion:harness:verdict:artifact")]}
    out = mm.shape_replay(mm.load_map(REPO), [first, second])
    assert [b.get("hole") or b["target"] for b in out["beats"]] == ["t3", "cut", "t3", "pause", "t8"]
    first_step, cut, t3, pause, t8 = out["beats"]  # the recorder keeps the first step, so the hole is after it
    assert (cut["missing"], cut["stored"], first_step["n"] + t3["n"], pause["seconds"], t8["t"]) == (1, 4, 2, 296.0, 300.5)
    assert pause["restart"] is False
    assert out["counts"] == {"stored": 5, "missing": 1, "placed": 3, "shared": 1, "outside": 0, "unmapped": 1}
    assert out["unmapped"] == [{"what": "stranger on orion:who:knows", "n": 1}]


def test_a_pause_after_a_recorder_restart_says_so():
    seg = {"truncated": False, "step_count": 1, "steps": [_step(0, "orion:thought:request")]}
    out = mm.shape_replay(mm.load_map(REPO), [{**seg, "start": 0.0, "end": 1.0, "closed_by": "shutdown"},
                                             {**seg, "start": 25.0, "end": 26.0, "closed_by": "idle"},
                                             {**seg, "start": 400.0, "end": 401.0, "closed_by": "idle"}])
    assert [b["restart"] for b in out["beats"] if b.get("hole")] == [True, False]


def test_two_ids_of_one_exchange_are_played_in_one_order_of_time():
    """A chat turn and the run that answered it overlap: the turn asks, the run works, the turn stores."""
    turn = [{"start": 0.0, "end": 2.0, "step_count": 2, "steps": [_step(0, "orion:thought:request"), _step(2000, "orion:thought:request")]},
            {"start": 90.0, "end": 95.0, "step_count": 1, "closed_by": "shutdown", "steps": [_step(5000, "orion:harness:verdict:artifact")]}]
    run = {"start": 1.0, "end": 91.0, "step_count": 2, "steps": [_step(0, "orion:harness:run:step"), _step(90000, "orion:harness:run:result")]}
    later = {"start": 400.0, "end": 401.0, "step_count": 1, "steps": [_step(0, "orion:thought:request")]}
    out = mm.shape_replay(mm.load_map(REPO), [*turn, run, later])
    assert [(b.get("hole") or b["target"], b["t"]) for b in out["beats"]] == [
        ("t3", 0.0), ("t6", 1.0), ("t3", 2.0), ("t10", 91.0), ("t8", 95.0), ("pause", 95.0), ("t3", 400.0)]
    assert out["beats"][5]["seconds"] == 305.0 and out["beats"][5]["restart"] is True
    assert (out["began"], out["ended"], out["counts"]["stored"]) == (0.0, 401.0, 6)


def test_a_cut_in_a_run_stands_before_what_the_turn_did_meanwhile():
    """Seen live 2026-12-25 on all four capped turns: the red band was drawn after the reply had been stored."""
    run = {"start": 0.0, "end": 90.0, "truncated": True, "step_count": 50, "steps": [_step(0, "orion:harness:run:step"), _step(1000, "orion:harness:run:step"),
                                                                                    _step(90000, "orion:harness:run:result")]}
    tail = {"start": 80.0, "end": 95.0, "step_count": 1, "steps": [_step(0, "orion:harness:verdict:artifact")]}
    out = mm.shape_replay(mm.load_map(REPO), [run, tail], max_steps=3)
    assert [(b.get("hole") or b["target"], b["t"]) for b in out["beats"]] == [("t6", 0.0), ("cut", 1.0), ("t8", 80.0), ("t10", 90.0)]


def test_a_path_over_the_cap_is_cut_just_before_its_last_step():
    steps = [_step(i, "orion:harness:run:step") for i in range(3)] + [_step(9000, "orion:harness:run:result")]
    out = mm.shape_replay(mm.load_map(REPO), [{"start": 0.0, "end": 9.0, "truncated": True, "step_count": 50, "steps": steps}], max_steps=4)
    assert [b.get("hole") or b["target"] for b in out["beats"]] == ["t6", "cut", "t10"]
    assert out["beats"][1]["missing"] == 46


def test_a_service_that_may_publish_has_a_place_on_the_map(repo):
    """Orion's third review of PR #5931: the map was checked against the repo, and never the repo against the map."""
    del repo["raw"]["shared"]["services"]["whisper-tts"]
    assert ["whisper-tts" in e and "orion:tts:result" in e for e in errs(repo)] == [True]
    repo["producers"]["a-script"] = ["orion:new:thing"]  # no folder under services/: a script, not a service
    assert len(errs(repo)) == 1


def test_one_proof_belongs_to_one_join(repo):
    """Orion's second review of PR #5931: a proof that fits any join lets any join say built."""
    repo["raw"]["joins"].append(["replicants", "sleep", "x", "built", "reply_is_act"])
    assert any("proof 'reply_is_act' is in 2 places" in e for e in errs(repo))


def test_a_proof_reads_named_fields_and_counts_against_all_rows():
    for name, (things, does, sql) in mm.PROOFS.items():
        assert things and does and "AS total" in sql and " AS n" in sql and "AS last" in sql, name
        assert "payload_json::text" not in sql and "LIKE" not in sql, name
    # A turn that raised a thought always has some attention row. Only the picked thought's own id shows that this one was picked.
    assert "w.attended_id = s.loop_id" in mm.PROOFS["raised_thought_was_picked"][2]
    assert mm.proof_tables("raised_thought_was_picked") == ["attention_salience_trace", "substrate_attention_schema", "temporal_self_event"]


def test_the_census_counts_a_service_that_speaks_once():
    got = mm.census(mm.load_map(), [{"organ": "orion-hub", "channel": "orion:chat:history", "n": 900, "first": 1.0},
                                    {"organ": "stranger", "channel": "orion:new:thing", "n": 1, "first": 5.0}])
    assert got["counts"]["stored"] == 901 and got["counts"]["placed"] == 900 and got["services"] == 2
    said = [{"organ": o, "channel": "orion:x", "n": 1, "first": 1.0} for o in ("recall", "orion-recall", "orion-mesh-guardian:gpu-watch", "operator:claude", "http:anthropic")]
    assert mm.census(mm.load_map(), said)["services"] == 2  # recall under two names, mesh-guardian; an operator and a model door are no services
    assert got["unmapped"] == [{"what": "stranger on orion:new:thing", "n": 1, "first": 5.0}]


def test_a_program_name_after_a_colon_is_still_its_service():
    assert mm.place(mm.load_map(), "orion:gpu_pool:actuate:request", "orion-mesh-guardian:gpu-watch")[0] == mm.SHARED


def test_every_join_of_pursuing_names_a_stored_row_as_its_proof(repo):
    """docs/superpowers/specs/2026-12-25-orion-pursuit-design.md."""
    state = {(j[0], j[1]): j[3:] for j in repo["raw"]["joins"] if "pursuing" in j[:2]}
    assert state == {("t6", "pursuing"): ["built", "pursuit_opened_in_stored_turn"], ("pursuing", "now"): ["built", "pursuit_moment_reached_now"],
                     ("prime", "pursuing"): ["built", "pursuit_stopped_by_prime"], ("pursuing", "acting"): ["built", "pursuit_turn_is_act"],
                     ("acting", "pursuing"): ["built", "pursuit_step_names_act"]}
    assert "proposal" not in repo["raw"]["parts"]["pursuing"]
    # A turn's end is left out of the now on purpose. Counted, it would read as a row that got lost.
    assert "m.verdict <> 'turn_ended' OR m.self_started" in mm.PROOFS["pursuit_moment_reached_now"][2]
