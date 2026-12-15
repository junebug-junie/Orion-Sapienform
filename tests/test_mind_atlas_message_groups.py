"""Message clouds: grouped on read from stored contacts."""

from orion.mind_atlas.message_groups import _names, message_groups


def _sent(src, dst, count):
    return {"rail": "bus_publish", "src": src, "dst": dst, "count": count}


def _hop(src, dst, count):
    return {"rail": "bus_hop", "src": src, "dst": dst, "count": count}


VISION = [
    _sent("vision-host", "orion:vision:frames", 5000),
    _sent("vision-window", "orion:vision:frames", 3000),
    _sent("vision-window", "orion:vision:windows", 900),
    _sent("vision-host", "orion:vision:windows", 700),
    _hop("vision-host", "vision-window", 800),
]
POOL = [
    _sent("gpu-pool", "orion:gpu_pool:lease", 400),
    _sent("durable-runs", "orion:gpu_pool:lease", 300),
    _sent("gpu-pool", "orion:gpu_pool:state", 200),
    _hop("gpu-pool", "durable-runs", 90),
]


def test_traffic_sorts_into_named_clouds_heaviest_first():
    out = message_groups(VISION + POOL)
    assert len(out["clouds"]) == 2
    assert "vision" in out["clouds"][0]["name"]
    assert "gpu pool" in out["clouds"][1]["name"]
    by_id = {c["id"]: c for c in out["concepts"]}
    heavy = [by_id[i] for i in out["clouds"][0]["concepts"]]
    assert {ch for c in heavy for ch in c["channels"]} == {"orion:vision:frames", "orion:vision:windows"}
    assert {o for c in heavy for o in c["organs"]} == {"vision-host", "vision-window"}


def test_every_channel_and_organ_lands_once():
    out = message_groups(VISION + POOL)
    channels = [ch for c in out["concepts"] for ch in c["channels"]]
    organs = [o for c in out["concepts"] for o in c["organs"]]
    assert sorted(channels) == sorted(set(channels)) and len(channels) == 4
    assert sorted(organs) == sorted(set(organs)) and len(organs) == 4
    used = [i for cloud in out["clouds"] for i in cloud["concepts"]]
    assert sorted(used) == sorted(c["id"] for c in out["concepts"])


def test_same_rows_same_groups_in_any_order():
    assert message_groups(VISION + POOL) == message_groups(list(reversed(VISION + POOL)))


def test_a_fixed_record_gives_fixed_ids_names_and_members():
    assert message_groups(VISION + POOL) == {
        "clouds": [
            {"id": "mc:0", "name": "vision · frames", "concepts": ["mg:0"]},
            {"id": "mc:1", "name": "gpu pool · lease", "concepts": ["mg:1"]},
        ],
        "concepts": [
            {"id": "mg:0", "name": "vision · frames", "channels": ["orion:vision:frames", "orion:vision:windows"], "organs": ["vision-host", "vision-window"]},
            {"id": "mg:1", "name": "gpu pool · lease", "channels": ["orion:gpu_pool:lease", "orion:gpu_pool:state"], "organs": ["durable-runs", "gpu-pool"]},
        ],
    }


def test_two_groups_never_share_a_name_while_a_word_can_tell_them_apart():
    mass = {"orion:gpu_pool:actuate:result": 5.0, "orion:gpu_pool:actuate:request": 4.0, "orion:vision:frames": 9.0}
    names = _names({0: ["orion:gpu_pool:actuate:result"], 1: ["orion:gpu_pool:actuate:request"], 2: ["orion:vision:frames"]}, mass)
    assert len(set(names.values())) == 3
    assert "result" in names[0] and "request" in names[1]


def test_only_message_rails_count():
    noise = [{"rail": "model_call", "src": "hub", "dst": "qwen", "count": 9}, _sent("hub", "", 4), _sent("hub", "orion:x", 0)]
    assert message_groups(noise) == {"clouds": [], "concepts": []}
    assert message_groups(VISION + noise) == message_groups(VISION)
