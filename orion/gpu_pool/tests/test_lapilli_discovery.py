"""agent-deep on Lapilli: confirmed through llama.cpp's /props shape, but only when the probe says lapilli."""
from __future__ import annotations

from orion.gpu_pool.config import PoolConfig
from orion.gpu_pool.discovery import Probe, profile_model_file, resolve_roles
from orion.gpu_pool.tests.test_discovery import CFG, NOW, PROFILES, ann, by_role, cards

PROFILE = "tinfield-1-q4kxl-lapilli-2xv100-hecate-eval"
PACK = "Tinfield-1-Q4_K_XL.basalt"


def lapilli_cfg():
    data = CFG.model_dump(mode="json", by_alias=True, exclude={"digest"})
    data["roles"]["agent-deep"]["backend"] = "lapilli"
    return PoolConfig.model_validate(data)


def lapilli_props(file=PACK):
    # the fields Lapilli 255981e's GET /props answers (serve/handler.py _props)
    return {"model_path": f"/models/lapilli/{file}", "total_slots": 1, "model_alias": "tinfield-1-q4kxl",
            "default_generation_settings": {"n_ctx": 262144, "params": {"n_predict": -1}},
            "modalities": {"vision": False, "video": False}, "is_sleeping": False}


def resolve(probe):
    return resolve_roles(lapilli_cfg(), PROFILES, {"agent-deep": ann("agent-deep", PROFILE, 8021)},
                         {"agent-deep": probe}, cards(), NOW)


def test_confirmed_from_props():
    assert profile_model_file(PROFILES[PROFILE]) == PACK
    d, live, _ = resolve(Probe(True, lapilli_props(), backend="lapilli"))
    row = by_role(d)["agent-deep"]
    assert (row.status, row.slots, row.ctx_per_slot, row.vision) == ("confirmed", 1, 262144, False), row.detail
    assert live["agent-deep"].healthy


def test_another_pack_or_another_engine_is_not_confirmed():
    for probe in (Probe(True, lapilli_props("Qwen3.8-FN-UD-Q4_K_XL.basalt"), backend="lapilli"),
                  Probe(True, lapilli_props(), backend="strata")):
        d, live, _ = resolve(probe)
        assert by_role(d)["agent-deep"].status == "mismatch" and not live["agent-deep"].healthy
