"""The Lapilli challenger's files agree with each other and with the pool profile. No GPU, no Docker."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SERVICE = Path(__file__).resolve().parents[1]
ROOT = SERVICE.parents[1]
PROFILE = "tinfield-1-q4kxl-lapilli-2xv100-hecate-eval"


def load_build_pack():
    spec = importlib.util.spec_from_file_location("lapilli_build_pack", SERVICE / "scripts/build_pack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build_pack(tmp_path, monkeypatch):
    module = load_build_pack()
    monkeypatch.setattr(module, "BUILD", tmp_path)
    monkeypatch.setattr(module, "MODELS", tmp_path)
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    return module


def config(name):
    return json.loads((SERVICE / "config" / name).read_text())


def compose():
    return yaml.safe_load((SERVICE / "docker-compose.hecate.yml").read_text())["services"]


def test_config_profile_compose_and_scripts_name_the_same_pack_and_window():
    [model] = config("hecate-2x.json")["models"]
    profile = yaml.safe_load((ROOT / "config/llm_profiles.yaml").read_text())["profiles"][PROFILE]
    pack = Path(model["model"])
    assert profile["backend"] == "lapilli" and profile["lapilli"]["model_file"] == pack.name
    assert profile["model_id"] == model["alias"]
    assert profile["lapilli"]["ctx_size"] == profile["gpu"]["max_model_len"] == model["max-context"] == 262144
    assert profile["gpu"]["max_concurrent_requests"] == model["max-running"] == 1
    assert [str(i) for i in profile["gpu"]["device_ids"]] == model["gpu"].split(",")

    engine, announcer = compose()["hecate-lapilli"], compose()["hecate-lapilli-announce"]
    [mount] = [v for v in engine["volumes"] if isinstance(v, dict)]
    assert mount["target"] == str(pack.parent) and mount["read_only"] is True
    assert announcer["environment"]["LLM_PROFILE_NAME"] == PROFILE
    assert announcer["environment"]["LLM_REQUIRE_BACKEND"] == "lapilli"

    built = load_build_pack()
    assert built.PACK == pack.name
    wrapper = (SERVICE / "scripts/hecate-lapilli.sh").read_text()
    assert f"{mount['source']}/{built.PACK}" in wrapper and str(built.PACK_SIZE) in wrapper


def test_run_a_differs_from_the_baseline_only_by_peer_exclusive():
    run_a = config("hecate-2x-peer-exclusive.json")
    assert run_a["models"][0].pop("peer-exclusive") is True
    assert run_a == config("hecate-2x.json")


def test_engine_is_reachable_only_through_the_lane_door():
    assert compose()["hecate-lapilli"]["ports"] == ["127.0.0.1:18021:8080"]


def test_every_agent_deep_engine_refuses_to_start_beside_the_others():
    engines = {
        "orion-hecate-vllm-host": ROOT / "services/orion-vllm-host/scripts/hecate-deep.sh",
        "orion-hecate-strata-deep-eval": ROOT / "services/orion-llamacpp-host/scripts/hecate-strata-eval.sh",
        "orion-hecate-lapilli": SERVICE / "scripts/hecate-lapilli.sh",
    }
    assert compose()["hecate-lapilli"]["container_name"] in engines
    for own, script in engines.items():
        for other in engines.keys() - {own}:
            assert other in script.read_text(), f"{script.name} does not check {other}"


# ── build_pack.py ───────────────────────────────────────────────────────────────────────────

BODY = bytes(range(256)) * 40


class Response:
    def __init__(self, body, status):
        self.body, self.status = body, status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _n):
        body, self.body = self.body, b""
        return body


def source(digest=None):
    return (("org/repo", "rev"), "part.gguf", len(BODY), digest or hashlib.sha256(BODY).hexdigest())


def test_fetch_resumes_a_dropped_download_and_verifies_it(build_pack, monkeypatch, tmp_path):
    offsets = []

    def urlopen(request, timeout):
        start = int(request.get_header("Range")[len("bytes="):-1])
        offsets.append(start)
        end = 1000 if start == 0 else len(BODY)  # the first connection drops after 1000 bytes
        return Response(BODY[start:end], 206)

    monkeypatch.setattr(build_pack.urllib.request, "urlopen", urlopen)
    build_pack.fetch_one(source())
    assert offsets == [0, 1000]
    assert (tmp_path / "part.gguf").read_bytes() == BODY and not (tmp_path / "part.gguf.part").exists()


def test_a_server_that_ignores_the_range_does_not_corrupt_the_file(build_pack, monkeypatch, tmp_path):
    (tmp_path / "part.gguf.part").write_bytes(BODY[:1000])
    monkeypatch.setattr(build_pack.urllib.request, "urlopen", lambda request, timeout: Response(BODY, 200))
    build_pack.fetch_one(source())
    assert (tmp_path / "part.gguf").read_bytes() == BODY


def test_a_wrong_hash_is_refused_and_never_gets_the_final_name(build_pack, monkeypatch, tmp_path):
    monkeypatch.setattr(build_pack.urllib.request, "urlopen", lambda request, timeout: Response(BODY, 206))
    with pytest.raises(ValueError, match="sha256"):
        build_pack.fetch_one(source(digest="0" * 64))
    assert not (tmp_path / "part.gguf").exists()


def test_convert_names_the_pack_only_after_it_verifies(build_pack, monkeypatch, tmp_path):
    made = b"a pack"

    def run(command, check):
        if "--out" in command:
            Path(command[command.index("--out") + 1]).write_bytes(made)

    monkeypatch.setattr(build_pack.subprocess, "run", run)
    with pytest.raises(ValueError, match="bytes, expected"):
        build_pack.convert()
    assert not (tmp_path / build_pack.PACK).exists()

    monkeypatch.setattr(build_pack, "PACK_SIZE", len(made))
    monkeypatch.setattr(build_pack, "PACK_SHA256", hashlib.sha256(made).hexdigest())
    build_pack.convert()
    assert (tmp_path / build_pack.PACK).read_bytes() == made
