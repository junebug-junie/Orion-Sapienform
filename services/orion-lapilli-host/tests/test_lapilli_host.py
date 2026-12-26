"""The Lapilli challenger's files agree with each other and with the pool profile. No GPU, no Docker."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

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
    # Started without a word, it is a test engine: only LAPILLI_PROFILE makes it the lane's model.
    assert announcer["environment"]["LLM_PROFILE_NAME"] == f"${{LAPILLI_PROFILE:-{PROFILE}}}"
    profiles = yaml.safe_load((ROOT / "config/llm_profiles.yaml").read_text())["profiles"]
    lane = profiles[PROFILE.removesuffix("-eval")]
    assert "serves_role" not in profile and lane["serves_role"] == announcer["environment"]["LLM_ROLE"]
    words = {"display_name", "notes", "serves_role"}
    assert {k: v for k, v in lane.items() if k not in words} == {k: v for k, v in profile.items() if k not in words}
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


# ── the start scripts, run for real against a stub docker and a stub deploy wrapper ─────────

VLLM, STRATA, LAPILLI = "orion-hecate-vllm-host", "orion-hecate-strata-deep-eval", "orion-hecate-lapilli"
WRAPPERS = {
    VLLM: "services/orion-vllm-host/scripts/hecate-deep.sh",
    STRATA: "services/orion-llamacpp-host/scripts/hecate-strata-eval.sh",
    LAPILLI: "services/orion-lapilli-host/scripts/hecate-lapilli.sh",
}
# Like scripts/safe_docker_build.sh, the stub refuses a service that has no .env.
SAFE_BUILD = """#!/bin/sh
[ -s "services/$1/.env" ] || { echo "REFUSING to deploy $1: no .env" >&2; exit 1; }
echo "$@" >> calls
"""
DOCKER = """#!/bin/sh
for last; do :; done
[ "$last" = "$RUNNING" ] && echo true || echo false
"""


@pytest.fixture
def run_wrapper(tmp_path):
    for wrapper in WRAPPERS.values():
        (tmp_path / wrapper).parent.mkdir(parents=True)
        shutil.copy(ROOT / wrapper, tmp_path / wrapper)
    shutil.copy(SERVICE / ".env_example", tmp_path / "services/orion-lapilli-host/.env_example")
    shutil.copytree(SERVICE / "config", tmp_path / "services/orion-lapilli-host/config")
    (tmp_path / "services/orion-lane-door").mkdir()
    shutil.copy(ROOT / "services/orion-lane-door/.env_example", tmp_path / "services/orion-lane-door/.env_example")
    for service in ("orion-lane-door", "orion-vllm-host", "orion-llamacpp-host"):
        (tmp_path / f"services/{service}/.env").write_text("PROJECT=orion\n")
    stubs = {"scripts/safe_docker_build.sh": SAFE_BUILD, "bin/docker": DOCKER,
             "bin/hostname": "#!/bin/sh\necho hecate\n", "bin/stat": "#!/bin/sh\necho 115250943691\n"}
    for name, body in stubs.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(body)
        (tmp_path / name).chmod(0o755)

    def run(own, *args, running="", **env):
        (tmp_path / "calls").unlink(missing_ok=True)
        done = subprocess.run(["bash", str(tmp_path / WRAPPERS[own]), *args], capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "RUNNING": running, **env})
        calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
        return done, calls
    return run


def test_up_starts_the_door_then_the_engine_on_a_fresh_checkout(run_wrapper):
    done, calls = run_wrapper(LAPILLI, "up", "-d", "--no-build")
    assert done.returncode == 0, done.stderr
    assert [c.split()[0] for c in calls] == ["orion-lane-door", "orion-lapilli-host"]
    assert calls[1] == "orion-lapilli-host --compose-file docker-compose.hecate.yml up -d --no-build"


def test_up_refuses_a_config_that_does_not_exist(run_wrapper):
    done, calls = run_wrapper(LAPILLI, "up", "-d", LAPILLI_CONFIG="typo.json")
    assert done.returncode == 1 and "No such config" in done.stderr and calls == []


@pytest.mark.parametrize("where", [".env", "services/orion-lapilli-host/.env"])
@pytest.mark.parametrize("key", ["LAPILLI_PROFILE", "LAPILLI_CONFIG"])
def test_up_refuses_a_leftover_switch_in_an_env_file(run_wrapper, tmp_path, where, key):
    (tmp_path / where).write_text(f"PROJECT=orion\n{key}=old\n")
    done, calls = run_wrapper(LAPILLI, "up", "-d", LAPILLI_PROFILE="tinfield-1-q4kxl-lapilli-2xv100-hecate")
    assert done.returncode == 1 and key in done.stderr and calls == []


def test_up_says_which_profile_it_announces(run_wrapper):
    assert "the test profile, which gets none of the work" in run_wrapper(LAPILLI, "up", "-d")[0].stdout
    assert "Announcing: some-profile" in run_wrapper(LAPILLI, "up", "-d", LAPILLI_PROFILE="some-profile")[0].stdout


def test_env_file_never_names_the_config_switch():
    # safe_docker_build.sh drops a shell variable that .env also names, so run A would silently become run B.
    lines = (SERVICE / ".env_example").read_text().splitlines()
    assert [line for line in lines if not line.startswith("#")] == ["PROJECT=orion"]


@pytest.mark.parametrize("own,other", [(own, other) for own in WRAPPERS for other in WRAPPERS if own != other])
def test_every_agent_deep_engine_refuses_to_start_beside_the_others(run_wrapper, own, other):
    done, calls = run_wrapper(own, "up", "-d", running=other)
    assert done.returncode == 1 and other in done.stderr and calls == []


@pytest.mark.parametrize("own,other", [(LAPILLI, VLLM), (VLLM, LAPILLI)])
def test_stop_closes_the_shared_door_only_when_the_other_engine_is_down(run_wrapper, own, other):
    done, calls = run_wrapper(own, "stop", running=own)
    assert done.returncode == 0 and [c.split()[0] for c in calls] == ["orion-lane-door", WRAPPERS[own].split("/")[1]]
    done, calls = run_wrapper(own, "down", running=other)
    assert done.returncode == 0 and [c.split()[0] for c in calls] == [WRAPPERS[own].split("/")[1]]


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


def test_a_full_size_file_with_wrong_bytes_is_downloaded_again(build_pack, monkeypatch, tmp_path):
    (tmp_path / "part.gguf.part").write_bytes(b"x" * len(BODY))
    monkeypatch.setattr(build_pack.urllib.request, "urlopen", lambda request, timeout: Response(BODY, 206))
    build_pack.fetch_one(source())
    assert (tmp_path / "part.gguf").read_bytes() == BODY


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
