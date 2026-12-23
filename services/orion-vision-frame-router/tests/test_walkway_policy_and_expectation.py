"""Walkway stream policy + expectation steering (walkway spec Patch 0, ideas 1, 8)."""

from __future__ import annotations

import asyncio
import math
import sys
import time
from pathlib import Path
from uuid import uuid4

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import VisionFramePointerPayload

from app.expectation import ExpectationCache, expect_key
from app.policy import FrameDispatchPolicy
from app.settings import Settings
from app.state import RouterState

CFG = Path(__file__).resolve().parents[3] / "config" / "vision_frame_router.yaml"
PROMPTS = ["person", "dog", "bicycle", "stroller", "vehicle", "package", "mail truck"]


def _policy(expectation: ExpectationCache | None = None) -> FrameDispatchPolicy:
    return FrameDispatchPolicy.load(Settings(ROUTER_POLICY_PATH=str(CFG)), expectation=expectation)


def _env(stream_id: str = "walkway") -> BaseEnvelope:
    payload = VisionFramePointerPayload(
        image_path="/tmp/f.jpg", camera_id=stream_id, stream_id=stream_id, frame_ts=time.time()
    )
    return BaseEnvelope(
        kind="vision.frame.pointer",
        source=ServiceRef(name="vision-edge", version="0.2.0"),
        correlation_id=uuid4(),
        payload=payload.model_dump(mode="json"),
    )


def _decide(policy: FrameDispatchPolicy, state: RouterState, now: float = 100.0):
    # every_n_frames=5: mark 4 frames seen so the 5th is not sampled out.
    for _ in range(4):
        state.mark_seen("walkway")
    return policy.decide(_env(), state, now=now, image_path_exists=True)


class _FakePipe:
    """exists/get/pttl over a key set (presence keys) and a value dict (key -> (value, pttl_ms))."""

    def __init__(self, keys: set[str], fail: bool = False, values: dict | None = None) -> None:
        self.keys, self.fail, self.values, self.asked = keys, fail, values or {}, []

    def exists(self, key: str) -> None:
        self.asked.append(("exists", key))

    def get(self, key: str) -> None:
        self.asked.append(("get", key))

    def pttl(self, key: str) -> None:
        self.asked.append(("pttl", key))

    async def execute(self):
        if self.fail:
            raise ConnectionError("redis down")
        out = []
        for op, k in self.asked:
            if op == "exists":
                out.append(1 if k in self.keys or k in self.values else 0)
            elif op == "get":
                out.append(self.values[k][0] if k in self.values else None)
            else:
                out.append(self.values[k][1] if k in self.values else -2)
        return out


class _FakeRedis:
    def __init__(self, keys: set[str], fail: bool = False, values: dict | None = None) -> None:
        self.keys, self.fail, self.values = keys, fail, values or {}

    def pipeline(self) -> _FakePipe:
        return _FakePipe(self.keys, self.fail, self.values)


class _HangingPipe(_FakePipe):
    async def execute(self):
        await asyncio.sleep(3600)


class _HangingRedis(_FakeRedis):
    def pipeline(self) -> _FakePipe:
        return _HangingPipe(self.keys)


def test_walkway_baseline_requests_crop_embeddings_and_prompts() -> None:
    d = _decide(_policy(), RouterState())
    assert d.should_dispatch and d.policy_name == "walkway" and d.dispatch_tier == "baseline"
    req = d.request_overrides
    assert req["want_crop_embeddings"] is True
    assert req["prompts"] == PROMPTS
    assert set(req["crop_embedding_labels"]) == {"person", "dog", "bicycle", "stroller", "vehicle"}
    assert req["want_caption"] is False
    # Faces come from the crop path (walkway people), never from Juniper's
    # whole-frame identity_face dispatch.
    assert req["want_crop_faces"] is True
    assert not d.identity_dispatch_cfg


def test_walkway_dog_triggers_captioned_tier() -> None:
    policy = _policy()
    assert "dog" in policy.trigger_labels_for("walkway", "walkway")
    state = RouterState()
    state.record_activity("walkway", ["dog"], now=99.0)
    d = _decide(policy, state)
    assert d.dispatch_tier == "triggered" and d.triggered_by == "labels"
    # The caption comes from the Qwen lane (caption_dispatch), not the host's
    # BLIP (2026-10-15; test_walkway_caption_dispatch.py).
    assert d.request_overrides["want_caption"] is False
    assert d.request_overrides["want_crop_embeddings"] is True
    assert d.request_overrides["want_crop_faces"] is True


def test_cam0_trigger_labels_are_person_and_dog() -> None:
    # 2026-11-04 walkway parity: a dog in the room triggers like a person.
    assert _policy().trigger_labels_for("cam0", "cam0") == ["person", "dog"]


def test_open_expectation_selects_triggered_tier_and_is_traced() -> None:
    cache = ExpectationCache(refresh_sec=5)
    policy = _policy(cache)
    state = RouterState()
    assert _decide(policy, state).dispatch_tier == "baseline"  # notes the stream

    asyncio.run(cache.refresh_once(_FakeRedis({expect_key("walkway")})))
    assert cache.is_open("walkway")
    state = RouterState()
    d = _decide(policy, state)
    assert d.dispatch_tier == "triggered" and d.triggered_by == "expectation"
    frame = VisionFramePointerPayload.model_validate(_env().payload)
    task = policy.build_task_request(frame, _env(), d)
    assert task.meta["triggered_by"] == "expectation"


def test_expectation_key_absent_or_redis_down_means_baseline() -> None:
    cache = ExpectationCache(refresh_sec=5)
    cache.note_stream("walkway")
    asyncio.run(cache.refresh_once(_FakeRedis({expect_key("walkway")})))
    assert cache.is_open("walkway")
    asyncio.run(cache.refresh_once(_FakeRedis(set(), fail=True)))
    assert not cache.is_open("walkway") and cache.refresh_failures == 1
    d = _decide(_policy(cache), RouterState())
    assert d.dispatch_tier == "baseline"


def test_expectation_ignored_for_stream_with_empty_trigger_labels() -> None:
    cache = ExpectationCache(refresh_sec=5)
    asyncio.run(cache.refresh_once(_FakeRedis({expect_key("porch_eye")}), streams=["porch_eye"]))
    policy = _policy(cache)
    merged, _ = policy.resolve_stream_policy("porch_eye", "porch_eye")
    tier, _cfg, why = policy._tier_config(merged, RouterState(), "porch_eye", now=1.0)
    assert tier == "baseline" and why is None


def test_hung_redis_clears_open_expectations() -> None:
    cache = ExpectationCache(refresh_sec=0.5)
    cache.note_stream("walkway")
    asyncio.run(cache.refresh_once(_FakeRedis({expect_key("walkway")})))
    assert cache.is_open("walkway")
    asyncio.run(cache.refresh_once(_HangingRedis({expect_key("walkway")})))
    assert not cache.is_open("walkway") and cache.refresh_failures == 1


def test_only_named_cameras_ask_for_crop_faces() -> None:
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    sections = {**(raw.get("streams") or {}), **(raw.get("cameras") or {}), "defaults": raw.get("defaults")}
    # The walkway, (2026-10-17) the Ring doorbell, (2026-11-04) the room camera
    # cam0 and (2026-12-22) the laptop webcam carbon get this, each by
    # Juniper's request. Everything else, and the defaults, never asks for faces.
    named = {"walkway", "doorbell", "cam0", "carbon"}
    assert named <= set(sections)
    for name, cfg in sections.items():
        if name in named:
            continue
        assert "want_crop_faces" not in str(cfg), name


def test_carbon_gets_a_detector_task_every_two_and_a_half_seconds() -> None:
    """Juniper, 2026-12-22: the old laptop feed was looked at every 10 s. Real
    config, 60 s of frames at 2 a second with 40 ms of jitter, person in view."""
    policy, state = _policy(), RouterState()
    sent = []
    for i in range(120):
        now = 1000.0 + i * 0.5 + (0.04 if i % 3 else 0.0)
        state.record_activity("carbon", ["person"], now=now)
        state.mark_seen("carbon")
        d = policy.decide(_env("carbon"), state, now=now, image_path_exists=True)
        if d.should_dispatch:
            assert d.dispatch_tier == "triggered"
            state.cameras["carbon"].last_dispatch_ts = now
            sent.append(now)
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    assert 22 <= len(sent) <= 25, gaps
    assert max(gaps) < 2.6


def _crop_tasks(stream: str, seconds: int) -> tuple[int, list[float]]:
    """(looks, times of the looks that asked for crops): real config, 2 frames a second, person in view."""
    policy, state, looks, crops = _policy(), RouterState(), 0, []
    frame = VisionFramePointerPayload.model_validate(_env(stream).payload)
    for i in range(seconds * 2):
        now = 1000.0 + i * 0.5 + (0.04 if i % 3 else 0.0)
        state.record_activity(stream, ["person"], now=now)
        state.mark_seen(stream)
        d = policy.decide(_env(stream), state, now=now, image_path_exists=True)
        if not d.should_dispatch:
            continue
        looks += 1
        state.cameras[stream].last_dispatch_ts = now
        task = policy.build_task_request(frame, _env(stream), d)
        carries = policy.apply_crop_spacing(task, frame, state, now=now)
        assert task.request["want_crop_embeddings"] is carries and task.request["want_crop_faces"] is carries
        if carries:
            crops.append(now)
    return looks, crops


def test_carbon_saves_crops_on_every_second_look() -> None:
    """Person crops are never pruned: one per look would store ~11,500 a day of one person sitting still."""
    looks, crops = _crop_tasks("carbon", 60)
    assert 22 <= looks <= 25 and 11 <= len(crops) <= 13
    # orion-sql-writer joins a box to the last one only within VISION_INDIVIDUALS_CONTINUATION_GAP_SEC (10 s).
    assert max(b - a for a, b in zip(crops, crops[1:])) < 6


def test_crops_stay_under_the_gap_that_splits_one_person_even_after_a_missed_look() -> None:
    """Three numbers in three services: seconds between looks, seconds between crops (both here), and
    orion-sql-writer's continuation gap. One missed detection adds one look. Past the gap, one person at rest
    becomes many. This fails if anyone tunes the router alone."""
    env = (CFG.parents[1] / "services/orion-sql-writer/.env_example").read_text(encoding="utf-8")
    (gap,) = [float(line.split("=", 1)[1]) for line in env.splitlines()
              if line.startswith("VISION_INDIVIDUALS_CONTINUATION_GAP_SEC=")]
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    spaced = {s: c for s, c in raw["streams"].items() if (c or {}).get("crops_min_seconds_between")}
    assert "carbon" in spaced
    for stream, cfg in spaced.items():
        for tier in ("baseline", "triggered"):
            tick = 0.5  # 2 frames a second: a floor is met on the next frame
            look = math.ceil(cfg[tier]["min_seconds_between_tasks_per_camera"] / tick) * tick
            crops = math.ceil(cfg["crops_min_seconds_between"] / look) * look
            assert crops + look <= gap - 1, (stream, tier, crops, look, gap)


def test_cameras_without_the_key_keep_crops_on_every_look() -> None:
    for stream in ("walkway", "cam0"):
        looks, crops = _crop_tasks(stream, 60)
        assert looks == len(crops) > 0, stream


def _busy(n: int, stream: str = "carbon") -> RouterState:
    state = RouterState()
    for _ in range(4):  # cam0 looks at every 5th frame
        state.mark_seen(stream)
    for i in range(n):
        state.mark_dispatched(correlation_id=f"x{i}", camera_id="other", image_path="/tmp/a.jpg",
                              task_type="retina_fast", reply_to=f"r{i}", now=99.0, frame_ts=None)
    return state


def test_the_laptop_gives_way_and_no_other_camera_does() -> None:
    """The live file: with 2 of 3 slots taken the laptop waits, and the office still looks."""
    policy = _policy()
    go = lambda stream, n: policy.decide(_env(stream), _busy(n, stream), now=100.0, image_path_exists=True)  # noqa: E731
    assert go("carbon", 1).should_dispatch is True
    assert go("carbon", 2).reason == "global_inflight_limit"
    assert go("cam0", 2).should_dispatch is True
    assert go("cam0", 3).reason == "global_inflight_limit"


def test_the_laptop_face_check_gives_way_too() -> None:
    policy, state = _policy(), RouterState()
    state.record_activity("carbon", ["person"], now=100.0)
    decision = policy.decide(_env("carbon"), state, now=100.5, image_path_exists=True)
    assert policy.decide_identity(decision, camera_id="carbon", state=_busy(1), now=100.5) is True
    assert policy.decide_identity(decision, camera_id="carbon", state=_busy(2), now=100.5) is False
