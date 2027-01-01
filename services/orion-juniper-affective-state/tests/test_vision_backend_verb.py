"""Affect VL stays on the gateway and names llm_call_usage.verb."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.frame_sample import FrameSampleResult, SampledFrame
from app import vision_backend


class _Codec:
    def decode(self, _data):
        body = {
            "valence": 0.1,
            "arousal": 0.2,
            "primary_affect": "calm",
            "cues": ["still posture"],
            "confidence": 0.7,
        }
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"content": json.dumps(body)}),
        )


class _Bus:
    def __init__(self) -> None:
        self.codec = _Codec()
        self.payload = None
        self.kind = None

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.kind = env.kind
        self.payload = env.payload
        return {"data": b"x"}


def test_vision_backend_names_the_verb_and_keeps_frame_attachments(monkeypatch) -> None:
    sampled = FrameSampleResult(
        frames=[SampledFrame(jpeg=b"jpeg-bytes", index=0, width=8, height=8, face_detected=True)],
        frames_total=1,
        frames_detected=1,
    )
    monkeypatch.setattr(vision_backend, "sample_frames", lambda *_a, **_k: sampled)
    monkeypatch.setattr(vision_backend, "_upload_percept", lambda *_a, **_k: "a" * 64)
    settings = SimpleNamespace(
        AFFECT_VISION_MAX_FRAMES=1,
        AFFECT_VISION_JPEG_QUALITY=80,
        PERCEPT_STORE_BASE_URL="http://percept.local",
        PERCEPT_STORE_TOKEN="",
        PERCEPT_STORE_TIMEOUT_SEC=1.0,
        AFFECT_VISION_LLM_ROUTE="chat",
        AFFECT_VISION_MAX_TOKENS=200,
        AFFECT_VISION_RPC_TIMEOUT_S=5.0,
        CHANNEL_LLM_INTAKE="orion:exec:request:LLMGatewayService",
        SERVICE_NAME="orion-juniper-affective-state",
        SERVICE_VERSION="t",
        NODE_NAME="test",
    )
    bus = _Bus()
    asyncio.run(vision_backend.assess_via_vision(
        bus, video_path="/tmp/clip.mp4", transcript=None, settings=settings,
    ))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "juniper_affect_vision"
    assert bus.payload["attachments"]
