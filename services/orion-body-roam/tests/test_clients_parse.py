"""clients.py: reading the Pi's, the vision hosts' and the percept store's answers. A bad answer is a StageError."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import httpx
import pytest

from app import clients as c
from app.settings import Settings


def test_nav_is_read_as_sent():
    nav = c.parse_nav({"ts": 1798200000.5, "frame_age_ms": 120, "free": [0.5] * 9, "shift_px": 1.25,
                       "floor_seen": True})
    assert nav.free == [0.5] * 9 and nav.frame_age_ms == 120 and nav.shift_px == 1.25 and nav.floor_seen
    assert nav.ts == datetime.fromtimestamp(1798200000.5, tz=timezone.utc)


def test_no_floor_seen_means_free_is_not_known():
    nav = c.parse_nav({"ts": "2026-12-25T12:00:00Z", "frame_age_ms": 90, "free": [0.0] * 9, "shift_px": 0.0,
                       "floor_seen": False})
    assert nav.free is None and nav.ts == datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_a_close_up_is_a_shut_way_and_not_an_unknown_one():
    nav = c.parse_nav({"ts": 1798200000.5, "frame_age_ms": 90, "free": [0.0] * 9, "shift_px": None,
                       "floor_seen": False, "close_up": True})
    assert nav.free == [0.0] * 9 and nav.floor_seen is False and nav.close_up is True


@pytest.mark.parametrize("body", [None, [], {"floor_seen": True, "free": [0.5] * 3},
                                  {"floor_seen": True, "free": [1.5] * 9},
                                  {"floor_seen": True, "free": ["x"] * 9}])
def test_bad_nav_is_a_stage_error(body):
    with pytest.raises(c.StageError):
        c.parse_nav(body)


def test_frame_time_header_forms():
    assert c.parse_ts("1798200000.5") == datetime.fromtimestamp(1798200000.5, tz=timezone.utc)
    assert c.parse_ts("2026-12-25T12:00:00+00:00") == datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    assert c.parse_ts(None) is None and c.parse_ts("soon") is None and c.parse_ts(True) is None


def test_detections_are_read_with_pixel_boxes_and_bad_ones_are_dropped():
    look = c.parse_detections({"frame_width": 640, "frame_height": 480, "objects": [
        {"label": "chair", "score": 0.61, "box_xyxy": [10, 20, 110, 220]},
        {"label": "", "score": 0.9, "box_xyxy": [0, 0, 1, 1]},
        {"label": "door", "score": 0.5, "box_xyxy": [0, 0, 1]},
        "junk"]})
    assert look.image_width == 640.0
    assert [(d.label, d.score, d.box) for d in look.detections] == [("chair", 0.61, (10.0, 20.0, 110.0, 220.0))]
    assert c.parse_detections({"frame_width": 640, "objects": []}).detections == []  # an empty room is an answer
    for bad in (None, {"objects": []}, {"frame_width": 640}):
        with pytest.raises(c.StageError):
            c.parse_detections(bad)


def test_embedding_caption_and_embedder_name():
    assert c.parse_embedding({"embedding": {"dim": 3, "vector": [0.1, 0.2, 0.3]}}) == [0.1, 0.2, 0.3]
    for bad in ({}, {"embedding": {"ref": "emb:x"}}, {"embedding": {"vector": []}}):
        with pytest.raises(c.StageError):
            c.parse_embedding(bad)
    assert c.parse_caption({"caption": {"text": " a rug ", "confidence": 1.0}}) == "a rug"
    with pytest.raises(c.StageError, match="too_dark"):
        c.parse_caption({"caption": {"text": "", "confidence": 0.0, "rejected_reason": "too_dark"}})
    # The vision host's live /health shape (read 2026-12-25): asked for siglip2, loaded siglip.
    health = {"models": {"body_embedder": {"embed_image@cuda:0": {
        "requested": "google/siglip2-so400m-patch14-384", "loaded": "google/siglip-so400m-patch14-384",
        "fallback": True}}}}
    assert c.parse_loaded_embedder(health) == "google/siglip-so400m-patch14-384"
    with pytest.raises(c.StageError):
        c.parse_loaded_embedder({"models": {"body_embedder": {}}})


def _clients(handler) -> c.Clients:
    settings = Settings(ORION_BUS_URL="redis://x", BODY_ROAM_PI_URL="http://pi:8733",
                        BODY_ROAM_VISION_HOST_URL="http://vision", BODY_ROAM_CAPTION_HOST_URL="http://caption",
                        BODY_ROAM_PERCEPT_STORE_URL="http://store/percepts", BODY_ROAM_KEV_URL="http://kev")
    return c.Clients(settings, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_the_calls_go_to_the_right_place_with_the_right_body():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen.append((request.method, str(request.url), request.content))
        url = str(request.url)
        if url == "http://pi:8733/frame.jpg":
            return httpx.Response(200, content=b"JPEG", headers={"X-Frame-Ts": "1798200000.0"})
        if url == "http://pi:8733/nav":
            return httpx.Response(200, json={"ts": 1798200000.0, "frame_age_ms": 80, "free": [0.4] * 9,
                                             "shift_px": 0.5, "floor_seen": True})
        if url == "http://store/percepts":
            return httpx.Response(200, json={"sha256": "cd" * 32, "mime": "image/jpeg", "bytes": 4})
        if url == "http://vision/health":
            return httpx.Response(200, json={"models": {"body_embedder": {"k": {"loaded": "siglip-live"}}}})
        if url == "http://kev/v1/systemone":
            return httpx.Response(200, json={"answers": {}, "latency_ms": 1})
        body = json.loads(request.content)
        arts = {"detect_open_vocab": {"frame_width": 640, "objects": [{"label": "door", "score": 0.7,
                                                                      "box_xyxy": [1, 2, 3, 4]}]},
                "embed_image": {"embedding": {"vector": [1.0, 0.0]}},
                "caption_frame": {"caption": {"text": "a door"}}}[body["task_type"]]
        return httpx.Response(200, json={"ok": True, "artifacts": arts})

    async def go():
        cl = _clients(handler)
        frame, nav = await cl.fetch_frame(), await cl.fetch_nav()
        sha = await cl.store_percept(frame.jpeg)
        look = await cl.detect(sha, ["door", "find the door"])
        vec, model = await cl.embed(sha)
        _, model2 = await cl.embed(sha)
        cap = await cl.caption(sha)
        await cl.ask_kev({"model": "m"})
        await cl.close()
        return frame, nav, sha, look, vec, model, model2, cap

    frame, nav, sha, look, vec, model, model2, cap = asyncio.run(go())
    assert frame.jpeg == b"JPEG" and frame.taken_at is not None and nav.free == [0.4] * 9 and sha == "cd" * 32
    assert look.detections[0].label == "door" and vec == [1.0, 0.0] and model == model2 == "siglip-live"
    assert cap == "a door"
    import json

    posts = {u: json.loads(b) for m, u, b in seen if m == "POST" and u.endswith("/v1/vision/task")}
    detect_body = [json.loads(b) for m, u, b in seen if u == "http://vision/v1/vision/task"][0]
    assert detect_body["request"] == {"percept_sha256": "cd" * 32, "prompts": ["door", "find the door"]}
    assert detect_body["meta"]["stream_id"] == "body_car"
    assert posts["http://caption/v1/vision/task"]["task_type"] == "caption_frame"
    assert [b for m, u, b in seen if u == "http://store/percepts"] == [b"JPEG"]  # the raw JPEG, not multipart
    assert sum(1 for _, u, _ in seen if u == "http://vision/health") == 1  # the model name is cached


@pytest.mark.parametrize("answer", [httpx.Response(500), httpx.Response(200, json={"ok": False, "error": "queue_full"}),
                                    httpx.Response(200, content=b"not json")])
def test_a_vision_host_that_fails_is_a_stage_error(answer):
    async def go():
        cl = _clients(lambda request: answer)
        with pytest.raises(c.StageError):
            await cl.caption("cd" * 32)
        await cl.close()

    asyncio.run(go())


def test_a_dead_host_is_a_stage_error_not_a_crash():
    def handler(request):
        raise httpx.ConnectError("refused")

    async def go():
        cl = _clients(handler)
        for call in (cl.fetch_frame(), cl.fetch_nav(), cl.store_percept(b"x"), cl.ask_kev({})):
            with pytest.raises(c.StageError):
                await call
        await cl.close()

    asyncio.run(go())
