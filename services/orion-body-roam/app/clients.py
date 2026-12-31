"""The planner's outside calls: the Pi camera, the percept store, the vision hosts, Kev.

Each function does one HTTP call and either returns real data or raises StageError.
Nothing here makes up an answer. The planner (planner.py) decides what a failure means.

Direct model calls made here, and why they do not go through cortex, are listed in
config/integration/cortex_routing.yaml (the spec's "What goes through cortex").
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import httpx

from orion.embodiment.roam.options import Detection
from orion.schemas.notify import ChatAttentionRequest
from orion.schemas.physical_body_roam import ROAM_FREE_SECTORS
from orion.schemas.prediction import HouseMapResultV1
from orion.vision.stream_ids import BODY_CAR_STREAM_ID


class StageError(Exception):
    """One stage of a plan step failed. The message is for the log."""


class PictureKeyError(StageError):
    """The planner has no key for the picture store, or the store did not take it. No picture can be deleted."""


@dataclass(frozen=True)
class Frame:
    jpeg: bytes
    taken_at: Optional[datetime]   # from the X-Frame-Ts header; None when the header is missing or unreadable


@dataclass(frozen=True)
class Nav:
    free: Optional[list[float]]    # nine numbers, or None when the Pi saw no floor
    frame_age_ms: Optional[int]
    shift_px: Optional[float]
    floor_seen: bool
    ts: Optional[datetime]
    close_up: bool = False         # one blurred surface at the nose: free is nine zeros


@dataclass(frozen=True)
class Look:
    detections: list[Detection]
    image_width: float


def parse_ts(value: Any) -> Optional[datetime]:
    """Epoch seconds (number or string) or ISO text -> UTC datetime. Anything else is None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            return datetime.fromtimestamp(float(text), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
        try:
            t = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return None


def parse_nav(body: Any) -> Nav:
    """The Pi's GET /nav answer: {ts, frame_age_ms, free: [9 floats], shift_px, floor_seen, close_up}.
    close_up (a blurred surface at the nose) means the way is known to be shut: its nine zeros are kept."""
    if not isinstance(body, dict):
        raise StageError("nav: answer is not an object")
    floor_seen = body.get("floor_seen") is True
    free_raw = body.get("free")
    free: Optional[list[float]] = None
    if floor_seen or body.get("close_up") is True:
        if not isinstance(free_raw, list) or len(free_raw) != ROAM_FREE_SECTORS:
            raise StageError(f"nav: free is not {ROAM_FREE_SECTORS} numbers")
        try:
            free = [float(x) for x in free_raw]
        except (TypeError, ValueError) as exc:
            raise StageError("nav: free holds a non-number") from exc
        if any(x < 0.0 or x > 1.0 for x in free):
            raise StageError("nav: free is outside 0..1")
    age = body.get("frame_age_ms")
    shift = body.get("shift_px")
    return Nav(
        free=free,
        frame_age_ms=int(age) if isinstance(age, (int, float)) and not isinstance(age, bool) else None,
        shift_px=float(shift) if isinstance(shift, (int, float)) and not isinstance(shift, bool) else None,
        floor_seen=floor_seen, ts=parse_ts(body.get("ts")), close_up=body.get("close_up") is True)


def parse_detections(artifacts: Any) -> Look:
    """detect_open_vocab artifacts -> detections and the frame width. Boxes are xyxy pixels."""
    if not isinstance(artifacts, dict):
        raise StageError("detect: no artifacts")
    width = artifacts.get("frame_width")
    objects = artifacts.get("objects")
    if not isinstance(width, (int, float)) or isinstance(width, bool) or width <= 0:
        raise StageError("detect: no frame_width")
    if not isinstance(objects, list):
        raise StageError("detect: no objects list")
    dets: list[Detection] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        box, label, score = obj.get("box_xyxy"), obj.get("label"), obj.get("score")
        if (isinstance(label, str) and label.strip() and isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
            dets.append(Detection(label=label.strip(),
                                  score=float(score) if isinstance(score, (int, float)) else 0.0,
                                  box=(float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
    return Look(detections=dets, image_width=float(width))


def parse_embedding(artifacts: Any) -> list[float]:
    emb = artifacts.get("embedding") if isinstance(artifacts, dict) else None
    vec = emb.get("vector") if isinstance(emb, dict) else None
    if not isinstance(vec, list) or not vec or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in vec):
        raise StageError("embed: no vector in the answer")
    return [float(v) for v in vec]


def parse_caption(artifacts: Any) -> str:
    cap = artifacts.get("caption") if isinstance(artifacts, dict) else None
    text = cap.get("text") if isinstance(cap, dict) else None
    if not isinstance(text, str) or not text.strip():
        reason = cap.get("rejected_reason") if isinstance(cap, dict) else None
        raise StageError(f"caption: no text ({reason or 'empty'})")
    return text.strip()


def parse_loaded_embedder(health: Any) -> str:
    """The embedding model the vision host really loaded (its /health), not the one it was asked for."""
    models = health.get("models") if isinstance(health, dict) else None
    emb = models.get("body_embedder") if isinstance(models, dict) else None
    if isinstance(emb, dict):
        for entry in emb.values():
            loaded = entry.get("loaded") if isinstance(entry, dict) else None
            if isinstance(loaded, str) and loaded.strip():
                return loaded.strip()
    raise StageError("embed: the vision host's /health names no loaded embedder")


class Clients:
    """HTTP calls with one shared client. Timeouts are per call."""

    EMBEDDER_NAME_TTL_S = 600.0

    def __init__(self, settings: Any, *, http: Optional[httpx.AsyncClient] = None) -> None:
        self.s = settings
        self.http = http or httpx.AsyncClient()
        self._embedder: Optional[tuple[float, str]] = None

    async def close(self) -> None:
        await self.http.aclose()

    async def _get(self, url: str, timeout: float, what: str) -> httpx.Response:
        try:
            r = await self.http.get(url, timeout=timeout)
        except httpx.HTTPError as exc:
            raise StageError(f"{what}: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            raise StageError(f"{what}: status {r.status_code}")
        return r

    async def _post_json(self, url: str, body: dict, timeout: float, what: str, headers: Optional[dict] = None) -> Any:
        try:
            r = await self.http.post(url, json=body, timeout=timeout, headers=headers)
        except httpx.HTTPError as exc:
            raise StageError(f"{what}: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            raise StageError(f"{what}: status {r.status_code}")
        try:
            return r.json()
        except ValueError as exc:
            raise StageError(f"{what}: answer is not JSON") from exc

    # ---- the Pi
    async def fetch_frame(self) -> Frame:
        r = await self._get(f"{self.s.pi_url.rstrip('/')}/frame.jpg", self.s.pi_timeout_s, "frame")
        if not r.content:
            raise StageError("frame: empty body")
        return Frame(jpeg=r.content, taken_at=parse_ts(r.headers.get("X-Frame-Ts")))

    async def fetch_nav(self) -> Nav:
        r = await self._get(f"{self.s.pi_url.rstrip('/')}/nav", self.s.pi_timeout_s, "nav")
        try:
            return parse_nav(r.json())
        except ValueError as exc:
            raise StageError("nav: answer is not JSON") from exc

    # ---- the percept store
    def _percept_headers(self, *, keep_key: bool = False) -> dict[str, str]:
        headers = {}
        if self.s.percept_store_token:
            headers["X-Orion-Percept-Token"] = self.s.percept_store_token
        if keep_key:
            headers["X-Orion-Percept-Keep-Token"] = self.s.percept_keep_token.strip()  # as the store reads its own
        return headers

    async def store_percept(self, jpeg: bytes, *, keep: bool = False) -> str:
        """Store one frame for an hour, or with keep for the car's longer time. Storing it twice keeps one copy."""
        headers = {"Content-Type": "image/jpeg", **self._percept_headers(keep_key=keep)}
        try:
            r = await self.http.post(self.s.percept_store_url, content=jpeg, headers=headers,
                                     timeout=self.s.vision_timeout_s)
        except httpx.HTTPError as exc:
            raise StageError(f"percept: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            raise StageError(f"percept: status {r.status_code}")
        try:
            sha = r.json().get("sha256")
        except (ValueError, AttributeError) as exc:
            raise StageError("percept: answer is not JSON") from exc
        if not isinstance(sha, str) or len(sha) != 64:
            raise StageError("percept: no sha256 in the answer")
        return sha

    async def keep_percept(self, jpeg: bytes) -> None:
        """Ask for the longer time (PERCEPT_KEEP_LONG_SECONDS in the store). Only this planner's key gets it."""
        if not self.has_picture_key():
            raise StageError("percept: BODY_ROAM_PERCEPT_KEEP_TOKEN is empty, the picture goes after an hour")
        await self.store_percept(jpeg, keep=True)

    def has_picture_key(self) -> bool:
        return bool(self.s.percept_keep_token.strip())

    async def drop_percept(self, sha: str) -> None:
        """Delete one picture now. No error: it is gone."""
        if not self.has_picture_key():
            raise PictureKeyError("percept: BODY_ROAM_PERCEPT_KEEP_TOKEN is empty, nothing can be deleted")
        try:
            r = await self.http.delete(f"{self.s.percept_store_url.rstrip('/')}/{sha}",
                                       headers=self._percept_headers(keep_key=True), timeout=self.s.vision_timeout_s)
        except httpx.HTTPError as exc:
            raise StageError(f"percept delete: {type(exc).__name__}") from exc
        if r.status_code in (401, 403):
            raise PictureKeyError(f"percept delete: status {r.status_code}, the store did not take the key")
        if r.status_code >= 400:
            raise StageError(f"percept delete: status {r.status_code}")

    async def percept_there(self, sha: str) -> bool:
        """Is the picture still in the store? Asked without reading it."""
        try:
            async with self.http.stream("GET", f"{self.s.percept_store_url.rstrip('/')}/{sha}",
                                        headers=self._percept_headers(), timeout=self.s.vision_timeout_s) as r:
                status = r.status_code
        except httpx.HTTPError as exc:
            raise StageError(f"percept: {type(exc).__name__}") from exc
        if status in (404, 410):
            return False
        if status >= 400:
            raise StageError(f"percept: status {status}")
        return True

    # ---- orion-prediction: one bet a look, on the way Kev chose
    async def place_bet(self, bet: dict) -> None:
        await self._post_json(f"{self.s.prediction_url.rstrip('/')}/action-bets", bet, self.s.prediction_timeout_s, "bet")

    async def settle_bet(self, bet_id: str, result: str, outcome: str, detail: dict) -> None:
        await self._post_json(f"{self.s.prediction_url.rstrip('/')}/action-bets/{bet_id}/settle",
                              {"result": result, "outcome": outcome, "detail": detail, "settled_by": "code"},
                              self.s.prediction_timeout_s, "bet settle")

    async def forget_bets(self, place_id: str, dry_run: bool) -> int:
        """How many bets a place has. dry_run False: they are deleted."""
        got = await self._post_json(f"{self.s.prediction_url.rstrip('/')}/action-bets/forget",
                                    {"domain": "car:home", "place_id": place_id, "dry_run": dry_run},
                                    self.s.forget_timeout_s, "bets forget")
        if not isinstance(got, dict) or not isinstance(got.get("bets"), int) or got.get("deleted") is not (not dry_run):
            raise StageError("bets forget: the answer does not say what happened")
        return got["bets"]

    # ---- the end of the house map
    async def store_map_result(self, body: Any) -> HouseMapResultV1:
        got = await self._post_json(f"{self.s.prediction_url.rstrip('/')}/house-map/results", body.model_dump(mode="json"),
                                    self.s.prediction_timeout_s, "house map result")
        try:
            return HouseMapResultV1.model_validate(got)
        except ValueError as exc:
            raise StageError("house map result: the answer does not say what happened") from exc

    async def ask_juniper(self, req: ChatAttentionRequest) -> None:
        """One card in the Hub, through orion-notify."""
        token = self.s.notify_api_token
        await self._post_json(f"{self.s.notify_base_url.rstrip('/')}/attention/request", req.model_dump(mode="json"), 10.0,
                              "card for Juniper", {"X-Orion-Notify-Token": token} if token else None)

    # ---- the vision hosts
    async def _vision_task(self, base: str, task_type: str, request: dict, timeout: float, what: str) -> dict:
        body = {"task_type": task_type, "request": request,
                "meta": {"stream_id": BODY_CAR_STREAM_ID, "source": self.s.service_name}}
        res = await self._post_json(f"{base.rstrip('/')}/v1/vision/task", body, timeout, what)
        if not isinstance(res, dict) or res.get("ok") is not True:
            err = res.get("error") if isinstance(res, dict) else None
            raise StageError(f"{what}: the vision host said not ok ({str(err)[:120]})")
        arts = res.get("artifacts")
        if not isinstance(arts, dict):
            raise StageError(f"{what}: no artifacts")
        return arts

    async def detect(self, sha: str, prompts: Sequence[str]) -> Look:
        arts = await self._vision_task(self.s.vision_host_url, "detect_open_vocab",
                                       {"percept_sha256": sha, "prompts": list(prompts)},
                                       self.s.vision_timeout_s, "detect")
        return parse_detections(arts)

    async def embed(self, sha: str) -> tuple[list[float], str]:
        """(vector, the model that made it). The model name comes from the host's /health."""
        arts = await self._vision_task(self.s.vision_host_url, "embed_image", {"percept_sha256": sha},
                                       self.s.vision_timeout_s, "embed")
        return parse_embedding(arts), await self.embedder_name()

    async def embedder_name(self) -> str:
        now = time.monotonic()
        if self._embedder is not None and now - self._embedder[0] < self.EMBEDDER_NAME_TTL_S:
            return self._embedder[1]
        r = await self._get(f"{self.s.vision_host_url.rstrip('/')}/health", self.s.vision_timeout_s, "embed")
        try:
            name = parse_loaded_embedder(r.json())
        except ValueError as exc:
            raise StageError("embed: /health is not JSON") from exc
        self._embedder = (now, name)
        return name

    async def caption(self, sha: str) -> str:
        arts = await self._vision_task(self.s.caption_host_url, "caption_frame",
                                       {"percept_sha256": sha, "caption_prompt": self.s.caption_prompt},
                                       self.s.caption_timeout_s, "caption")
        return parse_caption(arts)

    # ---- Kev
    async def ask_kev(self, body: dict) -> Any:
        url = self.s.kev_url.rstrip("/")
        if not url.endswith("/v1/systemone"):
            url += "/v1/systemone"
        return await self._post_json(url, body, self.s.kev_timeout_s, "kev")
