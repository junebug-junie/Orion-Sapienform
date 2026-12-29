from __future__ import annotations

import threading

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from PIL import Image

import torch

from orion.vision.caption_echo import CAPTION_PROMPT, strip_echoed_prompt_prefix
from orion.vision.stream_ids import NEVER_BROADCAST_STREAM_IDS

from .artifacts import merge_result_inputs
from .box_thresholds import apply_box_thresholds, resolve_box_thresholds
from .caption_sanitize import sanitize_answer, sanitize_caption
from .adaface_shadow import MODEL_ID as ADAFACE_MODEL_ID
from .adaface_shadow import AdafaceShadow
from .crop_embeddings import (
    CROP_KEYS,
    VECTOR_KEYS,
    ThumbRateLimiter,
    ThumbStore,
    Whereabouts,
    attach_crop_embeddings,
    crop_faces,
    load_zones_fail_closed,
)
from .detections import cap_by_score, drop_undersized, nms
from .gdino import detect_images
from .gpu import spare_above_gate_mb
from .tiling import (
    merge_tiled_detections,
    tile_layout,
    tiling_params,
    tiling_requested,
    to_frame_coords,
)
from .model_manager import ModelManager
from .osnet_shadow import MODEL_ID as OSNET_MODEL_ID
from .osnet_shadow import OsnetShadow
from .models import VisionResult, VisionTask
from .profiles import PipelineDef, ProfileDef, VisionProfiles
from .settings import Settings
from .caption_crop import crop_for_caption
from .vlm_family import caption_prompt_for, is_chat_template_vlm, matches_null_answer, resolve_caption_prompt
from .when_guard import safe_when

settings = Settings()

_safe_when = safe_when


def _files_results(request: Dict[str, Any]) -> bool:
    """Is a debug copy of this result written to disk? Not for the body car: Orion can forget what it saw."""
    return str(request.get("stream_id") or "").strip() not in NEVER_BROADCAST_STREAM_IDS


_THUMB_STORE: ThumbStore | None = None
_FACE_FRAMES: "FaceFrameStore | None" = None
_FACE_FRAMES_LOCK = threading.Lock()   # tasks run via asyncio.to_thread, up to VISION_MAX_INFLIGHT at once


def _face_frame_store():
    """Frames where a face check found a face (app/face_frames.py). Empty VISION_FACE_FRAMES_DIR
    disables it."""
    global _FACE_FRAMES
    from .face_frames import FaceFrameStore

    raw = getattr(settings, "VISION_FACE_FRAMES_DIR", "")
    root = raw.strip() if isinstance(raw, str) else ""
    if not root:
        return None
    with _FACE_FRAMES_LOCK:
        if _FACE_FRAMES is None or str(_FACE_FRAMES.root) != root:
            if _FACE_FRAMES is not None:
                _FACE_FRAMES.stop_pruner()
            _FACE_FRAMES = FaceFrameStore(
                root,
                retention_days=float(getattr(settings, "VISION_FACE_FRAMES_RETENTION_DAYS", 0.0)),
                min_interval_sec=float(getattr(settings, "VISION_FACE_FRAMES_MIN_INTERVAL_SEC", 5.0)),
            )
            _FACE_FRAMES.start_pruner()
        return _FACE_FRAMES
_THUMB_LIMITER = ThumbRateLimiter(float(getattr(settings, "VISION_CROP_THUMB_MIN_INTERVAL_SEC", 10.0)))
# Face thumbnails (the ask card's preferred picture) get their own budget, so
# a face is not starved by the crop thumbnail of a parked car in the same frame.
_FACE_THUMB_LIMITER = ThumbRateLimiter(float(getattr(settings, "VISION_CROP_THUMB_MIN_INTERVAL_SEC", 10.0)))
_WHEREABOUTS = Whereabouts()


def _thumb_store() -> ThumbStore | None:
    """Crop thumbnails for the ask card (app/crop_embeddings.py). Empty
    VISION_CROP_THUMB_DIR disables them."""
    global _THUMB_STORE
    root = str(getattr(settings, "VISION_CROP_THUMB_DIR", "") or "").strip()
    if not root:
        return None
    if _THUMB_STORE is None or str(_THUMB_STORE.root) != root:
        _THUMB_STORE = ThumbStore(
            root, retention_days=float(getattr(settings, "VISION_CROP_THUMB_RETENTION_DAYS", 0.0)))
        # Retention runs on its own daemon thread, never on the detect path.
        _THUMB_STORE.start_pruner()
    return _THUMB_STORE


# The camera "look now" means when the caller names none: the office camera.
LATEST_FRAME_DEFAULT_STREAM = "cam0"


def _latest_frame_prefix(stream_id: str) -> str:
    """File prefix of one camera's frames: retina naming ``<camera>_<stream>_``
    (orion-vision-retina app/frame_store.py; every camera's retina uses its
    stream id as its camera id)."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stream_id).strip("_") or "unknown"
    return f"{safe}_{safe}_"


def _resolve_latest_frame_path(stream_id: str | None = None) -> Path:
    """The "on-demand capture" primitive P1's design doc calls for --
    docs/superpowers/specs/2026-08-12-perception-frontier-design.md names
    this explicitly as separate, larger work from the passive window/
    council pipeline ("bypassing window/council... a direct vision-host
    RPC"). Doesn't trigger a NEW capture (the camera's retina captures
    continuously regardless of any downstream consumer) -- resolves to the
    newest frame of ONE camera, ``stream_id`` (default: the office camera,
    cam0), which for a slow-moving room is the practical equivalent of "look
    now" without inventing a second capture path. Raises (not a
    fabricated/empty result) if that camera has no frame -- an honest
    "nothing to look at" is the caller's problem to handle, not this
    function's to hide.

    One camera, never "the newest file" (2026-11-04): the frames directory
    is shared by every athena retina. The walkway writes 2 frames/s there,
    so once the office camera moved from orion-vision-edge (15 frames/s) to
    its own 2 frames/s retina, "look at the room" would have answered from
    the walkway about half the time.
    """
    frames_dir = Path(settings.VISION_FRAMES_DIR)
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"frames directory not found: {frames_dir}")
    stream = str(stream_id or "").strip() or LATEST_FRAME_DEFAULT_STREAM
    prefix = _latest_frame_prefix(stream)
    candidates = sorted(frames_dir.glob(f"{prefix}*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"no frames found for stream {stream!r} in: {frames_dir}")
    return candidates[0]


_SHA256_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


def _load_image_from_percept_store(sha256: str) -> Image.Image:
    """Fetch a content-addressed frame from orion-percept-store.

    This is the leg that lets a second machine feed this pipeline at all --
    before it, capture had to share a filesystem with this host.

    The digest is regex-validated before it becomes part of a URL: it is the
    only caller-supplied component of that URL, and keeping it to 64 hex chars
    is what stops it being a path or an authority. Same reasoning as the LLM
    gateway's own attachment resolver.

    urllib rather than a new dependency (AGENTS.md section 10); this runs on a
    worker thread already.
    """
    import io
    import urllib.error
    import urllib.request

    if not _SHA256_RE.match(sha256):
        raise ValueError(f"percept_sha256 must be 64 lowercase hex chars, got {sha256[:16]!r}")
    base = str(getattr(settings, "VISION_PERCEPT_STORE_URL", "") or "").strip().rstrip("/")
    if not base:
        raise ValueError(
            "percept_sha256 supplied but VISION_PERCEPT_STORE_URL is unset; "
            "this host cannot resolve content-addressed frames"
        )
    url = f"{base}/{sha256}"
    token = str(getattr(settings, "VISION_PERCEPT_STORE_TOKEN", "") or "")
    req = urllib.request.Request(url, method="GET")
    if token:
        req.add_header("X-Orion-Percept-Token", token)
    try:
        with urllib.request.urlopen(
            req, timeout=float(getattr(settings, "VISION_PERCEPT_TIMEOUT_SEC", 10.0))
        ) as resp:
            data = resp.read()
    except (urllib.error.URLError, OSError) as exc:
        raise FileNotFoundError(f"percept {sha256[:12]} not retrievable from {base}: {exc}") from exc
    if not data:
        raise FileNotFoundError(f"percept {sha256[:12]} came back empty")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        # percept-store is one unpartitioned sha256 keyspace, and
        # PERCEPT_ALLOWED_MIMES now also accepts audio/wav and video/mp4
        # (2026-08-22, AffectGPT) -- this path has never routed a non-image
        # sha to this function (vision-frame-router only ever forwards JPEG-
        # frame refs), but nothing enforced that structurally. A clear error
        # here beats an unhandled PIL.UnidentifiedImageError crash if that
        # ever stops being true (review finding, 2026-08-22).
        raise ValueError(
            f"percept {sha256[:12]} did not decode as an image "
            f"(percept-store now also stores non-image content -- audio/video "
            f"clips): {exc}"
        ) from exc


def _load_image_from_request(request: Dict[str, Any]) -> Image.Image:
    """
    We do NOT ship frames over Redis. We take a pointer.
    Required (one of):
      request.image_path (preferred)
      request.frame_path (alias)
      request.use_latest_frame: true -- resolves to the most recently
        captured frame of request.stream_id (default cam0, the office camera)
        instead of a caller-supplied path (see
        _resolve_latest_frame_path). Opt-in, not a silent fallback when
        image_path is merely absent -- every existing caller that relies on
        the prior "image_path is required" error for a genuinely missing
        pointer keeps that exact behavior unless it explicitly asks for the
        latest-frame resolution instead.
    """
    path = request.get("image_path") or request.get("frame_path")
    if not path:
        sha = str(request.get("percept_sha256") or "").strip()
        if sha:
            # A frame captured on a node that shares no filesystem with us.
            # Fetched, never spooled: the bytes go straight into PIL and the
            # percept store expires its own copy on its own schedule.
            return _load_image_from_percept_store(sha)
        if request.get("use_latest_frame"):
            p = _resolve_latest_frame_path(request.get("stream_id"))
            img = Image.open(p).convert("RGB")
            return img
        raise ValueError(
            "request needs image_path or percept_sha256 "
            "(do not send raw frames over bus)"
        )
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"image_path not found: {path}")
    img = Image.open(p).convert("RGB")
    return img


class VisionRunner:
    """
    Executes profiles/pipelines.

    What I implemented (real inference):
      - kind=embedding via SigLIP2 (fallback SigLIP)
      - kind=detect_open_vocab via GroundingDINO
      - kind=caption_frame via VLM
      - kind=vlm (VQA -- a caller-supplied question, not a fixed caption
        prompt, against the same VLM family; see _run_vlm_vqa)
    """

    DEFAULT_EMBED_MODEL = "google/siglip2-so400m-patch14-384"
    DEFAULT_EMBED_FALLBACK = "google/siglip-so400m-patch14-384"
    DEFAULT_GDINO_MODEL = "IDEA-Research/grounding-dino-base"
    # Default VLM handled by env/settings

    def __init__(self, profiles: VisionProfiles, enabled_names: List[str], cache_dir: str):
        self.profiles = profiles
        self.enabled = set(enabled_names)

        self.cache_root = Path(cache_dir)
        self.artifacts_dir = self.cache_root / "artifacts" / "vision-host"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.models = ModelManager()
        self.warm_errors: Dict[str, str] = {}
        # Shadow person re-identification vector (app/osnet_shadow.py). Its
        # failures never reach warm_errors: OSNet is not allowed to make the
        # host "not ready".
        self.osnet = OsnetShadow(
            enabled=bool(getattr(settings, "VISION_OSNET_SHADOW_ENABLED", True)),
            weights_path=str(getattr(settings, "VISION_OSNET_WEIGHTS_PATH", "") or ""),
        )
        # Shadow face vector (app/adaface_shadow.py), same containment.
        self.adaface = AdafaceShadow(
            enabled=bool(getattr(settings, "VISION_ADAFACE_ENABLED", True)),
            weights_path=str(getattr(settings, "VISION_ADAFACE_DIR", "") or ""),
            spare_mb=lambda device: spare_above_gate_mb(
                device, settings.VISION_VRAM_RESERVE_MB, settings.VISION_VRAM_HARD_FLOOR_MB),
        )

    def _is_enabled(self, name: str) -> bool:
        return name in self.enabled

    @staticmethod
    def _cast_inputs_to_model_dtype(inputs: Dict[str, Any], model: Any, device: str) -> Dict[str, Any]:
        """Moves processor output onto ``device`` at the model's own resident
        dtype -- shared by every profile that hands a HF processor's dict
        straight to a HF model's forward/generate (embedding, detection,
        VLM). Floating tensors get the model's dtype (fp16/bf16/fp32);
        everything else (e.g. int64 ``input_ids``/attention masks) keeps its
        own dtype, just moved to device -- casting those would corrupt them.
        A no-op (returns ``inputs`` unchanged) off CUDA, matching every
        caller's own pre-existing ``device.startswith("cuda")`` guard.
        """
        if not device.startswith("cuda"):
            return inputs
        model_dtype = next(model.parameters()).dtype
        return {
            k: v.to(device=device, dtype=model_dtype if torch.is_floating_point(v) else v.dtype)
            for k, v in inputs.items()
        }

    def _resolve_dtype(self, p: ProfileDef) -> str:
        profile_dtype = (p.dtype or "").strip().lower()
        if profile_dtype and profile_dtype != "auto":
            return profile_dtype
        return (settings.VISION_DTYPE or "auto").strip().lower()

    def warm_profiles(self) -> List[str]:
        """
        Load weights for profiles with warm_on_start=true that are enabled and implemented.
        Failures are recorded in ``warm_errors`` (profile name -> message) without stopping other profiles.
        """
        self.warm_errors.clear()
        warmed: List[str] = []
        devices = settings.devices
        device = devices[0] if devices else settings.VISION_DEFAULT_DEVICE

        if not device.startswith("cuda"):
            logger.warning("[WARM] skipping CUDA model warmup (primary device is not CUDA)")
            return warmed

        for name, p in self.profiles.profiles.items():
            if not self._is_enabled(name) or not p.enabled or not p.warm_on_start:
                continue
            if p.kind not in ("embedding", "detect_open_vocab", "caption_frame", "vlm"):
                continue
            try:
                self._warm_profile_backend(p, device)
                warmed.append(name)
            except Exception as e:
                msg = str(e)
                logger.warning(f"[WARM] profile={name} kind={p.kind} err={msg}")
                self.warm_errors[name] = msg
        if self.osnet.enabled and self._is_enabled("embed_image"):
            # Load at start so its VRAM shows up before the first walkway frame
            # and a missing weights file is logged at boot, not on frame one.
            # Only where crop embeddings can run (a captioner-only host such as
            # the circe Qwen lane never loads it; the crop path loads lazily).
            self.osnet.warm(device)
        if self.adaface.enabled and self._is_enabled("embed_image"):
            self.adaface.warm(device)
        return warmed

    def model_status(self) -> Dict[str, Any]:
        """The models that ACTUALLY loaded (for /health and /ready).

        ``body_embedder``: per embedder slot, the requested id, the loaded id,
        and whether the loader fell back (SigLIP2 -> SigLIP v1 today).
        ``osnet_shadow``, ``adaface_shadow``: app/osnet_shadow.py ShadowModel's status.
        """
        body = {
            f"{k.profile}@{k.device}": dict(v) for k, v in sorted(
                self.models.embedder_status.items(), key=lambda kv: (kv[0].profile, kv[0].device))
        }
        return {"body_embedder": body, "osnet_shadow": self.osnet.status(),
                "adaface_shadow": self.adaface.status()}

    def _warm_profile_backend(self, p: ProfileDef, device: str) -> None:
        dtype = self._resolve_dtype(p)
        if p.kind == "embedding":
            model_id = (
                p.model_id if p.model_id and not p.model_id.startswith("REPLACE_ME") else self.DEFAULT_EMBED_MODEL
            )
            self.models.load_siglip_image_embedder(
                profile_name=p.name,
                device=device,
                dtype=dtype,
                model_id=model_id,
                fallback_model_id=self.DEFAULT_EMBED_FALLBACK,
            )
        elif p.kind == "detect_open_vocab":
            model_id = (
                p.model_id if p.model_id and not p.model_id.startswith("REPLACE_ME") else self.DEFAULT_GDINO_MODEL
            )
            self.models.load_grounding_dino(
                profile_name=p.name,
                device=device,
                dtype=dtype,
                model_id=model_id,
            )
        elif p.kind == "caption_frame":
            model_id = settings.VISION_VLM_MODEL_ID
            if p.model_id and not p.model_id.startswith("REPLACE_ME"):
                model_id = p.model_id
            self.models.load_vlm_captioner(
                profile_name=p.name,
                device=device,
                dtype=dtype,
                model_id=model_id,
                qwen_min_pixels=settings.VISION_VLM_QWEN_MIN_PIXELS,
                qwen_max_pixels=settings.VISION_VLM_QWEN_MAX_PIXELS,
            )
        elif p.kind == "vlm":
            # Same loader as caption_frame (both are "a VLM, generic
            # transformers Vision2Seq/BLIP prompting" -- see
            # _run_vlm_vqa/_run_caption_frame) -- keyed by this profile's own
            # `p.name` ("vlm_vqa"), same per-profile caching convention every
            # other kind above uses, so it loads as its own resident model
            # rather than silently sharing vlm_caption's. `vlm_vqa` ships
            # with `warm_on_start: false`, so this branch is currently dead
            # code -- reachable only if BOTH gates in `warm_profiles()`'s own
            # loop agree: `p.warm_on_start` (this one) AND `p.kind` being in
            # that loop's own separate kind-allowlist tuple (review finding,
            # 2026-08-21: "vlm" was missing from that tuple too, so flipping
            # warm_on_start alone would silently still not warm this profile
            # -- fixed there in the same patch as this branch, not a second
            # thing left for later). Real requests already lazy-load via
            # `_run_vlm_vqa`'s own `load_vlm_captioner` call regardless of
            # whether this warm path ever runs.
            model_id = settings.VISION_VLM_MODEL_ID
            if p.model_id and not p.model_id.startswith("REPLACE_ME"):
                model_id = p.model_id
            self.models.load_vlm_captioner(
                profile_name=p.name,
                device=device,
                dtype=dtype,
                model_id=model_id,
                qwen_min_pixels=settings.VISION_VLM_QWEN_MIN_PIXELS,
                qwen_max_pixels=settings.VISION_VLM_QWEN_MAX_PIXELS,
            )

    def execute(self, task: VisionTask, device: str) -> VisionResult:
        t0 = time.time()
        warnings: List[str] = []

        target = self.profiles.resolve_target(task.task_type)
        request = self._request_with_stream_id(task)

        try:
            if self.profiles.is_pipeline(target):
                if not self._is_enabled(target):
                    return VisionResult(
                        corr_id=task.corr_id,
                        ok=False,
                        task_type=task.task_type,
                        device=device,
                        error=f"pipeline disabled: {target}",
                        inputs=merge_result_inputs(task.request, task.meta),
                        meta={"error_code": "pipeline_disabled"},
                    )
                artifacts = self._run_pipeline(self.profiles.get_pipeline(target), request, device, warnings)
            else:
                if not self._is_enabled(target):
                    return VisionResult(
                        corr_id=task.corr_id,
                        ok=False,
                        task_type=task.task_type,
                        device=device,
                        error=f"profile disabled: {target}",
                        inputs=merge_result_inputs(task.request, task.meta),
                        meta={"error_code": "profile_disabled"},
                    )
                artifacts = self._run_profile(self.profiles.get_profile(target), request, device, warnings)

        except KeyError:
            return VisionResult(
                corr_id=task.corr_id,
                ok=False,
                task_type=task.task_type,
                device=device,
                error=f"unknown task/profile: {target}",
                inputs=merge_result_inputs(task.request, task.meta),
                meta={"error_code": "unknown_task"},
            )
        except FileNotFoundError as e:
            return VisionResult(
                corr_id=task.corr_id,
                ok=False,
                task_type=task.task_type,
                device=device,
                error=str(e),
                warnings=warnings,
                inputs=merge_result_inputs(task.request, task.meta),
                meta={"error_code": "image_not_found"},
            )
        except ValueError as e:
            msg = str(e)
            code = "missing_image_path" if "image_path" in msg else "request_validation"
            return VisionResult(
                corr_id=task.corr_id,
                ok=False,
                task_type=task.task_type,
                device=device,
                error=msg,
                warnings=warnings,
                inputs=merge_result_inputs(task.request, task.meta),
                meta={"error_code": code},
            )
        except Exception as e:
            msg = str(e)
            lower = msg.lower()
            code = "cuda_oom" if "out of memory" in lower else "inference_error"
            return VisionResult(
                corr_id=task.corr_id,
                ok=False,
                task_type=task.task_type,
                device=device,
                error=msg,
                warnings=warnings,
                inputs=merge_result_inputs(task.request, task.meta),
                meta={"error_code": code},
            )

        dt = time.time() - t0
        meta = dict(task.meta or {})
        meta.update({"latency_s": round(dt, 3)})

        return VisionResult(
            corr_id=task.corr_id,
            ok=True,
            task_type=task.task_type,
            device=device,
            artifacts=artifacts,
            inputs=merge_result_inputs(task.request, task.meta),
            warnings=warnings,
            meta=meta,
        )

    @staticmethod
    def _request_with_stream_id(task: VisionTask) -> Dict[str, Any]:
        """The router carries stream_id in task meta, not the request, but
        crop embeddings need it to look up the camera's zones (the patio rule
        is per camera). Meta wins on a collision, same as merge_result_inputs,
        so the zone lookup keys on the router's own view of the stream."""
        request = dict(task.request or {})
        meta_stream = (task.meta or {}).get("stream_id")
        if meta_stream:
            request["stream_id"] = str(meta_stream)
        # The router's tier (baseline | triggered) gates crop thumbnails.
        meta_tier = (task.meta or {}).get("dispatch_tier")
        if meta_tier and not request.get("dispatch_tier"):
            request["dispatch_tier"] = str(meta_tier)
        return request

    def _run_pipeline(
        self,
        pipe: PipelineDef,
        request: Dict[str, Any],
        device: str,
        warnings: List[str],
    ) -> Dict[str, Any]:
        if not pipe.enabled:
            raise RuntimeError(f"pipeline not enabled: {pipe.name}")

        out: Dict[str, Any] = {"pipeline": pipe.name, "steps": [], "artifacts": {}}
        merged_artifacts = {}
        fingerprints: Dict[str, str] = {}

        for step in pipe.steps:
            if step.when and not _safe_when(step.when, request):
                continue

            if not self._is_enabled(step.use):
                warnings.append(f"step profile disabled: {step.use}")
                continue

            p = self.profiles.get_profile(step.use)
            if not p.enabled:
                warnings.append(f"step profile not enabled in config: {step.use}")
                continue

            artifacts = self._run_profile(p, request, device, warnings)
            out["steps"].append({"use": step.use, "kind": p.kind})
            out["artifacts"][step.use] = artifacts

            # Merge fields for the consolidated artifact
            if isinstance(artifacts, dict):
                merged_artifacts.update(artifacts)
                mid = artifacts.get("model_id")
                if mid:
                    fingerprints[step.use] = str(mid)

        if fingerprints:
            merged_artifacts["_fingerprints"] = fingerprints

        # For retina_fast or other pipelines, we return the merged result as the top-level artifact content
        # preserving key metadata
        return merged_artifacts

    def _run_profile(
        self,
        p: ProfileDef,
        request: Dict[str, Any],
        device: str,
        warnings: List[str],
    ) -> Dict[str, Any]:
        if p.kind == "embedding":
            return self._run_embedding_siglip(p, request, device)

        if p.kind == "detect_open_vocab":
            return self._run_detect_grounding_dino(p, request, device)

        if p.kind == "caption_frame":
            return self._run_caption_frame(p, request, device, warnings)

        if p.kind == "vlm":
            return self._run_vlm_vqa(p, request, device, warnings)

        if p.kind == "identity":
            return self._run_identity_face(p, request, device, warnings)

        # Everything else remains contract-only for now (no fake inference).
        warnings.append(f"kind not implemented yet: {p.kind}")
        return {
            "configured": True,
            "implemented": False,
            "kind": p.kind,
            "backend": p.backend,
            "model_id": p.model_id,
            "device": device,
            "params": p.params,
        }

    # ------------------------
    # Real embedding (SigLIP2)
    # ------------------------
    def _load_embedder(self, p: ProfileDef, device: str):
        model_id = p.model_id if p.model_id and not p.model_id.startswith("REPLACE_ME") else self.DEFAULT_EMBED_MODEL
        dtype = self._resolve_dtype(p)
        model, processor = self.models.load_siglip_image_embedder(
            profile_name=p.name,
            device=device,
            dtype=dtype,
            model_id=model_id,
            fallback_model_id=self.DEFAULT_EMBED_FALLBACK,
        )
        return model, processor, model_id

    def _embed_images(self, model: Any, processor: Any, images: List[Image.Image], device: str) -> np.ndarray:
        """One forward pass over a batch of images -> (N, D) float array, un-normalized."""
        inputs = processor(images=images, return_tensors="pt")
        inputs = self._cast_inputs_to_model_dtype(inputs, model, device)

        with torch.inference_mode():
            if hasattr(model, "get_image_features"):
                feats = model.get_image_features(**inputs)
            else:
                out = model(**inputs)
                feats = getattr(out, "pooler_output", None)
                if feats is None:
                    # fallback: CLS token
                    feats = out.last_hidden_state[:, 0, :]
        return feats.detach().float().cpu().numpy()

    def _run_embedding_siglip(self, p: ProfileDef, request: Dict[str, Any], device: str) -> Dict[str, Any]:
        img = _load_image_from_request(request)

        model, processor, model_id = self._load_embedder(p, device)

        vec = self._embed_images(model, processor, [img], device)[0]

        if bool(p.params.get("normalize", True)):
            n = np.linalg.norm(vec) + 1e-12
            vec = vec / n

        # Store as .npy
        seed = f"{request.get('image_path') or request.get('frame_path')}|{model_id}"
        h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
        out_path = self.artifacts_dir / "embeddings"
        npy_path = out_path / f"{p.name}_{h}.npy"
        filed = _files_results(request)
        if filed:
            out_path.mkdir(parents=True, exist_ok=True)
            np.save(str(npy_path), vec)

        ref = f"emb:{p.name}:{h}"
        return {
            "configured": True,
            "implemented": True,
            "kind": "embedding",
            "model_id": model_id,
            "device": device,
            "embedding": {
                "ref": ref,
                "path": str(npy_path) if filed else "",
                "dim": int(vec.shape[0]),
                # 2026-08-19 (P2 wire-contract patch, orion/schemas/vision.py
                # VisionEmbedding.vector): inlined so a bus consumer can score
                # this vector without a filesystem seam into this service's
                # own model-cache volume. `vec` is already L2-normalized above
                # when normalize=true (the profile default) -- consumers doing
                # cosine similarity get a real unit vector, not a raw one.
                "vector": [float(x) for x in vec.tolist()],
            }
        }

    # -----------------------------------
    # Real identity hypothesis (face detect + embed + gallery match)
    # -----------------------------------
    def _run_identity_face(
        self, p: ProfileDef, request: Dict[str, Any], device: str, warnings: List[str]
    ) -> Dict[str, Any]:
        """docs/superpowers/specs/2026-08-21-seeing-juniper-identity-and-
        situated-observation-design.md section 4. Returns hypotheses, never
        labels -- see app/identity_gallery.py's own docstring for the
        non-negotiables this enforces (one enrolled subject, gallery does
        not grow at runtime, non-matches never stored, `unsure` must stay
        reachable via a real three-band classification, not a binary
        match/no-match).

        Runs MTCNN directly on the full frame rather than cropping a
        GroundingDINO "person" box first, as the design doc's prose
        describes -- runner.py's pipeline steps do not currently pass one
        step's artifacts into the next step's request (`_run_pipeline`
        hands every step the SAME original request dict), and building
        that plumbing is separate, larger, riskier work than this patch's
        scope. MTCNN already does its own face localization on a full
        image without needing a person crop first, so this is a real
        simplification, not a shortcut that silently drops functionality.
        """
        from .identity_gallery import load_gallery_embedding, match_embedding

        img = _load_image_from_request(request)

        dtype = self._resolve_dtype(p)
        model, mtcnn = self.models.load_face_identity_models(
            profile_name=p.name, device=device, dtype=dtype, torch_home=settings.MODEL_CACHE_DIR
        )

        match_threshold = float(p.params.get("match_threshold", 0.35))
        probable_threshold = float(p.params.get("probable_threshold", 0.55))
        # Patch 0 junk floor (room-arrival design 2026-11-03 / issue #4537):
        # drop texture "faces" before gallery scoring so possible/probable
        # mean a real face again. Defaults match orion.vision.face_junk.
        from orion.vision.face_junk import (
            DEFAULT_MIN_DETECT_CONFIDENCE,
            DEFAULT_MIN_SIDE_PX,
            is_junk_face,
        )

        min_detect_confidence = float(p.params.get("min_detect_confidence", DEFAULT_MIN_DETECT_CONFIDENCE))
        min_face_side_px = float(p.params.get("min_face_side_px", DEFAULT_MIN_SIDE_PX))
        # Reinterpreted from this profile's original design (a candidate
        # gallery size) -- the gallery is now capped at exactly one
        # enrolled subject by contract, so this instead bounds how many
        # DETECTED FACES in one frame get an identity hypothesis each.
        max_faces = int(p.params.get("max_candidates", 5))

        enrolled_subject = settings.IDENTITY_ENROLLED_SUBJECT
        gallery_embedding = load_gallery_embedding(settings.IDENTITY_GALLERY_DIR, enrolled_subject)
        if gallery_embedding is None:
            warnings.append("identity_gallery_not_enrolled")

        # detect + extract is exactly what mtcnn(img) runs with keep_all=True, split so the face
        # boxes are kept: face_frames saves each face at the source resolution from them.
        boxes, probs = mtcnn.detect(img)
        faces = mtcnn.extract(img, boxes, None) if boxes is not None else None
        candidates: List[Dict[str, Any]] = []
        kept_boxes: List[List[float]] = []
        junk_dropped = 0

        if faces is not None:
            # keep_all=True (model_manager.py's construction) always stacks
            # detections into a 4D (N, 3, H, W) tensor, even for a single
            # face -- no 3D single-face case to unwrap here.
            probs = list(probs)
            # Sort by detection confidence descending before truncating to
            # max_faces (review finding, 2026-08-26): MTCNN's own return
            # order is not confidence-ordered, so a plain faces[:max_faces]
            # could silently drop the enrolled subject's own face in a
            # crowded frame in favor of lower-confidence detections that
            # merely came first.
            order = sorted(range(len(probs)), key=lambda i: (probs[i] if probs[i] is not None else -1.0), reverse=True)
            # Apply the junk floor before the max_faces cut so a high-confidence
            # real face is not displaced by earlier junk detections.
            kept_order: List[int] = []
            for i in order:
                box = boxes[i] if boxes is not None else None
                box_list = [float(v) for v in box] if box is not None else None
                detect_prob = probs[i] if i < len(probs) else None
                if is_junk_face(
                    detect_confidence=None if detect_prob is None else float(detect_prob),
                    box_xyxy=box_list,
                    min_detect_confidence=min_detect_confidence,
                    min_side_px=min_face_side_px,
                ):
                    junk_dropped += 1
                    continue
                kept_order.append(i)
                if len(kept_order) >= max_faces:
                    break
            order = kept_order
            if not order:
                faces = None
            else:
                faces = faces[order]
                probs = [probs[i] for i in order]
                kept_boxes = [[float(v) for v in boxes[i]] for i in order]
            if faces is not None:
                if device.startswith("cuda"):
                    # Must match the embedder's own resident dtype (now
                    # dtype-aware per the review finding above) -- a plain
                    # fp32 tensor against fp16 weights raises a dtype
                    # mismatch, unlike the fp32-only path this replaces.
                    model_dtype = next(model.parameters()).dtype
                    faces = faces.to(device=device, dtype=model_dtype)
                with torch.inference_mode():
                    embeddings = model(faces)
                embeddings_np = embeddings.detach().float().cpu().numpy()

                for i in range(embeddings_np.shape[0]):
                    result = match_embedding(
                        embeddings_np[i],
                        gallery_embedding,
                        subject=enrolled_subject,
                        match_threshold=match_threshold,
                        probable_threshold=probable_threshold,
                    )
                    detect_prob = probs[i] if i < len(probs) else None
                    candidates.append(
                        {
                            **result,
                            "detect_confidence": round(float(detect_prob), 4) if detect_prob is not None else None,
                        }
                    )
        if junk_dropped:
            warnings.append(f"junk_faces_dropped:{junk_dropped}")
        if faces is None and not candidates:
            warnings.append("no_face_detected")

        if candidates:
            # Keep this frame: the camera buffer rolls over in ~65 s, and re-enrollment and
            # sighting audits need the frames behind face matches and misses. Never fails the check.
            try:
                store = _face_frame_store()
                if store is not None:
                    store.save(str(request.get("stream_id") or request.get("camera_id") or "unknown"), img, {
                        "candidates": candidates,
                        "face_boxes": kept_boxes,      # in source_size pixels, not the shrunk saved frame
                        "source_size": list(img.size),
                        "image_source": request.get("image_source") or "stream_frame",
                        "enrolled_subject": enrolled_subject,
                        "image_path": request.get("image_path") or request.get("frame_path"),
                        "match_threshold": match_threshold,
                        "probable_threshold": probable_threshold,
                    })
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"face_frame_save_failed:{type(exc).__name__}")

        return {
            "configured": True,
            "implemented": True,
            "kind": "identity",
            "model_id": "facenet-pytorch/vggface2",
            "device": device,
            "identities": {
                "candidates": candidates,
                "enrolled_subject": enrolled_subject,
                "gallery_enrolled": gallery_embedding is not None,
            },
        }

    # -----------------------------------
    # Real open-vocab detect (GroundingDINO)
    # -----------------------------------
    def _run_detect_grounding_dino(self, p: ProfileDef, request: Dict[str, Any], device: str) -> Dict[str, Any]:
        img = _load_image_from_request(request)

        model_id = p.model_id if p.model_id and not p.model_id.startswith("REPLACE_ME") else self.DEFAULT_GDINO_MODEL
        dtype = self._resolve_dtype(p)

        # Prompts:
        prompts = request.get("prompts")
        if not prompts:
            prompts = p.params.get("default_prompts") or []
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = [str(x).strip() for x in (prompts or []) if str(x).strip()]
        if not prompts:
            prompts = ["person", "face", "phone", "screen", "door", "package"]

        # GroundingDINO wants a caption-like string; dot-separated works well.
        text = " . ".join(prompts)
        if not text.endswith("."):
            text = text + " ."

        # `score_threshold` is the historical spelling in vision_profiles.yaml and
        # was silently ignored; honour it as an alias so the documented knob works.
        # Per-stream, per-label cut-offs (app/box_thresholds.py): the detector
        # runs at the lowest cut-off that applies, then each box must reach its
        # own label's. box_th stays this stream's default (reported as before).
        thresholds = resolve_box_thresholds(p.params, request.get("stream_id"))
        box_th = thresholds.default
        detect_th = thresholds.floor
        text_th = float(p.params.get("text_threshold", 0.25))
        max_det = int(p.params.get("max_detections", 30))
        nms_iou = float(p.params.get("nms_iou", 0.6))

        model, processor = self.models.load_grounding_dino(
            profile_name=p.name,
            device=device,
            dtype=dtype,
            model_id=model_id,
        )

        def _cast(inputs: Dict[str, Any]) -> Dict[str, Any]:
            return self._cast_inputs_to_model_dtype(inputs, model, device)

        def _detect(images: List[Any]) -> List[List[Dict[str, Any]]]:
            raw = detect_images(model, processor, images, text, detect_th, text_th, device, _cast)
            return [apply_box_thresholds(objs, thresholds) for objs in raw]

        t_full = time.perf_counter()
        objects = _detect([img])[0]
        full_s = time.perf_counter() - t_full

        # Tiled full-resolution pass (walkway only: the router sets
        # request.detect_tiles on at most one frame per tiled_detect
        # interval). Geometry comes from this profile's tile_* params.
        tiling_stats = None
        if tiling_requested(request):
            tiling_stats = {"full_frame_s": round(full_s, 3)}
            tp = tiling_params(p.params, request)
            min_short = int(p.params.get("tile_min_short_side_px", 1200))
            if min(img.width, img.height) < min_short:
                tiling_stats["skipped"] = f"short_side<{min_short}"
            else:
                tiles = tile_layout(img.width, img.height, tp["grid"], tp["overlap"], tp["region"])
                crops = [img.crop(t.as_box()) for t in tiles]
                t_tiles = time.perf_counter()
                budget = tp["time_budget_s"]
                if tp["batch"]:
                    per_tile = _detect(crops)
                else:
                    # Sequential, with a wall-clock budget: once the tiles
                    # have used it up, the rest are skipped so a slow GPU
                    # moment cannot push the task past the router timeout.
                    per_tile = []
                    for c in crops:
                        if budget > 0 and per_tile and time.perf_counter() - t_tiles >= budget:
                            break
                        per_tile.append(_detect([c])[0])
                tiles_s = time.perf_counter() - t_tiles
                tile_objs = [
                    to_frame_coords(o, t, img.width, img.height)
                    for t, objs in zip(tiles, per_tile)
                    for o in objs
                ]
                full_count = len(objects)
                objects = merge_tiled_detections(
                    objects if tp["include_full_frame"] else [],
                    tile_objs,
                    nms_iou,
                    tp["contain_frac"],
                    tp["seam_merge_frac"],
                )
                tiling_stats.update({
                    "tiles": len(tiles),
                    "tiles_run": len(per_tile),
                    "grid": tp["grid"],
                    "tiles_s": round(tiles_s, 3),
                    "batched": tp["batch"],
                    "full_frame_raw": full_count,
                    "tile_raw": len(tile_objs),
                    "merged": len(objects),
                })
                logger.info(
                    f"[DETECT_TILES] stream={request.get('stream_id')} tiles={len(per_tile)}/{len(tiles)} "
                    f"full_s={full_s:.3f} tiles_s={tiles_s:.3f} full_raw={full_count} "
                    f"tile_raw={len(tile_objs)} merged={len(objects)}"
                )

        # Suppress duplicate boxes before capping, so the cap spends its budget
        # on distinct objects rather than on six views of the same desk.
        # (A tiled merge is already NMS-ed; running it again is a no-op.)
        raw_count = (
            tiling_stats["full_frame_raw"] + tiling_stats["tile_raw"]
            if tiling_stats and "tile_raw" in tiling_stats
            else len(objects)
        )
        # Per-camera size floor (cam0: a desk photo of two people read as two
        # tiny `person` boxes). See detections.drop_undersized.
        floors = p.params.get("min_box_long_side_frac_by_stream") or {}
        size_floor = floors.get(str(request.get("stream_id") or "")) if isinstance(floors, dict) else None
        objects, undersized_dropped = drop_undersized(objects, size_floor or {}, img.width, img.height)
        objects = nms(objects, nms_iou)
        objects = cap_by_score(objects, max_det)
        if raw_count != len(objects):
            logger.debug(
                f"[DETECT] profile={p.name} raw={raw_count} undersized_dropped={undersized_dropped} "
                f"after_nms_and_cap={len(objects)} nms_iou={nms_iou} max_det={max_det}"
            )

        crop_stats = None
        if request.get("want_crop_embeddings") is True and objects:
            try:
                # detect_th: every box that survived its own label's cut-off
                # is eligible for a crop (equal to box_th when no label is lower).
                crop_stats = self._attach_crop_embeddings(p, objects, img, request, device, detect_th)
            except Exception as exc:
                # A crop-embedding failure must not cost the detection or the
                # whole-frame embedding. Strip any partial vectors.
                logger.warning(f"[CROP] crop embeddings failed, detections kept: {exc}")
                for o in objects:
                    for k in CROP_KEYS:
                        o.pop(k, None)
                crop_stats = {"error": 1, "error_detail": str(exc)[:200]}

        # Store as JSON artifact
        seed = f"{request.get('image_path') or request.get('frame_path')}|{model_id}|{text}"
        h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]

        out_path = self.artifacts_dir / "detections"
        json_path = out_path / f"{p.name}_{h}.json"

        payload = {
            "profile": p.name,
            "model_id": model_id,
            "prompts": prompts,
            "box_threshold": box_th,
            "box_threshold_by_label": dict(thresholds.by_label),
            "text_threshold": text_th,
            "nms_iou": nms_iou,
            "max_detections": max_det,
            "undersized_dropped": undersized_dropped,
            # Crop vectors ride the bus inline (VisionObject.embedding); the
            # on-disk debug copy keeps the ref only, not a second vector store.
            "objects": [{k: v for k, v in o.items() if k not in VECTOR_KEYS}
                        for o in objects],
        }
        filed = _files_results(request)
        if filed:
            out_path.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "configured": True,
            "implemented": True,
            "kind": "detect_open_vocab",
            "model_id": model_id,
            "device": device,
            "prompts": prompts,
            "objects": objects,
            "artifact_path": str(json_path) if filed else "",
            # Boxes are in this image's pixel space; consumers that map a box
            # to a zone (orion-vision-window's crop observation) need both.
            "frame_width": int(img.width),
            "frame_height": int(img.height),
            **({"crop_embeddings": crop_stats} if crop_stats is not None else {}),
            **({"detect_tiles": tiling_stats} if tiling_stats is not None else {}),
        }

    def _attach_crop_embeddings(
        self,
        p: ProfileDef,
        objects: List[Dict[str, Any]],
        img: Image.Image,
        request: Dict[str, Any],
        device: str,
        box_th: float,
    ) -> Dict[str, int]:
        """Walkway individuals (idea 1): zone every tracked-label box and embed
        the crops a zone allows, in one batched forward pass on the already-
        warm SigLIP embedder. Patio and zones-unknown boxes are never cropped.
        See app/crop_embeddings.py for the privacy rule."""
        embed_profile_name = str(p.params.get("crop_embed_profile") or "embed_image")
        embed_profile = self.profiles.get_profile(embed_profile_name)
        if not embed_profile.enabled or not self._is_enabled(embed_profile_name):
            raise RuntimeError(f"crop embed profile disabled: {embed_profile_name}")

        def _embed(crops: List[Image.Image]) -> np.ndarray:
            model, processor, _model_id = self._load_embedder(embed_profile, device)
            return self._embed_images(model, processor, crops, device)

        # Read after the embedder ran (it loads lazily inside _embed), so a frame
        # with nothing to embed never forces a load.
        def body_model_id() -> Optional[str]:
            return self.models.loaded_embedder_id(embed_profile.name, device)

        osnet_fn = self.osnet.embed_fn(device)

        embed_model_id = (
            embed_profile.model_id
            if embed_profile.model_id and not embed_profile.model_id.startswith("REPLACE_ME")
            else self.DEFAULT_EMBED_MODEL
        )
        min_score = request.get("crop_embedding_min_score")
        if min_score is None:
            min_score = p.params.get("crop_embedding_min_score")
        min_score = float(box_th if min_score is None else min_score)
        thumb_store = _thumb_store()
        face_fn = adaface_fn = None
        if request.get("want_crop_faces") is True:
            face_fn = self._crop_face_fn(p, device)
            adaface_fn = self.adaface.face_fn(device)
        return attach_crop_embeddings(
            objects,
            img,
            request=request,
            params=p.params,
            embed_fn=_embed,
            zones_by_stream=load_zones_fail_closed(),
            model_id=embed_model_id,
            embed_profile=embed_profile_name,
            min_score=min_score,
            thumb_fn=thumb_store.put if thumb_store is not None else None,
            thumb_limiter=_THUMB_LIMITER,
            face_fn=face_fn,
            face_thumb_limiter=_FACE_THUMB_LIMITER,
            body_model_id=body_model_id,
            osnet_fn=osnet_fn,
            osnet_model_id=OSNET_MODEL_ID,
            adaface_fn=adaface_fn,
            adaface_model_id=ADAFACE_MODEL_ID,
            full_crop_fn=thumb_store.put_full if thumb_store is not None else None,
            full_crop_streams=settings.full_crop_streams,
            whereabouts=_WHEREABOUTS,
        )

    def _crop_face_fn(self, p: ProfileDef, device: str):
        """Faces inside walkway person crops, on the identity_face profile's
        own MTCNN + InceptionResnetV1 (same model-manager cache slot when the
        detect task runs on the same device as identity_face; another device
        loads its own copy). Returns None (no faces this request) when that
        profile is disabled. Never reads or writes Juniper's enrolled gallery:
        the vector goes to the individuals reducer, not to identity matching.
        """
        face_profile_name = str(p.params.get("crop_face_profile") or "identity_face")
        try:
            face_profile = self.profiles.get_profile(face_profile_name)
        except Exception as exc:
            logger.warning(f"[CROP] crop face profile missing name={face_profile_name}: {exc}")
            return None
        if not face_profile.enabled or not self._is_enabled(face_profile_name):
            return None
        min_prob = float(p.params.get("crop_face_min_prob", 0.95))
        min_side = float(p.params.get("crop_face_min_side_px", 40))
        dtype = self._resolve_dtype(face_profile)

        def _faces(crops: List[Image.Image]) -> List[Optional[Tuple[List[float], float, Image.Image]]]:
            model, mtcnn = self.models.load_face_identity_models(
                profile_name=face_profile.name, device=device, dtype=dtype, torch_home=settings.MODEL_CACHE_DIR
            )
            return crop_faces(crops, mtcnn=mtcnn, model=model, device=device,
                              min_prob=min_prob, min_side_px=min_side)

        return _faces

    # ------------------------
    # Real Captioning (VLM)
    # ------------------------
    def _generate_vlm_text(
        self,
        model: Any,
        processor: Any,
        img: Image.Image,
        text_prompt: Optional[str],
        model_id: str,
        device: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Shared build-inputs / generate / decode path for both
        ``_run_caption_frame`` and ``_run_vlm_vqa`` -- the only real
        difference between a caption call and a VQA call is which text goes
        in, so both call this instead of duplicating the transformers
        plumbing.

        The one thing that genuinely differs by model family is *how* that
        plumbing works: BLIP/BLIP2 take ``processor(images=, text=)``
        directly and their full decoded output is already just the answer.
        Qwen2-VL/Qwen2.5-VL (``is_chat_template_vlm``) expect the prompt
        wrapped via ``apply_chat_template`` and echo the whole templated
        prompt back in ``generate()``'s output -- decoding the full sequence
        and string-matching a prefix off it (as the BLIP path safely can)
        is not reliable against a chat template's special tokens, so this
        slices the reply by the real input token length instead, the
        standard Qwen2-VL usage pattern.

        ``text_prompt=None`` on the plain path means unconditional generation
        (the processor gets only the image), which is how a BLIP captioner is
        meant to be called -- see ``vlm_family.caption_prompt_for``.
        """
        if is_chat_template_vlm(model_id):
            if not text_prompt:
                raise ValueError("chat-template VLM requires a text prompt")
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text_prompt}],
            }]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[chat_text], images=[img], return_tensors="pt")
        elif text_prompt:
            inputs = processor(images=img, text=text_prompt, return_tensors="pt")
        else:
            inputs = processor(images=img, return_tensors="pt")

        inputs = self._cast_inputs_to_model_dtype(inputs, model, device)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=(temperature > 0)
            )

        if is_chat_template_vlm(model_id):
            input_len = inputs["input_ids"].shape[1]
            trimmed = [out[input_len:] for out in generated_ids]
            return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def _run_caption_frame(
        self,
        p: ProfileDef,
        request: Dict[str, Any],
        device: str,
        warnings: List[str],
    ) -> Dict[str, Any]:
        # Use env defaults if not specified in profile
        model_id = settings.VISION_VLM_MODEL_ID
        if p.model_id and not p.model_id.startswith("REPLACE_ME"):
            model_id = p.model_id

        # request.caption_prompt (walkway: people/animals/vehicles only) replaces
        # the default on instruction-tuned VLMs only; see resolve_caption_prompt.
        text_prompt, prompt_warning = resolve_caption_prompt(model_id, request)
        if prompt_warning:
            warnings.append(prompt_warning)
            # The caller asked a question this model cannot follow (e.g. the
            # qwen lane drifted back to BLIP). Answering with the model's own
            # unprompted caption is exactly the walkway failure this prompt
            # exists to prevent: no caption, with the reason.
            return {
                "configured": True,
                "implemented": True,
                "kind": "caption_frame",
                "model_id": model_id,
                "device": device,
                "caption": {"text": "", "confidence": 0.0, "rejected_reason": "caller_prompt_unsupported"},
            }

        img = _load_image_from_request(request)
        # Walkway: caption the detector's boxes, not the whole 2560x1920 frame
        # shrunk to ~1 MP (app/caption_crop.py has the 2026-10-16 incident).
        img, crop_box = crop_for_caption(img, request)
        dtype = self._resolve_dtype(p)

        model, processor = self.models.load_vlm_captioner(
            profile_name=p.name,
            device=device,
            dtype=dtype,
            model_id=model_id,
            qwen_min_pixels=settings.VISION_VLM_QWEN_MIN_PIXELS,
            qwen_max_pixels=settings.VISION_VLM_QWEN_MAX_PIXELS,
        )

        if text_prompt is None and "blip" not in model_id.lower():
            # Unknown family: sent no prompt like BLIP. Instruction-tuned
            # models outside vlm_family's allowlist (LLaVA, Florence-2) may
            # need one -- add their markers to vlm_family when one ships.
            logger.warning(f"caption_frame: unrecognized VLM family {model_id!r}; captioning with no prompt")
        max_tokens = settings.VISION_VLM_MAX_TOKENS
        temperature = settings.VISION_VLM_TEMPERATURE

        generated_text = self._generate_vlm_text(
            model, processor, img, text_prompt, model_id, device, max_tokens, temperature
        )

        # Case-insensitive prefix strip -- see strip_echoed_prompt_prefix's
        # own docstring for why the plain str.replace() this used to be
        # silently failed to strip a lowercased echo of a mixed-case prompt.
        # For a chat-template model this is already a no-op safety net --
        # _generate_vlm_text already trimmed the reply by input token length.
        cleaned = (
            strip_echoed_prompt_prefix(generated_text, prompt=text_prompt)
            if text_prompt
            else (generated_text or "").strip()
        )
        if matches_null_answer(cleaned, request.get("caption_null_answers")):
            # The model said the agreed "nothing here" sentence: no caption,
            # recorded as a rejection with its reason, never a caption at 1.0.
            caption_text, ok, reason = None, False, "null_answer"
        else:
            caption_text, ok, reason = sanitize_caption(cleaned, prompt=text_prompt or CAPTION_PROMPT)
        if not ok:
            warnings.append(f"caption_rejected:{reason}")
            # The model's own words, so a rejection streak can be read back
            # (2026-10-16: 24/24 walkway "null_answer"s left no trace of what
            # the model actually said or what it was shown).
            # Caller-prompted tasks only (walkway); cam0 BLIP rejections stay quiet.
            if request.get("caption_prompt"):
                logger.info(
                    "caption_frame rejected reason={} crop_box={} raw={!r}",
                    reason, crop_box, (generated_text or "")[:200],
                )
            # A rejected caption is published as rejected, never as an empty
            # string at full confidence (what every cam0 artifact carried
            # before 2026-10-08, indistinguishable from a real result).
            caption = {"text": "", "confidence": 0.0, "rejected_reason": reason}
        else:
            caption = {"text": caption_text, "confidence": 1.0}  # Placeholder for accepted text

        return {
            "configured": True,
            "implemented": True,
            "kind": "caption_frame",
            "model_id": model_id,
            "device": device,
            "caption": caption,
            "crop_box": list(crop_box) if crop_box else None,
        }

    # ------------------------
    # Real VQA (VLM, caller-supplied question)
    # ------------------------
    def _run_vlm_vqa(
        self,
        p: ProfileDef,
        request: Dict[str, Any],
        device: str,
        warnings: List[str],
    ) -> Dict[str, Any]:
        """Movement/`look()`'s "active vision" primitive from
        docs/superpowers/specs/2026-08-12-perception-frontier-design.md --
        ``request.question`` is the caller's real question ("is that door
        open?"), not the fixed caption prompt. Same VLM family and
        prompt->generate->decode mechanics as ``_run_caption_frame`` (BLIP's
        "conditional generation" is exactly text-conditioned image
        description, which is what VQA is), deliberately not a separate
        code path -- the only real difference is which text goes in.

        Loads its own model under this profile's own name (``vlm_vqa``, kept
        separate from ``vlm_caption``'s), matching every other kind's
        per-profile caching convention above rather than special-casing a
        cross-profile share -- confirmed live before shipping that there is
        real VRAM headroom for a second small VLM instance (~4.2GB free of
        7.68GB on the P4 serving this host at the time of writing), not
        assumed.
        """
        question = str(request.get("question") or "").strip()
        if not question:
            raise ValueError("request.question is required for VQA (task_type=vqa)")

        img = _load_image_from_request(request)

        model_id = settings.VISION_VLM_MODEL_ID
        if p.model_id and not p.model_id.startswith("REPLACE_ME"):
            model_id = p.model_id

        dtype = self._resolve_dtype(p)

        model, processor = self.models.load_vlm_captioner(
            profile_name=p.name,
            device=device,
            dtype=dtype,
            model_id=model_id,
            qwen_min_pixels=settings.VISION_VLM_QWEN_MIN_PIXELS,
            qwen_max_pixels=settings.VISION_VLM_QWEN_MAX_PIXELS,
        )

        # This profile's own declared params, not the caption profile's
        # global settings.VISION_VLM_MAX_TOKENS/TEMPERATURE -- vlm_vqa's
        # config already declares its own max_tokens/temperature (see
        # config/vision_profiles.yaml) and answers have different length
        # needs than captions; falls back to the caption settings only if a
        # profile is somehow missing its own params.
        max_tokens = int(p.params.get("max_tokens", settings.VISION_VLM_MAX_TOKENS))
        temperature = float(p.params.get("temperature", settings.VISION_VLM_TEMPERATURE))

        generated_text = self._generate_vlm_text(
            model, processor, img, question, model_id, device, max_tokens, temperature
        )

        cleaned = strip_echoed_prompt_prefix(generated_text, prompt=question)
        answer_text, ok, reason = sanitize_answer(cleaned, question)
        if not ok:
            warnings.append(f"answer_rejected:{reason}")
            answer_text = ""
        # Same rule as captions: a rejected answer is never published at full
        # confidence.
        vqa_confidence = 1.0 if ok else 0.0

        return {
            "configured": True,
            "implemented": True,
            "kind": "vlm",
            "model_id": model_id,
            "device": device,
            "vqa": {
                "question": question,
                "answer": answer_text,
                "confidence": vqa_confidence,  # 1.0 is a placeholder for accepted text.
                **({} if ok else {"rejected_reason": reason}),
            },
        }
