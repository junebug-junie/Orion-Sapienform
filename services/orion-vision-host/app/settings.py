from __future__ import annotations

from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_csv(value: str) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    SERVICE_NAME: str = "vision-host"
    SERVICE_VERSION: str = "0.1.0"
    NODE_NAME: str = "athena"
    LOG_LEVEL: str = "INFO"

    # Bus
    ORION_BUS_ENABLED: bool = True
    ORION_BUS_ENFORCE_CATALOG: bool = False
    ORION_BUS_URL: str = "redis://localhost:6379/0"
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    HEARTBEAT_INTERVAL_SEC: float = 10.0

    # Channels
    CHANNEL_VISIONHOST_INTAKE: str = "orion:exec:request:VisionHostService"
    CHANNEL_VISIONHOST_REPLY_PREFIX: str = "orion:vision:reply"
    CHANNEL_VISIONHOST_PUB: str = "orion:vision:artifacts"
    # Off-switch for the artifact broadcast (main.py's _publish_artifact_
    # broadcast, fired unconditionally on every successful task otherwise).
    # Exists for a dedicated single-caller instance (e.g. the circe-qwen
    # lane) whose caller already gets its full result via the RPC reply and
    # has no consumer for the broadcast at all -- giving such a lane its own
    # CHANNEL_VISIONHOST_PUB value would register a bus channel with zero
    # real consumers, exactly the orphan class CLAUDE.md section 0A bans and
    # scripts/check_metric_lineage.py's orphan ratchet gate catches. Default
    # True preserves every existing deployment's behavior unchanged.
    VISION_ARTIFACT_BROADCAST_ENABLED: bool = True
    # Comma-separated stream_ids whose artifacts ARE broadcast even when
    # VISION_ARTIFACT_BROADCAST_ENABLED is false (main.py's
    # artifact_broadcast_allowed). The circe-qwen lane sets "walkway": the
    # frame router sends it walkway caption tasks, and orion-vision-window
    # reads their captions off the broadcast. An artifact with no stream_id
    # (orion-thought's dream re-observation) still never broadcasts. Empty =
    # no exceptions.
    VISION_ARTIFACT_BROADCAST_STREAMS: str = ""

    # Dedicated, single-consumer lane for identity_face results ONLY.
    # identity_face is deliberately excluded from CHANNEL_VISIONHOST_PUB's
    # general broadcast (should_broadcast_artifact in main.py) -- that
    # channel has multiple, generic, task-type-agnostic subscribers
    # (orion-vision-window, orion-vision-council per
    # orion/bus/channels.yaml) and identity data should not ride on a lane
    # any current or future subscriber gets by default. The one legitimate
    # consumer (orion-vision-window, for presence.subject + the window
    # evidence orion-vision-council reads) gets its own narrow channel
    # instead. Same "isolated INTAKE channel, real producer and consumer on
    # both ends" pattern already used elsewhere in this file/channels.yaml,
    # not a new precedent.
    CHANNEL_VISIONHOST_IDENTITY_PUB: str = "orion:vision:artifacts:identity"

    # Caches
    MODEL_CACHE_DIR: str = "/mnt/telemetry/models/vision"
    HF_HOME: str = "/mnt/telemetry/models/vision/hf"
    TRANSFORMERS_CACHE: str = "/mnt/telemetry/models/hf/transformers"

    # Profiles
    VISION_PROFILES_PATH: str = "/app/config/vision_profiles.yaml"
    VISION_ENABLED_PROFILES: str = "pipeline_retina_fast,retina_detect_open_vocab,embed_image,vlm_caption"

    # VLM / Captioning (default is ~2.7B BLIP-2; override for your VRAM — avoid 8B-class defaults on small GPUs)
    VISION_VLM_MODEL_ID: str = "Salesforce/blip2-opt-2.7b"
    VISION_VLM_MAX_TOKENS: int = 128
    VISION_VLM_TEMPERATURE: float = 0.4

    # Qwen2-VL/Qwen2.5-VL only (vlm_family.is_chat_template_vlm) -- BLIP/BLIP2
    # use fixed-size preprocessing and ignore these. Qwen's own "naive dynamic
    # resolution" processor scales visual-token count (and VRAM/compute) with
    # native input resolution; nothing upstream in this service resizes a
    # frame before it reaches the VLM (_load_image_from_request is a plain
    # Image.open().convert("RGB")). Defaults are the Qwen team's own
    # documented min_pixels/max_pixels (256*28*28 / 1280*28*28, ~0.2-1.0
    # megapixel) -- not guessed -- explicitly bounding what was otherwise an
    # unbounded-by-this-service input on a host that may have as little as a
    # few GB of free VRAM once other warm profiles are loaded (review
    # finding, 2026-08-25).
    VISION_VLM_QWEN_MIN_PIXELS: int = 200704
    VISION_VLM_QWEN_MAX_PIXELS: int = 1003520

    # Fresh-capture resolution (P1's "on-demand capture, bypassing window/
    # council" work -- docs/superpowers/specs/2026-08-12-perception-frontier-
    # design.md). Every athena retina writes its captured frames here
    # (services/orion-vision-retina's own FRAME_STORAGE_DIR default matches);
    # mounted read-only into this container (see docker-compose.yml). A
    # caller opts in per-request via `request.use_latest_frame: true`
    # instead of supplying `image_path` -- see _resolve_latest_frame_path.
    VISION_FRAMES_DIR: str = "/mnt/telemetry/vision/frames"

    # Multi-GPU scheduling
    VISION_DEVICE_STRATEGY: str = Field(default="best_free_vram", description="best_free_vram|fixed|round_robin")
    VISION_DEFAULT_DEVICE: str = "cuda:0"
    VISION_DEVICES: str = "cuda:0"
    VISION_PICK_GPU_METRIC: str = Field(default="free_vram_mb", description="free_vram_mb|free_fraction")

    # Runtime
    VISION_DTYPE: str = Field(default="auto", description="auto|fp16|bf16|fp32")
    VISION_TIMEOUT_S: int = 30

    # Concurrency / queueing
    VISION_MAX_INFLIGHT: int = 4
    VISION_MAX_INFLIGHT_PER_GPU: int = 1
    VISION_QUEUE_WHEN_BUSY: bool = True
    VISION_MAX_QUEUE: int = 200

    # VRAM pressure.
    #
    # These defaults were 3500/2200/1400 -- correct for the Tesla P100 16GB this
    # service was originally written for, and fatal on the Tesla P4 7.68GB that
    # replaced it when the P100 moved to circe (2026-08-21). app/gpu.py computes
    # `effective_free = free_mb - reserve_mb` and refuses below hard_floor, so
    # with ~3.2GB of warm resident models on the P4, 4191 - 3500 = 691 < 1400 was
    # unsatisfiable and the service refused every task for ~21 hours while
    # reporting healthy. A host with no .env override would have inherited that.
    # Re-derive against the RESIDENT footprint whenever a card changes.
    #
    # These defaults are gated by test_vram_budget_matches_env_example.py::
    # test_settings_defaults_match_env_example. That test was ADDED for this,
    # because the original comment here claimed coverage that did not exist:
    # the file only compared config/vision_profiles.yaml to .env_example, so
    # settings.py could (and did) carry 3500/2200/1400 while .env_example
    # carried 1200/1000/800 with the suite fully green -- including throughout
    # the 21-hour outage.
    VISION_VRAM_RESERVE_MB: int = 1200
    VISION_VRAM_SOFT_FLOOR_MB: int = 1000
    VISION_VRAM_HARD_FLOOR_MB: int = 800

    # Content-addressed frames from nodes with no shared filesystem.
    # Empty means this host can only read frames off its own disk, which is
    # correct for a single-machine deployment and wrong the moment a second
    # camera exists anywhere else.
    VISION_PERCEPT_STORE_URL: str = ""
    VISION_PERCEPT_STORE_TOKEN: str = ""
    VISION_PERCEPT_TIMEOUT_SEC: float = 10.0

    # Liveness alerting -- see app/liveness.py for why this exists.
    VISION_LIVENESS_ALERT_ENABLED: bool = True
    VISION_LIVENESS_WINDOW_SEC: float = 300.0
    VISION_LIVENESS_MIN_SAMPLES: int = 10
    VISION_LIVENESS_ARM_FAIL_RATE: float = 0.8
    VISION_LIVENESS_CLEAR_FAIL_RATE: float = 0.2
    VISION_LIVENESS_SUSTAIN_SEC: float = 180.0
    VISION_LIVENESS_COOLDOWN_SEC: float = 3600.0
    # Arm/clear state survives a restart. Without it a restart between the
    # alert and the clear loses the recovery forever: live on 2026-08-29, 8
    # vision_blind records since 08-21 and zero vision_recovered, ever.
    # Lives on the existing /mnt/telemetry/orion-vision-host volume.
    # Empty string disables persistence (in-memory only, prior behaviour).
    # Opt-in: the real path is supplied by .env / .env_example. Defaulting it
    # non-empty made docker-compose.circe-qwen.yml -- which has no `env_file:`
    # and a strict `environment:` allowlist -- write a state file into a path it
    # does not mount, on a lane where alerting is disabled anyway.
    VISION_LIVENESS_STATE_PATH: str = ""
    NOTIFY_BASE_URL: str = ""
    NOTIFY_API_TOKEN: str = ""
    # NODE_NAME is already declared above -- a second declaration silently
    # shadows the first (review finding).

    # identity_face (2026-08-25, docs/superpowers/specs/2026-08-21-seeing-
    # juniper-identity-and-situated-observation-design.md section 4).
    # ONE enrolled subject, gallery does not grow at runtime -- app/
    # identity_gallery.py's save path is only ever called from
    # scripts/enroll_identity_face.py, never from the request-handling path.
    # Reuses the existing /mnt/telemetry/orion-vision-host mount (see
    # docker-compose.yml) rather than adding a new volume.
    IDENTITY_GALLERY_DIR: str = "/mnt/telemetry/orion-vision-host/identity_gallery"
    IDENTITY_ENROLLED_SUBJECT: str = "juniper"

    # Walkway crop thumbnails (app/crop_embeddings.py ThumbStore): a small
    # JPEG per EMBEDDED crop (never a no-embed-zone box), named by content
    # hash, for the Hub's ask card. The Hub mounts this directory read-only.
    # Kept forever at VISION_CROP_THUMB_RETENTION_DAYS=0 (the default, Juniper
    # 2026-10-20); a positive value prunes after that many days without a
    # rewrite. orion-sql-writer reads the same key to pick an ask picture that
    # outlives the ask. Empty dir disables.
    VISION_CROP_THUMB_DIR: str = "/mnt/telemetry/orion-vision-host/crop_thumbs"
    VISION_CROP_THUMB_RETENTION_DAYS: float = 0.0
    # At most one thumbnail per stream AND label per this many seconds.
    VISION_CROP_THUMB_MIN_INTERVAL_SEC: float = 10.0
    # Cameras whose person crops are also kept at full size, every one of them (<thumb dir>/full, app/crop_embeddings.py
    # put_full, 2026-12-24): people outside pass in seconds and their faces are too small in a 160 px copy. Empty = none.
    VISION_FULL_CROP_STREAMS: str = "doorbell,walkway"
    # orion-sql-writer asks here for saved pictures to be deleted (app/picture_files.py, issue #5753).
    # Off by default: only the instance whose compose sets it owns the folder (never the qwen lane).
    VISION_PICTURE_FILES_DELETE_ENABLED: bool = False
    # Frames where a face check found a face (app/face_frames.py, 2026-10-10): the frame buffer
    # rolls over in ~65 s, so frames behind matches and misses were lost. Empty dir disables.
    VISION_FACE_FRAMES_DIR: str = "/mnt/telemetry/orion-vision-host/face_frames"
    VISION_FACE_FRAMES_RETENTION_DAYS: float = 0.0  # 0 = keep forever
    VISION_FACE_FRAMES_MIN_INTERVAL_SEC: float = 5.0
    # OSNet shadow body vector (app/osnet_shadow.py, 2026-10-16): a person
    # re-identification vector stored NEXT TO the SigLIP one on every embedded
    # person crop, for an offline comparison. Never used for matching. false
    # stops it. A load failure costs only the OSNet vector (/health
    # models.osnet_shadow says why). The weights are baked into the image at
    # build (Dockerfile, sha256-checked); the path only moves for a test.
    VISION_OSNET_SHADOW_ENABLED: bool = True
    VISION_OSNET_WEIGHTS_PATH: str = "/app/models/osnet/osnet_ain_x1_0.pt"
    # AdaFace shadow face vector (app/adaface_shadow.py, 2026-12-23), stored next to the facenet one for
    # scoring. Nothing live reads it. false stops it. A load failure costs only it (/health models.adaface_shadow).
    VISION_ADAFACE_ENABLED: bool = True
    VISION_ADAFACE_DIR: str = "/app/models/adaface"

    @property
    def enabled_profiles(self) -> List[str]:
        return _split_csv(self.VISION_ENABLED_PROFILES)

    @property
    def full_crop_streams(self) -> List[str]:
        return _split_csv(self.VISION_FULL_CROP_STREAMS)

    @property
    def devices(self) -> List[str]:
        d = _split_csv(self.VISION_DEVICES)
        return d if d else [self.VISION_DEFAULT_DEVICE]
