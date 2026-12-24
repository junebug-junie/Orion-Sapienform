from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional, Union, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisionObject(BaseModel):
    label: str
    score: float
    box_xyxy: List[float]
    class_id: Optional[int] = None
    # Additive (2026-09-24, walkway camera, docs/superpowers/specs/
    # 2026-09-22-walkway-camera-busy-world-design.md idea 1). Set only when the
    # request asked for crop embeddings and the box is outside every
    # no-embed zone (config/vision_zones.yaml, orion/vision/zones.py). The
    # vector is inlined for the same reason VisionEmbedding.vector is: the
    # clustering reducer lives in another service and must not reach into
    # vision-host's model-cache volume.
    zone: Optional[str] = None
    embedding_ref: Optional[str] = None
    embedding: Optional[List[float]] = None
    # Additive (2026-09-24). "thumb:<sha256>" -- a small JPEG of this box's
    # crop, written by orion-vision-host ONLY for a crop it embedded (never a
    # no-embed-zone box). The Hub serves it for the ask card.
    thumb_ref: Optional[str] = None
    # Additive (2026-10-15, walkway faces). On a crop-embedded ``person`` box
    # of a stream that asked for crop faces (the walkway only): the
    # L2-normalized 512-d facenet (InceptionResnetV1/VGGFace2) embedding of
    # the most confident face MTCNN found inside the crop, its detection
    # probability, and "thumb:<sha256>" of the face. None when no face was
    # confident enough. The individuals reducer prefers a face match.
    face_embedding: Optional[List[float]] = None
    face_score: Optional[float] = None
    face_thumb_ref: Optional[str] = None
    # Additive (2026-10-16, OSNet shadow, docs/superpowers/specs/
    # 2026-10-16-vision-body-match-proposal.md). ``embedding_model_id``: the
    # body model that ACTUALLY made ``embedding`` (the SigLIP loader can fall
    # back to another model). ``osnet_embedding``: on an embedded ``person``
    # crop, the L2-normalized 512-d OSNet-AIN person re-identification vector
    # of the same crop pixels, with ``osnet_model_id``. Shadow only: stored for
    # an offline comparison, never used to assign a crop to an individual.
    embedding_model_id: Optional[str] = None
    osnet_embedding: Optional[List[float]] = None
    osnet_model_id: Optional[str] = None
    # Additive (2026-12-23, face teaches body step 1): shadow AdaFace vector of the most
    # confident face an extra, looser finder saw in the crop (512-d, unit), the weights and recipe that made it,
    # its length before scaling, the face's short side in frame pixels and the finder's confidence. The model id
    # alone means "looked, found no face". "failed:<model id>" means it tried and crashed. No model id: it did not look. Otherwise all five or none. Can exist where ``face_embedding`` does not. Scored offline, read by nothing live.
    adaface_embedding: Optional[List[float]] = None
    adaface_model_id: Optional[str] = None
    adaface_norm: Optional[float] = None
    adaface_face_px: Optional[float] = None
    adaface_face_prob: Optional[float] = None


# Alias for explicit requirement
VisionDetection = VisionObject


class VisionCaption(BaseModel):
    text: str
    confidence: Optional[float] = None
    # Additive (2026-10-08). Set only when the captioner's output was thrown
    # away by the host's sanitizer (prompt_echo, too_short, stoplist_ratio,
    # repetition_degenerate, empty, null_answer = the model gave the caller's
    # agreed "nothing here" sentence); text is then "" and confidence 0.0.
    rejected_reason: Optional[str] = None


class VisionEmbedding(BaseModel):
    ref: str
    path: str
    dim: int
    # Additive (2026-08-19, P2, docs/superpowers/specs/2026-08-12-perception-
    # frontier-design.md). Previously the embedding vector itself lived only
    # in the on-disk .npy at `path`, inside orion-vision-host's own model
    # cache volume -- not a documented cross-service seam another service may
    # reach into (CLAUDE.md section 5). Inlining the vector on the wire is
    # what lets a bus consumer (e.g. orion-substrate-runtime's perceptual
    # prediction-error tick) score it without touching vision-host's
    # filesystem. `ref`/`path`/`dim` are unchanged and still written for the
    # existing on-disk/reference consumers -- this is a new field, not a
    # replacement.
    vector: Optional[List[float]] = None


class VisionArtifactOutputs(BaseModel):
    model_config = ConfigDict(extra="allow")
    objects: Optional[List[VisionObject]] = None
    caption: Optional[VisionCaption] = None
    embedding: Optional[VisionEmbedding] = None


class VisionArtifactPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_id: str
    correlation_id: str
    task_type: str
    device: str
    inputs: Dict[str, Any]
    outputs: VisionArtifactOutputs
    timing: Dict[str, float]
    model_fingerprints: Dict[str, str]
    # Debug refs (overlays, etc)
    debug_refs: Optional[Dict[str, str]] = None


# Specific Edge Artifact Schema (matches VisionArtifactPayload but with stricter intent)
class VisionEdgeArtifact(VisionArtifactPayload):
    model_fingerprints: dict
    model_config = ConfigDict(protected_namespaces=())

class VisionTaskRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_type: str = Field(..., description="embed_image|detect_open_vocab|caption_frame|retina_fast")
    request: Dict[str, Any]
    meta: Optional[Dict[str, Any]] = None


class VisionTaskResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    task_type: str
    device: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = Field(
        default=None,
        description="Stable machine-readable failure reason when ok=false (mirrors runner/service meta).",
    )
    # result: Optional[Dict[str, Any]] = None # Deprecating in favor of typed artifact
    artifact: Optional[VisionArtifactPayload] = None
    timings: Optional[Dict[str, Any]] = None
    meta: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional extras (e.g. warnings); omit empty.",
    )


class VisionFramePointerPayload(BaseModel):
    """Where a captured frame is, so a consumer can go and read it.

    Carries a POINTER, never bytes -- a frame is ~100KB and this crosses Redis
    on every capture.

    Two addressing modes, and which one a node uses is a property of the node,
    not a preference:

    * ``image_path`` -- a path on a filesystem the consumer shares. Cheapest,
      no copy, and correct for capture running on the same host as the vision
      host. athena uses this and is unchanged.
    * ``sha256`` -- a content address in orion-percept-store. The ONLY option
      for a node with no shared filesystem, which is every node except athena.
      Until this field existed, a second machine physically could not feed this
      pipeline no matter what else was configured.

    At least one must be set; a pointer that points nowhere is not a pointer.
    A frame MAY carry both (uploaded and also on local disk), and consumers
    should prefer whichever they can actually reach rather than assuming.
    """

    model_config = ConfigDict(extra="forbid")
    image_path: Optional[str] = None
    # 64-char lowercase hex. Validated here rather than at every consumer,
    # because it becomes part of a fetch URL downstream and the gateway's
    # rebuild-from-trusted-base assumes it is exactly this shape.
    sha256: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Content address in orion-percept-store, for nodes with no shared filesystem.",
    )
    frame_paths: Optional[List[str]] = None
    video_path: Optional[str] = None
    camera_id: Optional[str] = None
    stream_id: Optional[str] = None
    frame_ts: Optional[float] = None
    clip_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    # Why this frame was sent, for streams that send only selected frames
    # (body car Phase 3 spec §3.2, stream orion-body): "drive_window" (a
    # before/after frame around a drive, action_id set) or "inspect_look"
    # (body.inspect look=true). None for continuous streams. The frame router
    # analyzes an orion-body frame only when this is set (require_selection).
    selection: Optional[Literal["drive_window", "inspect_look"]] = None
    action_id: Optional[str] = None

    @model_validator(mode="after")
    def _require_an_address(self) -> "VisionFramePointerPayload":
        """A pointer with neither address is silently undeliverable.

        Without this the failure surfaces far downstream as "task produced no
        artifact", which is indistinguishable from a detector finding nothing.
        """
        if not (self.image_path or self.frame_paths or self.video_path or self.sha256):
            raise ValueError(
                "frame pointer needs image_path, frame_paths, video_path or sha256"
            )
        return self


# Alias for explicit requirement
VisionFramePointer = VisionFramePointerPayload


class RetinaClipCaptureRequestPayload(BaseModel):
    """Bus RPC request: 'record an on-demand video+audio clip right now.'

    Mirrors ``POST /capture/clip`` on orion-vision-retina (2026-08-22,
    services/orion-vision-retina/app/clip_capture.py) -- this is the
    bus-reachable twin of that HTTP route, for callers with no network path
    to the capturing node (e.g. carbon accepts no inbound HTTP per
    docs/operations/carbon-webcam.md; the bus is its only reachable surface).

    Mostly empty of tunable fields on purpose: duration/framerate/device are
    the capturing node's own configured defaults (RETINA_CLIP_DURATION_SEC
    etc.), not caller-overridable -- a remote caller dictating recording
    parameters to a physical webcam it cannot see is a bigger surface than
    this capability needs yet.

    ``target_stream_id`` is the one required exception (added 2026-08-22,
    Juniper's explicit instruction: "I want this to only run on my carbon
    webcam"). This channel (orion:exec:request:RetinaClipCaptureService,
    single_consumer: true in orion/bus/channels.yaml) has no built-in
    per-instance routing -- ANY orion-vision-retina instance subscribed to
    it with RETINA_CLIP_ENABLED=true would respond to ANY request. Today
    that's a latent risk, not a live one (confirmed 2026-08-22: no second
    retina deployment is actually configured anywhere in this repo, and the
    office/room camera -- "Eye-Ball-1"/cam0 in Hub's Vision panel -- is a
    completely separate service, orion-vision-edge, sharing no code path
    with this one at all). But the docs for this very service explicitly
    anticipate a future room-camera retina deployment
    ("orion-vision-retina/docker-compose.yml"'s own comment), so this field
    is the structural guarantee, not just an operational convention: every
    retina instance checks it against its own RETINA_STREAM_ID and refuses
    to capture on a mismatch (see RetinaService._handle_clip_request),
    rather than relying on "nobody else has RETINA_CLIP_ENABLED=true yet."
    """

    model_config = ConfigDict(extra="forbid")

    target_stream_id: str = Field(
        ...,
        description=(
            "Must equal the responding retina instance's own RETINA_STREAM_ID "
            "(e.g. 'carbon') or that instance refuses to capture, replying "
            "ok=False error_code='wrong_camera' instead. Required, no "
            "default -- a caller must say which camera it means."
        ),
    )
    want_audio: bool = Field(
        default=True,
        description=(
            "Whether to arm the microphone at all for this capture. Added "
            "2026-08-26 and the one exception to this schema's "
            "'no caller-tunable recording parameters' rule above, because it "
            "does not tune a recording -- it declines one.\n"
            "\n"
            "Juniper's own report: pressing the mic button produced TWO "
            "divorced audio recordings -- the browser's (real, usable, "
            "already transcribed) and, seconds later, a second one from "
            "carbon's built-in DMIC for the affect read. The second is "
            "recorded AFTER she stops speaking, so it captures a room at "
            "-49.2 dB peak, and the affect worker's Whisper pass then "
            "hallucinated sentences from that noise floor -- confirmed live: "
            "\"Thanks for the light, Egyptians\" and a repetition-looped "
            "\"Tired, tired, tired\" on a turn where she actually said "
            "\"I'm feeling really tired.\" The affect read was then grounded "
            "in sentences she never said. Feeding the second recording "
            "anything real would have required her to repeat herself into a "
            "worse microphone.\n"
            "\n"
            "So the vision affect backend passes False: it takes the video "
            "here and the transcript Hub ALREADY has from the browser mic. "
            "One audio recording exists in the system, and it is hers. "
            "Default True purely for backward compatibility with the "
            "affectgpt rollback path, which still needs a wav to Whisper."
        ),
    )


class RetinaClipCaptureResultPayload(BaseModel):
    """Reply to RetinaClipCaptureRequestPayload. Field-for-field mirror of
    the JSON body POST /capture/clip already returns -- see that route's
    docstring for the "refs are not yet consumable end-to-end" caveat this
    inherits (services/orion-affectgpt-worker fetch-by-hash side)."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    video_sha256: Optional[str] = None
    audio_sha256: Optional[str] = None
    duration_sec: Optional[float] = None
    video_bytes: Optional[int] = None
    audio_bytes: Optional[int] = None
    error: Optional[str] = None
    error_code: Optional[str] = None


class RetinaCameraSwitchRequestPayload(BaseModel):
    """Bus RPC request: turn one webcam off or on, or ask how it stands (Hub's vision card, 2026-12-23).

    ``target_stream_id`` is required for the same reason as on the clip request above: only the
    camera that is named may act on it.
    """

    model_config = ConfigDict(extra="forbid")

    target_stream_id: str = Field(..., min_length=1)
    action: Literal["off", "on", "status"]
    # A laptop that was asleep can receive this long after Hub gave up. Later than this, off and on are refused.
    # On the laptop's own clock: Hub shifts it by the ``laptop_time`` of a status answer.
    expires_at: datetime


class RetinaCameraSwitchResultPayload(BaseModel):
    """Reply to RetinaCameraSwitchRequestPayload. ``ok`` with ``paused`` true is only sent after the
    camera was let go, never on the switch file alone."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    stream_id: str
    paused: Optional[bool] = None
    laptop_time: datetime
    # The last off/on requests this camera program carried out: correlation id -> did it change the switch.
    taken: Dict[str, bool] = Field(default_factory=dict)
    eye_state: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = None


class VisionEdgeActivityPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream_id: str
    camera_id: Optional[str] = None
    labels: List[str] = Field(default_factory=list)
    max_score: float = 1.0
    frame_ts: Optional[float] = None
    image_path: Optional[str] = None
    artifact_id: Optional[str] = None


class VisionWindowPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_id: str
    start_ts: float
    end_ts: float
    summary: Dict[str, Any]
    artifact_ids: List[str]
    # For one-shot flow, it's helpful to carry the full artifacts if needed,
    # but the schema usually just has IDs. We'll stick to IDs + summary for payload.
    # --- Optional projection envelope (vision_window_snapshot.v1); omitted on legacy payloads ---
    schema_version: Optional[str] = Field(
        default=None,
        description="When set, e.g. vision_window_snapshot.v1 — orion-vision-window projection contract.",
    )
    stream_id: Optional[str] = None
    source_node: Optional[str] = None
    camera_id: Optional[str] = None
    cursor: Optional[str] = None
    upstream_event_ids: List[str] = Field(default_factory=list)
    artifact_uris: List[str] = Field(default_factory=list)
    freshness: Optional[Dict[str, Any]] = None
    meta: Optional[Dict[str, Any]] = None


class VisionEventBundleItem(BaseModel):
    event_id: str
    event_type: str
    narrative: str
    # Usually a list of object names. ``named_scene`` rows (issue #4537) store a
    # structured dict here (arrival_event_id, face fields, grounded, …).
    entities: Union[List[str], Dict[str, Any]] = Field(default_factory=list)
    tags: List[str]
    # None = no measurement stands behind this row. The council sets it from
    # the detector's score for the labels the row names, and leaves it None
    # when the detector saw none of them (2026-11-15, #3387). It was a
    # required float, and 96% of council rows carried 0.8 copied from the
    # prompt example.
    confidence: Optional[float] = None
    salience: float
    evidence_refs: List[str]
    # Additive (2026-09-24, walkway camera). Which camera this narrative is
    # about. vision_events is shared by every camera; room readers
    # (orion/situational/perception_reader.py, orion-thought's
    # vision_reader.py) filter on it so a walkway (street/patio) narrative is
    # never read as the room. None on legacy producers.
    stream_id: Optional[str] = None


class VisionEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: List[VisionEventBundleItem]


class VisionSceneEntityV1(BaseModel):
    entity_id: str | None = None
    label: str
    entity_type: str | None = None
    confidence: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class VisionSceneRelationV1(BaseModel):
    subject: str
    predicate: str
    object: str
    confidence: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)


class VisionSalientObservationV1(BaseModel):
    observation: str
    salience: float = 0.5
    confidence: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class VisionUncertaintyV1(BaseModel):
    uncertainty: str
    reason: str | None = None
    confidence: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)


class VisionTaskRelevanceV1(BaseModel):
    task: str
    relevance: float = 0.5
    reason: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)


class VisionMemoryDeltaCandidateV1(BaseModel):
    claim: str
    claim_kind: str = "observation"
    confidence: float = 0.5
    salience: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)
    should_persist: bool = False
    reason: str | None = None


class VisionEventCandidateV1(BaseModel):
    event_type: str
    narrative: str
    entities: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    # None = not measured (see VisionEventBundleItem.confidence).
    confidence: Optional[float] = None
    salience: float = 0.5
    evidence_refs: list[str] = Field(default_factory=list)


class VisionGrammarProjectionCandidateV1(BaseModel):
    atoms: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class VisionSceneInterpretationV1(BaseModel):
    schema_version: str = "1.0"
    window_id: str
    stream_id: str | None = None
    camera_id: str | None = None
    scene_summary: str
    scene_state: dict[str, Any] = Field(default_factory=dict)
    entities: list[VisionSceneEntityV1] = Field(default_factory=list)
    relations: list[VisionSceneRelationV1] = Field(default_factory=list)
    salient_observations: list[VisionSalientObservationV1] = Field(default_factory=list)
    uncertainties: list[VisionUncertaintyV1] = Field(default_factory=list)
    task_relevance: list[VisionTaskRelevanceV1] = Field(default_factory=list)
    event_candidates: list[VisionEventCandidateV1] = Field(default_factory=list)
    memory_delta_candidates: list[VisionMemoryDeltaCandidateV1] = Field(default_factory=list)
    grammar_projection: VisionGrammarProjectionCandidateV1 | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    raw_model_output: dict[str, Any] | None = None


class VisionSceneInventoryV1(BaseModel):
    """One window's observed inventory of the scene, persisted per window.

    **Why this exists as its own record rather than riding on
    ``vision_events``.** Object permanence needs a continuous record of what
    was present, and the event stream cannot supply one: the council's
    evidence-transition gate only re-interprets on a **label-set** change and
    logs ``reason=stable_scene`` otherwise, so a pure *count* change (two boxes
    become one box) produces no event at all. A departure is also a non-event
    by nature -- nothing fires when a thing stops being there. Both facts mean
    the inventory has to be written on every window, unconditionally, and read
    later by a timer-driven reducer.

    ``counts`` is the per-frame **max** from
    ``orion-vision-window.projection.summarize_items`` -- an estimate of how
    many are in the room. It is deliberately not the detection tally, which
    scales with the number of frames in the window and which
    ``detections`` carries separately under an honest name. The two differed by
    exactly the frame count until 2026-08-21; see that function's docstring.

    **Privacy.** Labels and counts only. No frame path, no bounding boxes, no
    caption text, no embedding, and nothing identity-bearing. This is a
    furniture census, and it should stay one: an inventory table is a poor
    place to discover that it has quietly started recording people.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["vision.scene.inventory.v1"] = "vision.scene.inventory.v1"
    window_id: str
    stream_id: Optional[str] = None
    camera_id: Optional[str] = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    window_start_ts: Optional[float] = None
    window_end_ts: Optional[float] = None
    # Frames that actually contributed. A count derived from 0 frames is
    # absence-of-evidence, not evidence-of-absence, and the reducer must be
    # able to tell those apart.
    frame_count: int = Field(default=0, ge=0)
    # label -> how many are believed to be present (per-frame max).
    counts: Dict[str, int] = Field(default_factory=dict)
    # label -> raw detections fired across the window. Frame-rate dependent.
    detections: Dict[str, int] = Field(default_factory=dict)
    # Habituated belief set from the window service's SceneBeliefTracker.
    believed_labels: List[str] = Field(default_factory=list)


class VisionScribeAckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    message: Optional[str] = None
    error: Optional[str] = None


class VisionEdgeHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: str
    ts: float
    ok: bool
    fps: float
    mean_brightness: Optional[float] = None
    resolution: Optional[str] = None
    dropped_frames: Optional[int] = None


class VisionEdgeError(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: str
    ts: float
    error_type: str
    message: str
    meta: Optional[Dict[str, Any]] = None


# --- Cortex / RPC Schemas ---

class VisionWindowRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # For one-shot, we pass the artifact directly
    artifact: VisionArtifactPayload

class VisionWindowResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window: VisionWindowPayload

class VisionCouncilRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window: VisionWindowPayload

class VisionCouncilResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: VisionEventPayload

class VisionScribeRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: VisionEventPayload

class VisionScribeResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ack: VisionScribeAckPayload


# ---------------------------------------------------------------------------
# Walkway camera (2026-09-24, docs/superpowers/specs/2026-09-22-walkway-
# camera-busy-world-design.md). Individuals, rhythms, unresolved percepts.
# ---------------------------------------------------------------------------


class VisionCropV1(BaseModel):
    """One detection box worth remembering as a possible individual.

    ``embedding`` (and the thumbnail and face fields) is None for any box in a
    no-embed zone. No configured zone is no-embed since 2026-10-15 (the patio
    is fingerprinted now); the writer still strips them generically.

    ``extra="forbid"``: the face and OSNet fields are additive, so
    orion-sql-writer (the consumer) must be deployed before orion-vision-window
    starts sending them.
    """

    model_config = ConfigDict(extra="forbid")
    label: str
    score: float
    box_xyxy: List[float]
    zone: Optional[str] = None
    embedding_ref: Optional[str] = None
    embedding: Optional[List[float]] = None
    # Additive (2026-09-24): see VisionObject.thumb_ref. Same rule as the
    # embedding: None for any no-embed-zone box.
    thumb_ref: Optional[str] = None
    # Additive (2026-10-15): see VisionObject.face_embedding.
    face_embedding: Optional[List[float]] = None
    face_score: Optional[float] = None
    face_thumb_ref: Optional[str] = None
    # Additive (2026-10-16): see VisionObject.osnet_embedding. orion-sql-writer
    # must be deployed before orion-vision-window sends them (extra="forbid");
    # the window omits them while None, so an older writer keeps accepting
    # crops until the host starts producing them.
    embedding_model_id: Optional[str] = None
    osnet_embedding: Optional[List[float]] = None
    osnet_model_id: Optional[str] = None
    # Additive (2026-12-23, face teaches body step 1): see VisionObject.adaface_embedding. Same deploy
    # order as OSNet: orion-sql-writer before orion-vision-window before orion-vision-host.
    adaface_embedding: Optional[List[float]] = None
    adaface_model_id: Optional[str] = None
    adaface_norm: Optional[float] = None
    adaface_face_px: Optional[float] = None
    adaface_face_prob: Optional[float] = None


class VisionCropObservationV1(BaseModel):
    """Every tracked-label box from one host artifact, for the individuals reducer."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["vision.crop.observation.v1"] = "vision.crop.observation.v1"
    observation_id: str
    stream_id: str
    camera_id: Optional[str] = None
    artifact_id: Optional[str] = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    crops: List[VisionCropV1] = Field(default_factory=list)


# Deleting saved pictures (issue #5753). Hub asks orion-sql-writer (it owns the rows); orion-sql-writer
# asks orion-vision-host (it owns the files) and deletes the rows only after the files are confirmed gone.
SAVED_PICTURES_DELETE_CHANNEL = "orion:vision:saved_pictures:delete"
SAVED_PICTURES_DELETE_REPLY_PREFIX = "orion:vision:saved_pictures:delete:reply:"
SAVED_PICTURES_DELETE_KIND = "vision.saved_pictures.delete.v1"
SAVED_PICTURES_DELETE_RESULT_KIND = "vision.saved_pictures.delete.result.v1"
PICTURE_FILES_DELETE_CHANNEL = "orion:vision:picture_files:delete"
PICTURE_FILES_DELETE_REPLY_PREFIX = "orion:vision:picture_files:delete:reply:"
PICTURE_FILES_DELETE_KIND = "vision.picture_files.delete.v1"
PICTURE_FILES_DELETE_RESULT_KIND = "vision.picture_files.delete.result.v1"
PICTURE_FILES_MAX_PER_REQUEST = 500


class VisionSavedPicturesDeleteV1(BaseModel):
    """Delete one crop, or everything saved of one individual or one person. Cannot be undone."""

    model_config = ConfigDict(extra="forbid")
    scope: Literal["crop", "individual", "person"]
    target_id: str = Field(min_length=1, max_length=300)


class VisionSavedPicturesDeleteResultV1(BaseModel):
    """``ok`` is true only when the files AND the rows are confirmed gone. On a failure the rows are
    kept (some files may already be gone), so the same request can be sent again."""

    model_config = ConfigDict(extra="forbid")
    ok: bool
    error: Optional[str] = None      # not_found | busy | picture_files_not_deleted:... | rows_not_deleted:...
    crops_deleted: int = Field(default=0, ge=0)
    pictures_deleted: int = Field(default=0, ge=0)
    # Still used by another saved crop (files are named by their content), so left in place.
    pictures_kept_shared: int = Field(default=0, ge=0)
    face_vectors_deleted: int = Field(default=0, ge=0)
    story_pictures_deleted: int = Field(default=0, ge=0)
    face_frames_deleted: int = Field(default=0, ge=0)
    individuals_deleted: int = Field(default=0, ge=0)
    individuals_emptied: int = Field(default=0, ge=0)   # a named one keeps its name and dates, no vectors
    warnings: List[str] = Field(default_factory=list)


class VisionFaceFrameSpanV1(BaseModel):
    """A stretch of time on one camera whose saved face-check frames must go."""

    model_config = ConfigDict(extra="forbid")
    stream_id: str = Field(min_length=1, max_length=200)
    start: datetime
    end: datetime


class VisionPictureFilesDeleteV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refs: List[Annotated[str, Field(pattern=r"^thumb:[0-9a-f]{64}$")]] = Field(
        default_factory=list, max_length=PICTURE_FILES_MAX_PER_REQUEST)
    face_frames: List[VisionFaceFrameSpanV1] = Field(default_factory=list, max_length=PICTURE_FILES_MAX_PER_REQUEST)


class VisionPictureFilesDeleteResultV1(BaseModel):
    """``ok`` is true only when every asked-for file was checked and is not on disk."""

    model_config = ConfigDict(extra="forbid")
    ok: bool
    error: Optional[str] = None
    deleted: int = Field(default=0, ge=0)
    already_gone: int = Field(default=0, ge=0)
    face_frames_deleted: int = Field(default=0, ge=0)
    failed: List[str] = Field(default_factory=list)


class PerceptExpectationV1(BaseModel):
    """A prediction Orion makes in advance about the street and can be wrong about.

    Written and scored by the rhythm reducer in orion-sql-writer. Minutes are
    minute-of-day in the reducer's configured local timezone.
    """

    model_config = ConfigDict(extra="forbid")
    expectation_id: str
    stream_id: str
    subject_key: str                 # "individual:<id>" | "label:<label>"
    subject_label: str               # human-readable, e.g. "the black dog" or "vehicle"
    day_kind: Literal["weekday", "weekend", "any"]
    window_start: datetime
    window_end: datetime
    peak_minute: int = Field(ge=0, lt=1440)
    support_days: int = Field(ge=0)
    support_sightings: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["open", "met", "missed", "unscorable"] = "open"
    emitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    scored_at: Optional[datetime] = None
    outcome_event_id: Optional[str] = None


class VisionUnresolvedV1(BaseModel):
    """Something Orion looked at and could not name. Study material, not an alert."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["vision.unresolved.v1"] = "vision.unresolved.v1"
    unresolved_id: str
    stream_id: Optional[str] = None
    camera_id: Optional[str] = None
    window_id: Optional[str] = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # handoff_missed (2026-10-20): orion-sql-writer's handoff reducer -- someone
    # left one camera toward the other, the target camera was watching, and no
    # data explanation (late, turned back, detector miss, a place to go) held.
    reason: Literal["council_uncertainty", "no_label", "surprise", "handoff_missed"]
    description: str
    what_was_tried: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)
    image_ref: Optional[str] = None


# Street events (docs/superpowers/specs/2026-10-20-street-continuity-handoff-
# design.md, section 6). One fact about the street that may compete for
# Orion's attention: a doorbell press, a cross-camera handoff outcome, a known
# person's arrival. Producers: orion-vision-retina (doorbell_ring) and the
# handoff reducer in orion-sql-writer (approach_door, handoff_met for a known
# person, handoff_missed after its hypotheses settle unexplained,
# overlap_pair). orion-substrate-runtime consumes the channel (later PR).
StreetEventKind = Literal[
    "doorbell_ring",
    "handoff_met",
    "handoff_late",
    "handoff_missed",
    "overlap_pair",
    "known_person_arrived",
    "approach_door",
]
StreetSubjectKind = Literal["person", "dog", "vehicle", "unknown"]


class StreetEventV1(BaseModel):
    """One street event on ``orion:vision:street:events``.

    ``salience`` is the spec's ``who x what x surprise`` (0..1); a doorbell
    ring is always 1.0. ``p_value`` is set only by events graded against a
    model (handoffs): the probability of an outcome at least this unlikely.
    ``individual_id`` / ``person_guess`` are a walkway individual and a
    Juniper-given name guess, never a face match.

    ``extra="forbid"``: a new field must reach every consumer before any
    producer sends it (consumer-first migration).
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["vision.street.event.v1"] = "vision.street.event.v1"
    event_id: str
    kind: StreetEventKind
    stream_ids: List[str] = Field(min_length=1)
    occurred_at: datetime
    subject_kind: StreetSubjectKind = "unknown"
    individual_id: Optional[str] = None
    person_guess: Optional[str] = None
    salience: float = Field(ge=0.0, le=1.0)
    p_value: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # Log density, in nats per second, of the actual arrival time under the
    # handoff's predicted arrival distribution (orion-sql-writer
    # app/vision_handoff.py arrival_log_score). Set on handoff_met /
    # handoff_late only; None for misses, unscorable and every other kind.
    # Read by orion-substrate-runtime's Rung 6 street_handoff domain.
    # Consumer-first: rebuild the consumer before a producer sends it.
    arrival_log_score: Optional[float] = None
    evidence_refs: List[str] = Field(default_factory=list)
    correlation_id: str


class RoomArrivalEventV1(BaseModel):
    """Someone walked into the room and stayed (debounced onset).

    Spec: docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md
    Channel: ``orion:vision:room:events``. Producer: orion-vision-window.
    Consumer: orion-substrate-runtime (node:substrate.room_arrival).

    ``extra="forbid"``: consumer-first.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["vision.room.arrival.v1"] = "vision.room.arrival.v1"
    event_id: str
    stream_id: str
    appeared_at: datetime
    confirmed_at: datetime
    absent_before_sec: float = Field(ge=0.0)
    transition_id: Optional[str] = None
    # Only when the people record has a probable face match at confirm time.
    identity_label: Optional[str] = None
    # Street event that passed in the 10 minutes before this arrival (decision 3).
    preceded_by_street_event_id: Optional[str] = None
    correlation_id: str
    evidence_refs: List[str] = Field(default_factory=list)


class RoomArrivalLookRequestV1(BaseModel):
    """Ask orion-vision-council to run one priced look for a room-arrival win.

    Channel: ``orion:vision:room:look:request``. Producer: orion-substrate-runtime.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["vision.room.look.request.v1"] = "vision.room.look.request.v1"
    arrival_event_id: str
    stream_id: str = "cam0"
    correlation_id: str
    requested_at: datetime
    # Optional body-economy decline without running (priced_out stub for patch 3).
    decline_reason: Optional[str] = None


class NamedSceneEntitiesV1(BaseModel):
    """Structured ``vision_events.entities`` payload for ``event_type=named_scene``."""

    model_config = ConfigDict(extra="forbid")

    arrival_event_id: str
    act_id: str
    still_id: str
    face_label: Optional[str] = None
    face_strength: Optional[str] = None
    face_score: Optional[float] = None
    model: Optional[str] = None
    lane: Optional[str] = None
    grounded: bool
    grounding_reason: str
    observed_at: datetime
