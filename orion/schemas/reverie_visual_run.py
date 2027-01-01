"""The `reverie.visual` admitted durable workflow: one image, checkpointed per stage.

Design: docs/superpowers/specs/2026-09-28-visual-reverie-durable-graph-design.md.

durable-runs drives the graph; orion-thought executes each stage and owns every
visual-chain side effect (prompt plan, image file, chain row, receipts). The
durable run only carries ids and the stage results it needs to route:

    prepare (no hold) -> resource_request -> resource_wait -> generate (diffusion hold)
      -> caption (no hold) -> finish

A step result's ``status`` tells the graph what to do next:

* ``done``     -- stage complete; advance.
* ``retry``    -- a deferral or transient failure (thermal, capacity busy, resource
                  deferred, generation/transport error). Release any hold, back off,
                  resume at the same stage. Never spends the run's attempt budget.
* ``terminal`` -- the request can never produce an image in this run (baseline already
                  satisfied elsewhere, dispatch replay mismatch, ineligible). Finish now;
                  ``outcome`` says why.

``reason == "needs_generate"`` on a caption retry means the recorded image is gone from
disk: the graph goes back through the hold to generate instead of retrying caption.

``abandon`` is sent whenever a run ends without completing (run deadline, operator cancel)
and retried until thought acknowledges it, so thought closes the attempt; an attempt left
``active`` blocks every later claim. It may omit ``attempt_id`` (resolved by dispatch_id).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.reverie_visual import VisualRunOutcome, VisualRunRequestV1

REVERIE_VISUAL_WORKFLOW = "reverie.visual"
REVERIE_VISUAL_HOLD_LANE = "diffusion"
REVERIE_VISUAL_STEP_CHANNEL = "orion:reverie:visual:step:request"
REVERIE_VISUAL_STEP_REPLY_PREFIX = "orion:reverie:visual:step:reply"
REVERIE_VISUAL_STEP_REQUEST_KIND = "reverie.visual.step.request.v1"
REVERIE_VISUAL_STEP_RESULT_KIND = "reverie.visual.step.result.v1"

# Longest retry window a run may be given. orion-thought releases attempts older than its
# ORION_VISUAL_CHAIN_ATTEMPT_MAX_AGE_SEC (default 7200, asserted larger than this), so a live
# run must never outlast it: its attempt would be released under it.
REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC = 6600.0

REVERIE_VISUAL_NODES: tuple[str, ...] = ("prepare", "generate", "caption", "finish")

ReverieVisualStep = Literal["prepare", "generate", "caption", "abandon"]
NEEDS_GENERATE = "needs_generate"
ReverieVisualStepStatus = Literal["done", "retry", "terminal"]


def reverie_visual_run_id(dispatch_id: str) -> str:
    """Deterministic run id: a resubmitted dispatch dedupes at the durable store."""
    from uuid import NAMESPACE_URL, uuid5

    return "reverie-visual-" + uuid5(NAMESPACE_URL, f"reverie.visual:{dispatch_id}").hex


#: The painter's text encoder reads 256 tokens (DIFFUSION_MAX_SEQUENCE_LENGTH) and drops the rest without a word.
#: Measured 2026-12-31 with its own T5 tokenizer: a dense art prompt reaches 256 at about 750 characters, plain
#: English past 1000. An ask over this is refused with the count, before a run is queued. English only: other
#: scripts take more tokens per character, and then only the diffusion host's log says the end was dropped.
PAINT_PROMPT_MAX_CHARS = 700


class TurnPaintV1(BaseModel):
    """A picture Orion asked for during a turn. Not a dream hop.

    The prompt is Orion's words, whole. Thought paints it verbatim: no continuity, slot
    rotation, or interpret rewrite. The chain row is marked ``asked_turn`` so the clock does not
    seed its next picture from this one, and does not treat it as the clock's last success.
    """

    model_config = ConfigDict(extra="forbid")

    turn_correlation_id: str = Field(min_length=1, max_length=200)
    prompt: str = Field(min_length=1, max_length=1000)


class DreamHopImageV1(BaseModel):
    """A dream image hop (orion/schemas/dream_carry.py): paint ``prompt`` verbatim.

    Thought skips baseline eligibility, continuity, slot rotation and interpret, and writes no
    chain row, production acknowledgement or execution receipt: a dream picture is not a waking
    painting and must not count toward or continue them. Caption done returns what was seen."""
    model_config = ConfigDict(extra="forbid")

    carry_run_id: str = Field(min_length=1)
    hop_index: int = Field(ge=1)
    prompt: str = Field(min_length=1, max_length=1000)


class ReverieVisualRunBriefV1(BaseModel):
    """What the durable run needs to drive thought's stages. No context text, ever:
    context selection (including memory crystallizations) stays inside thought."""

    model_config = ConfigDict(extra="forbid")

    visual_request: VisualRunRequestV1
    # Per-step RPC budget (AdmissionRuntime.execute reads brief.timeout_sec for the
    # held generate step). Covers diffusion under the run's hold (no separate GPU wait since stage 5.4).
    timeout_sec: float = Field(default=360.0, gt=0)
    session_id: str | None = None
    # Set only by a dream.carry run for its image hops; None for every waking painting.
    dream_hop: DreamHopImageV1 | None = None
    # Set only by Hub for a picture Orion asked for during a turn. None for the clock and for dreams.
    # Deploy thought before Hub: an old thought service refuses a brief that carries this field.
    turn_paint: TurnPaintV1 | None = None

    @model_validator(mode="after")
    def dispatch_identity(self):
        if not self.visual_request.dispatch_id:
            raise ValueError("reverie.visual runs require visual_request.dispatch_id")
        if self.dream_hop is not None and self.turn_paint is not None:
            raise ValueError("a run is a dream hop or an asked picture, not both")
        return self


class ReverieVisualStepRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["reverie.visual.step.request.v1"] = REVERIE_VISUAL_STEP_REQUEST_KIND
    run_id: str
    correlation_id: str
    step: ReverieVisualStep
    visual_request: VisualRunRequestV1
    # Returned by prepare; every later step names it (it is also the chain_id).
    attempt_id: str | None = None
    # Required for generate only. Never forwarded to interpret/caption calls: the pool
    # attaches a child call to the hold's own role.
    gpu_lease: GpuLeaseRefV1 | None = None
    # Copied from the brief on every step of a dream image hop.
    dream_hop: DreamHopImageV1 | None = None
    # Copied from the brief on every step of a picture Orion asked for during a turn.
    turn_paint: TurnPaintV1 | None = None

    @model_validator(mode="after")
    def one_picture_mode(self):
        if self.dream_hop is not None and self.turn_paint is not None:
            raise ValueError("a step is a dream hop or an asked picture, not both")
        return self

    @model_validator(mode="after")
    def step_shape(self):
        # abandon may omit attempt_id: a lost prepare reply must not strand a claimed attempt,
        # so thought resolves it from visual_request.dispatch_id.
        if self.step not in ("prepare", "abandon") and not self.attempt_id:
            raise ValueError(f"{self.step} requires attempt_id from prepare")
        if self.step == "generate" and self.gpu_lease is None:
            raise ValueError("generate requires the run's diffusion hold")
        if self.step != "generate" and self.gpu_lease is not None:
            raise ValueError("only generate may carry the diffusion hold")
        return self


class ReverieVisualStepResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["reverie.visual.step.result.v1"] = REVERIE_VISUAL_STEP_RESULT_KIND
    run_id: str
    correlation_id: str
    step: ReverieVisualStep
    status: ReverieVisualStepStatus
    attempt_id: str | None = None
    # Machine-readable why for retry/terminal (thermal_refused, resource_deferred:..., hold_invalid:..., ...).
    reason: str | None = None
    # Set on terminal and on caption done. None while the run is still in flight.
    outcome: VisualRunOutcome | None = None
    chain_id: str | None = None
    artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # Wall seconds thought spent doing this step's real work (generate: permit wait +
    # diffusion + disk write). Summed into the run's visual_elapsed_sec.
    elapsed_sec: float | None = Field(default=None, ge=0)
    # Seconds to wait before retrying, when thought knows better than the backoff.
    retry_after_sec: float | None = Field(default=None, ge=0)
    execution_receipt: dict[str, Any] | None = None
    # Caption done of a dream hop or an asked picture: what thought saw in the painting.
    # A clock painting leaves this unset. finish_detail omits the key unless the brief asked for it.
    caption: str | None = None

    @model_validator(mode="after")
    def status_shape(self):
        if self.status == "terminal" and self.outcome is None:
            raise ValueError("terminal step results must name an outcome")
        if self.status == "retry" and not self.reason:
            raise ValueError("retry step results must name a reason")
        if self.status == "done" and self.step in ("prepare", "generate") and not self.attempt_id:
            raise ValueError("done prepare/generate results must carry attempt_id")
        return self
