"""Fetch Orion's current day frame and render the stance cue (Temporal Self patch 4).

The unified turn's stance step (``stance_react``) is the only chat path that gets this cue
(Juniper, 2026-10-11: the production chat path). Read over HTTP from orion-durable-runs'
existing ``GET /temporal-self/frame`` -- the chronicle's own read route, the same seam the Hub
already uses for durable runs -- rather than a direct DB read: orion-thought holds no DSN for the
chronicle tables, and the route returns exactly the validated ``TemporalSelfFrameV1``.

Fail-open and bounded: a short timeout (``TEMPORAL_SELF_CUE_FETCH_TIMEOUT_SEC``); any failure,
a frame for another day, or one older than ``TEMPORAL_SELF_CUE_MAX_AGE_SEC`` renders nothing
(``text == ""``) and logs ``temporal_self_cue_skipped reason=...`` with the turn's correlation id.
The fetch runs concurrently with Mind enrichment, so it adds no wait to the turn unless Mind is off.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence

import httpx

from orion.schemas.temporal_self import (
    NOW_MAX_CITES,
    NOW_MAX_HELD_REFS,
    TemporalNowV1,
    TemporalSelfStanceCueV1,
    coerce_temporal_now,
)
from orion.temporal_self.stance_cue import project_stance_cue

from .settings import settings

logger = logging.getLogger("orion-thought.temporal_self_cue")


def _transport() -> httpx.AsyncBaseTransport | None:
    """Seam for tests to inject an httpx.MockTransport. None in production."""
    return None


async def fetch_frame(base_url: str, timeout_sec: float) -> dict[str, Any] | None:
    try:
        async with httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout_sec), transport=_transport(),
        ) as client:
            resp = await client.get("/temporal-self/frame")
    except httpx.HTTPError as exc:
        logger.debug("temporal_self_frame_fetch_failed err=%s: %s", type(exc).__name__, exc)
        return None
    if resp.status_code != 200:
        return None
    try:
        body = resp.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


async def fetch_frame_bounded(timeout_sec: float, correlation_id: str = "") -> dict[str, Any] | None:
    """The current frame, or None. Never raises, never takes longer than ``timeout_sec``.

    Used by the stance cue."""
    try:
        # httpx's timeout is per phase (connect, each read; DNS not covered): bound the whole fetch.
        return await asyncio.wait_for(fetch_frame(settings.temporal_self_frame_url, timeout_sec), timeout_sec)
    except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001 -- a reader must never fail its caller
        logger.debug("temporal_self_frame_fetch_failed corr=%s err=%s", correlation_id, type(exc).__name__)
        return None


async def build_stance_cue(correlation_id: str, *, now: datetime | None = None) -> TemporalSelfStanceCueV1:
    """Always returns a cue; ``text`` is "" when nothing may be shown. Never raises."""
    now = now or datetime.now(timezone.utc)
    if not settings.temporal_self_stance_cue_enabled:
        return TemporalSelfStanceCueV1(rendered_at=now, skip_reason="disabled")
    started = time.perf_counter()
    frame = await fetch_frame_bounded(settings.temporal_self_cue_fetch_timeout_sec, correlation_id)
    try:
        cue = project_stance_cue(frame, now, max_age_sec=settings.temporal_self_cue_max_age_sec)
    except Exception as exc:  # noqa: BLE001 -- a render bug is named as one, never as a network problem
        logger.warning("temporal_self_cue_render_failed corr=%s err=%s: %s", correlation_id, type(exc).__name__, exc)
        cue = TemporalSelfStanceCueV1(rendered_at=now, skip_reason="render_failed")
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    if cue.text:
        logger.info("temporal_self_cue corr=%s day=%s chars=%s arcs=%s dropped=%s fetch_ms=%s",
                    correlation_id, cue.day_id, len(cue.text), len(cue.arc_ids), cue.clauses_dropped, elapsed_ms)
    else:
        logger.info("temporal_self_cue_skipped corr=%s reason=%s day=%s fetch_ms=%s",
                    correlation_id, cue.skip_reason, cue.day_id, elapsed_ms)
    return cue


# --- Orion's now for reverie (integration patch 3) ----------------------------------------------
# Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A (A3, A4).
# Reverie reads GET /temporal-self/now?organ=reverie (the few most salient experiences OTHER organs
# recorded since reverie last looked; never its own) instead of the day frame's closed arcs, cites
# what it used, and posts the cites to POST /temporal-self/now/use at the question's close. The
# server checks every cite against the experience_shown row named by shown_id. That post (even with
# no cites) closes the read, and only a closed read moves reverie's cursor (#3498). The now off (404) or
# unreachable -> the reverie runs on its seed alone, logged reverie_now_unavailable.

NOW_ROUTE = "/temporal-self/now"
NOW_USE_ROUTE = "/temporal-self/now/use"
REVERIE_ORGAN = "reverie"
NOW_LINE_MAX = 260  # one rendered line: id + label (<= 200) + organ and age


@dataclass(frozen=True)
class NowRead:
    """One read of the now. ``now`` is set only when ``reason == "ok"``; any other reason means the
    caller falls back to its old input (``not_found`` = TEMPORAL_SELF_NOW_ENABLED=false on the server)."""

    reason: str
    now: Optional[TemporalNowV1] = None

    @property
    def ok(self) -> bool:
        return self.now is not None


async def _get_now(base_url: str, timeout_sec: float, organ: str, run_ref: Optional[str],
                   held: Sequence[str] = ()) -> NowRead:
    params: dict[str, Any] = {"organ": organ}
    if run_ref:
        params["run_ref"] = run_ref[:300]
    held_refs = [h for h in (str(x or "").strip() for x in held) if h][:NOW_MAX_HELD_REFS]
    if held_refs:
        # Repeatable ``held`` (#3783): rows whose own ids equal one rank first and name it in ``held_refs``.
        params["held"] = held_refs
    try:
        async with httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout_sec), transport=_transport(),
        ) as client:
            # No since=: the server starts from this organ's cursor (the cut-off of its last CLOSED read,
            # #3498); closing this read via post_now_use moves it. An explicit since= never moves it.
            resp = await client.get(NOW_ROUTE, params=params)
    except httpx.HTTPError as exc:
        return NowRead(reason=f"unreachable:{type(exc).__name__}")
    if resp.status_code == 404:
        return NowRead(reason="not_found")
    if resp.status_code != 200:
        return NowRead(reason=f"http_{resp.status_code}")
    try:
        body = resp.json()
    except ValueError:
        return NowRead(reason="invalid")
    now = coerce_temporal_now(body)
    if now is None:
        return NowRead(reason="invalid")
    return NowRead(reason="ok", now=now)


async def fetch_now_bounded(
    timeout_sec: float, *, organ: str = REVERIE_ORGAN, run_ref: Optional[str] = None, correlation_id: str = "",
    held: Sequence[str] = (),
) -> NowRead:
    """Orion's now for ``organ``, or a reason it is not available. ``held``: refs the reader holds (exact id
    match on the server). Never raises, never takes longer than ``timeout_sec``."""
    try:
        return await asyncio.wait_for(
            _get_now(settings.temporal_self_frame_url, timeout_sec, organ, run_ref, held), timeout_sec)
    except asyncio.TimeoutError:
        return NowRead(reason="timeout")
    except ImportError as exc:  # this image cannot import a module the read needs: a build fault, not the server
        logger.warning("temporal_self_now_import_failed corr=%s module=%s err=%s", correlation_id,
                       getattr(exc, "name", None) or "?", exc)
        return NowRead(reason=f"import_error:{getattr(exc, 'name', None) or type(exc).__name__}")
    except Exception as exc:  # noqa: BLE001 -- a reader must never fail its caller
        logger.info("temporal_self_now_fetch_failed corr=%s err=%s: %s", correlation_id, type(exc).__name__, exc)
        return NowRead(reason=f"error:{type(exc).__name__}")


def _age(occurred_at: datetime, as_of: datetime) -> str:
    minutes = max(0, int((as_of - occurred_at).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} min ago"
    hours = minutes // 60
    return f"{hours} h ago" if hours < 48 else f"{hours // 24} days ago"


def render_now_block(now: TemporalNowV1, *, as_of: Optional[datetime] = None) -> str:
    """One line per experience, in the server's order: the cite token, the code-written label, the organ, how long
    ago. A row the server matched to a held ref (``held_refs``, exact id) is
    marked ``(about: <ref>)`` after its token. "" when the now holds nothing. No LLM."""
    as_of = as_of or datetime.now(timezone.utc)
    lines = []
    for item in now.items:
        about = f" (about: {', '.join(item.held_refs)})" if item.held_refs else ""
        line = f"- [experience:{item.event_id}]{about} {item.label} ({item.organ}, {_age(item.occurred_at, as_of)})"
        lines.append(line if len(line) <= NOW_LINE_MAX else line[: NOW_LINE_MAX - 1] + "…")
    return "\n".join(lines)


def shown_cites(raw_cites: Iterable[Any], shown_event_ids: Iterable[str], *, cap: int = NOW_MAX_CITES) -> list[str]:
    """The reader's cites, normalized (bare id or ``experience:<id>``, optionally bracketed), kept only
    when the now showed them, deduplicated in order, at most ``cap``. The server checks again."""
    from orion.temporal_self.now import normalize_cite

    shown = set(shown_event_ids)
    out: list[str] = []
    if cap <= 0:
        return out
    for raw in raw_cites:
        eid = normalize_cite(raw)
        if eid and eid in shown and eid not in out:
            out.append(eid)
            if len(out) >= cap:
                break
    return out


async def post_now_use(
    shown_id: str, cites: list[str], citing_ref: str, timeout_sec: float, *, correlation_id: str = "",
    citing_act_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """POST the cites (possibly none) for one shown now: this closes the read. Returns the server's ``ExperienceUseResultV1`` as a dict, or
    None on any failure (logged). Never raises, never takes longer than ``timeout_sec``."""

    async def _post() -> Optional[dict[str, Any]]:
        async with httpx.AsyncClient(
            base_url=settings.temporal_self_frame_url.rstrip("/"), timeout=httpx.Timeout(timeout_sec),
            transport=_transport(),
        ) as client:
            resp = await client.post(NOW_USE_ROUTE, json={
                "shown_id": shown_id, "citing_ref": citing_ref[:300], "cites": list(cites),
                **({"citing_act_id": citing_act_id} if citing_act_id else {})})
        if resp.status_code != 200:
            logger.warning("temporal_self_now_use_failed corr=%s shown_id=%s status=%s",
                           correlation_id, shown_id, resp.status_code)
            return None
        body = resp.json()
        return body if isinstance(body, dict) else None

    try:
        return await asyncio.wait_for(_post(), timeout_sec)
    except Exception as exc:  # noqa: BLE001 -- recording a use must never fail the reader
        logger.warning("temporal_self_now_use_failed corr=%s shown_id=%s err=%s",
                       correlation_id, shown_id, type(exc).__name__)
        return None


# --- Orion's now for the painting (integration patch 7b) ------------------------------------------
# A waking painting's one model step is the interpret call (app/visual_chain.py interpret_context_for_visual,
# verb visual_context_interpret): it turns the run's selected context clause into one paintable scene. Before
# that call the painting reads GET /temporal-self/now?organ=painting (read_painting_now); the items go into the
# call's prompt with their [experience:<id>] tags. The sentence the model writes may carry tags; those are taken
# out (painting_cites) before the diffusion prompt, and posted to POST /temporal-self/now/use
# (close_painting_now), which closes the read even with no tags. A read whose interpret call returned nothing is
# never closed, so the next painting is offered the same experiences (#3498, the reverie's rule).

PAINTING_ORGAN = "painting"
_LOOSE_TAG_RE = re.compile(r"\[\s*experience\s*:[^\]]*\]", re.IGNORECASE)
_BARE_TAG_RE = re.compile(r"\bexperience\s*:\s*\S+", re.IGNORECASE)


async def read_painting_now(run_ref: str, *, correlation_id: str = "") -> NowRead:
    """GET /temporal-self/now?organ=painting, or a reason it is not there. Off -> ``disabled``. Never raises."""
    if not settings.painting_now_enabled:
        return NowRead(reason="disabled")
    read = await fetch_now_bounded(settings.painting_now_fetch_timeout_sec, organ=PAINTING_ORGAN,
                                   run_ref=run_ref, correlation_id=correlation_id)
    if read.ok and read.now is not None:
        logger.info("painting_now corr=%s shown_id=%s items=%d", correlation_id, read.now.shown_id,
                    len(read.now.items))
    else:
        logger.info("painting_now_unavailable corr=%s reason=%s", correlation_id, read.reason)
    return read


def painting_cites(text: str, shown_event_ids: Iterable[str]) -> tuple[str, list[str]]:
    """(the sentence with every ``[experience:...]`` tag removed, the shown ids it cited, at most NOW_MAX_CITES).
    A tag of an id that was not shown is removed from the sentence and not kept (the diffusion prompt never
    carries a tag)."""
    from orion.curiosity.now_section import CITE_RE

    raw = [m.group(1) for m in CITE_RE.finditer(text or "")]
    cites = shown_cites(raw, shown_event_ids)
    # Strip more loosely than cites are read: a malformed tag ("[experience: a b]", "[experience:a, experience:b]",
    # the prompt's own "[experience:<id>]", a bare "experience:x") must not reach the diffusion prompt either.
    clean = _LOOSE_TAG_RE.sub("", text or "")
    clean = _BARE_TAG_RE.sub("", clean)
    clean = " ".join(clean.split())
    clean = re.sub(r"\s+([,.;:!?])", r"\1", clean)
    clean = re.sub(r"[,;:]+(?=[.!?]|$)", "", clean).strip()
    return clean, cites


async def close_painting_now(shown_id: str, cites: list[str], chain_id: str, *, correlation_id: str = "",
                             act_id: Optional[str] = None) -> None:
    """Post the painting's cites (possibly none) against the now it was shown; this closes the read. ``act_id``: the
    durable run's ``make`` act, stored beside each cite (#5591). Never raises."""
    result = await post_now_use(shown_id, cites, f"visual_run:{chain_id}", settings.painting_now_fetch_timeout_sec,
                                correlation_id=correlation_id, citing_act_id=act_id)
    if result is not None:
        logger.info("painting_now_use chain=%s shown_id=%s cited=%d stored=%d not_shown=%d", chain_id, shown_id,
                    len(cites), len(result.get("uses") or []), len(result.get("rejected_not_shown") or []))


# --- Chat stance arc cites -> experience_use (integration patch 7d) -----------------------------------------------
# Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md. The stance is chat's decision
# step. When its day cue showed arcs, the shown arc ids and the arc ids gate_day_citations kept (cited_valid) go to
# POST /temporal-self/arcs/use; durable-runs stores the experiences behind the cited arcs as chat's uses. Posted after
# the decision, in a background task, bounded by ARC_USE_TIMEOUT_SEC; any failure is logged and never reaches the turn.

ARC_USE_ROUTE = "/temporal-self/arcs/use"
ARC_USE_TIMEOUT_SEC = 3.0
_ARC_USE_TASKS: set[asyncio.Task] = set()  # held so a background post is not garbage-collected mid-flight


def _bare_arc(ref: Any) -> str:
    s = str(ref or "").strip()
    return s[4:] if s.startswith("arc:") else s


async def post_arc_use(
    correlation_id: str, shown_arc_ids: Iterable[str], cited_arc_refs: Iterable[str], turn_workflow: Optional[str],
    *, timeout_sec: float = ARC_USE_TIMEOUT_SEC,
) -> Optional[dict[str, Any]]:
    """POST one stance decision's arc read and arc cites. Returns the server's ``ArcUseResultV1`` as a dict, or None
    (disabled, nothing shown, no turn workflow, or any failure, logged). Never raises, never takes longer than
    ``timeout_sec``. ``turn_workflow`` is Hub's label for the turn (StanceReactRequestV1.turn_workflow); the server
    files the cites under that turn's organ. A turn without one (an older Hub, a relayed external-room turn) posts
    nothing rather than letting its cites land under a guessed organ."""
    if not settings.temporal_self_arc_use_enabled:
        return None
    shown = [a for a in dict.fromkeys(_bare_arc(x) for x in shown_arc_ids) if a]
    if not shown or not correlation_id:
        return None
    workflow = str(turn_workflow or "").strip()[:120]
    if not workflow:
        logger.info("arc_use_skipped corr=%s reason=no_turn_workflow shown_arcs=%d", correlation_id, len(shown))
        return None
    cited = [a for a in dict.fromkeys(_bare_arc(x) for x in cited_arc_refs) if a and a in shown]
    body = {"turn_workflow": workflow, "reader_run_ref": f"thought_decision:{correlation_id}"[:200],
            "shown_arc_ids": shown, "cited_arc_ids": cited}

    async def _post() -> Optional[dict[str, Any]]:
        async with httpx.AsyncClient(
            base_url=settings.temporal_self_frame_url.rstrip("/"), timeout=httpx.Timeout(timeout_sec),
            transport=_transport(),
        ) as client:
            resp = await client.post(ARC_USE_ROUTE, json=body)
        if resp.status_code != 200:
            logger.warning("arc_use_failed corr=%s status=%s", correlation_id, resp.status_code)
            return None
        out = resp.json()
        return out if isinstance(out, dict) else None

    try:
        result = await asyncio.wait_for(_post(), timeout_sec)
    except Exception as exc:  # noqa: BLE001 -- recording a use must never fail the stance
        logger.warning("arc_use_failed corr=%s err=%s", correlation_id, type(exc).__name__)
        return None
    if result is not None:
        logger.info("arc_use corr=%s workflow=%s organ=%s stored=%s shown_arcs=%d cited_arcs=%d uses=%d over_cap=%d "
                    "arcs_without_events=%d", correlation_id, workflow, result.get("citing_organ"),
                    result.get("stored"), len(shown), len(cited), len(result.get("uses") or []),
                    len(result.get("rejected_over_cap") or []), len(result.get("arcs_without_events") or []))
    return result


def schedule_arc_use(correlation_id: str, day_cue: Any, day_citations: Any,
                     turn_workflow: Optional[str] = None) -> Optional[asyncio.Task]:
    """Start post_arc_use in the background when the cue showed arcs (else None). Never raises."""
    try:
        if not settings.temporal_self_arc_use_enabled or day_cue is None or not getattr(day_cue, "text", ""):
            return None
        shown = list(getattr(day_cue, "arc_ids", None) or [])
        if not shown:
            return None
        cited = list(getattr(day_citations, "cited_valid", None) or []) if day_citations is not None else []
        task = asyncio.create_task(post_arc_use(correlation_id, shown, cited, turn_workflow),
                                   name=f"arc-use-{correlation_id}")
        _ARC_USE_TASKS.add(task)
        task.add_done_callback(_ARC_USE_TASKS.discard)
        return task
    except Exception as exc:  # noqa: BLE001
        logger.warning("arc_use_schedule_failed corr=%s err=%s", correlation_id, type(exc).__name__)
        return None
