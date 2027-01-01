"""FCC subprocess motor (first adapted from the Hub's agent-claude bridge, removed 2026-12-03)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple


from orion.fcc.claude_spawn import ATTRIBUTION_BLANK, claude_permission_argv, extend_mcp_argv, fcc_agents_argv, setting_sources_argv
from orion.fcc.turn_lock import turn_in_progress
from orion.curiosity.write_stamp import WriteStamper, completed_tool_use_ids, graph_write_tool_use_ids
from orion.core.redact import redact_secrets, redact_secrets_deep, remember_secret_env
from orion.fcc import mcp_names
from orion.fcc.output_cap_continuation import OutputCapStitcher
from orion.fcc.context_budget import (
    annotate_harness_step,
    apply_context_overflow_hint,
    autocompact_trigger_chars,
    build_context_pressure_step,
    build_degenerate_compaction_step,
    compact_summary_text,
    context_fill_pct,
    context_pressure_threshold_chars,
    is_compact_boundary_event,
    is_context_overflow_text,
    is_compact_summary_draft,
    is_degenerate_compact_summary,
    fcc_max_output_tokens,
    is_cli_error_line,
    is_provider_error_envelope,
    max_context_chars,
    max_context_tokens,
    measure_step_payload_chars,
    observed_context_chars,
    post_compaction_context_chars,
)

from orion.harness.cut_short import FCC_CONTEXT_CEILING_ERROR_CODE, LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE
from orion.harness.structured_output import is_structured_output
from orion.harness.step_summary import (  # noqa: F401  (re-exported: callers import these from fcc_motor)
    TOOL_RESULT_CUT_MARK,
    _extract_tool_name,
    _summarize_content_blocks,
    _tool_result_body_text,
    summarize_harness_step,
)

logger = logging.getLogger("orion.harness.fcc_motor")

DEFAULT_STREAM_READ_LIMIT = 8 * 1024 * 1024
DEFAULT_FCC_MODEL_LABEL = "MODEL_SONNET"
DEFAULT_STREAM_STALL_TIMEOUT_SEC = 420.0
# A turn's own larger output cap is used only on a window this big. The day letter's prompt is about 73,000 tokens: on a
# 131,072 window one full 32,768-token reply passes the CLI's compaction line (about 95,000) and splits the letter there.
LONG_REPLY_MIN_WINDOW_TOKENS = 200_000

# Live FCC claude subprocesses keyed by correlation_id (harness cancel path).
_ACTIVE: Dict[str, asyncio.subprocess.Process] = {}
# Cancel arrived before spawn finished — kill immediately on register.
_PENDING_CANCEL: set[str] = set()
# Why each cancel was sent (HarnessRunCancelV1.reason), by correlation_id. The turn
# takes its entry when it ends, so the -9 exit frame can say who stopped it
# (orion/harness/stop_reason.py). Bounded: a cancel for a turn that never runs here
# would otherwise stay forever.
_CANCEL_REASONS: Dict[str, str] = {}
_CANCEL_REASONS_MAX = 512


def _kill_tree(proc: Any) -> None:
    """SIGKILL the CLI and, when it leads its own process group, every tool child it started
    (a Bash tool's subprocess can outlive its parent and keep writing to the sandbox)."""
    # The group id recorded at spawn. Also after the CLI itself was reaped: Linux does not reuse
    # a pid while it is still a live group's id, so this reaches only the CLI's own leftovers.
    pgid = getattr(proc, "_orion_pgid", None)
    if isinstance(pgid, int) and pgid > 1:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)
    with suppress(ProcessLookupError):
        proc.kill()


def _register_process(correlation_id: str, proc: asyncio.subprocess.Process) -> None:
    cid = str(correlation_id)
    if cid in _PENDING_CANCEL:
        _PENDING_CANCEL.discard(cid)
        _kill_tree(proc)
        logger.info("fcc_motor_cancelled_on_register corr=%s", cid)
        return
    _ACTIVE[cid] = proc


def _unregister_process(correlation_id: str) -> None:
    cid = str(correlation_id)
    _ACTIVE.pop(cid, None)
    _PENDING_CANCEL.discard(cid)


def active_fcc_turns() -> list[dict[str, str]]:
    return [{"correlation_id": cid} for cid in sorted(_ACTIVE.keys())]


def _remember_cancel_reason(cid: str, reason: Optional[str]) -> None:
    _CANCEL_REASONS.pop(cid, None)
    _CANCEL_REASONS[cid] = str(reason or "").strip() or "unspecified"
    while len(_CANCEL_REASONS) > _CANCEL_REASONS_MAX:
        _CANCEL_REASONS.pop(next(iter(_CANCEL_REASONS)))


def _take_cancel_reason(correlation_id: str) -> Optional[str]:
    return _CANCEL_REASONS.pop(str(correlation_id), None)


def cancel_fcc_turn(correlation_id: str, reason: Optional[str] = None) -> bool:
    """SIGKILL a live FCC claude subprocess for this correlation_id, if any.

    If the process is not registered yet, arm a pending cancel so spawn registration
    kills immediately (covers Hub disconnect during preflight/spawn).

    ``reason`` (HarnessRunCancelV1.reason) is kept until the turn ends; its exit
    frame then carries it as ``metadata.cancel_reason``.
    """
    cid = str(correlation_id)
    _remember_cancel_reason(cid, reason)
    proc = _ACTIVE.get(cid)
    if proc is None:
        _PENDING_CANCEL.add(cid)
        logger.info("fcc_motor_cancel_pending corr=%s", cid)
        return True
    _kill_tree(proc)
    _unregister_process(cid)
    logger.info("fcc_motor_cancelled corr=%s", cid)
    return True


def parse_stream_json_line(line: str) -> Optional[Dict[str, Any]]:
    stripped = str(line or "").strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return {"type": "raw", "content": stripped}
    if not isinstance(parsed, dict):
        return {"type": "raw", "content": stripped}
    return parsed


def build_step_frame(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Trace frame for one stream event. Credentials are stripped here because
    the frame is published, stored and shown in Hub; the motor itself keeps
    reading the unredacted event."""
    return {"type": str(raw.get("type") or "unknown"), "raw": redact_secrets_deep(raw)}


def _text_blocks_from_assistant(event: Dict[str, Any]) -> str:
    message = event.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _weights_file_basename(raw: str) -> str:
    """Reduce a served-model string to a basename with any weights-file
    extension stripped. Shared by both served-model paths (post-hoc
    discovery from a completed turn, and the pre-turn pool-state probe below)
    so a raw server-side filesystem path (e.g.
    "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf") never reaches a user-facing
    field or a prompt verbatim.
    """
    basename = raw.rsplit("/", 1)[-1]
    for ext in (".gguf", ".bin", ".safetensors"):
        if basename.lower().endswith(ext):
            basename = basename[: -len(ext)]
            break
    return basename or raw


def _served_model_from_assistant(event: Dict[str, Any]) -> Optional[str]:
    """Pull the real backend model out of a stream-json "assistant" event.

    `fcc_model_label` (e.g. "MODEL_SONNET") only names the ~/.fcc/.env route
    alias the turn requested -- confirmed live 2026-08-19 that MODEL_SONNET
    and MODEL_OPUS both point at the identical `llamacpp/chat` route, so the
    label alone cannot tell two backends apart. `CLAUDE_CODE_ENABLE_GATEWAY_
    MODEL_DISCOVERY=1` (already set in `_build_subprocess_env`) is the
    documented Claude Code CLI flag for trusting a custom gateway's reported
    model over the one requested, and orion-llm-gateway's anthropic_passthrough
    is a raw byte passthrough that never rewrites the upstream response body --
    confirmed live via direct curl to /v1/messages that llama.cpp's own
    Anthropic-compat endpoint echoes the real served weights file (e.g.
    "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf") in the response's top-level
    "model" key regardless of what alias was requested, the same fact
    `_served_model()` in orion-llm-gateway/llm_backend.py uses for the direct
    chat_general path. This is the harness-motor equivalent: the CLI's own
    "assistant" stream-json event nests that same Messages response under
    "message", so "message.model" should carry the real value through to
    here. Returns None on any missing/malformed field so a discovery miss
    never breaks the turn -- callers fall back to `fcc_model_label`.

    Reduced to a basename with any weights-file extension stripped: the raw
    value echoed above is a full server-side filesystem path, and
    response_identity (where this ultimately lands, via
    chat_history_log.response_identity) is a user-facing "who answered"
    field in Hub chat history, not an infra debug surface -- it should never
    show an internal path like "/models/gguf/...".
    """
    message = event.get("message")
    if not isinstance(message, dict):
        return None
    model = message.get("model")
    if not isinstance(model, str):
        return None
    model = model.strip()
    # The CLI writes an API error itself, as a message from "<synthetic>". No model served it.
    if not model or model == "<synthetic>":
        return None
    return _weights_file_basename(model)


async def _resolve_cut_answer(
    correlation_id: Optional[str], accumulated: str, pre_block_answer: Optional[str], saw_result: bool,
    rule: Optional[str] = None,
) -> Optional[str]:
    """The reply on a cut path (timeout, stall, line limit, context ceiling, review ceiling).

    After a turn-end review push it also writes the answer line, so the cut is countable
    on the artifact. rule is the stored answer_rule. The review ceiling passes "ceiling".
    Other cuts leave it unset, and the line says "cut".
    """
    from orion.fcc.turn_end_review_hook import keep_answer, record_answer

    resolved = keep_answer(accumulated, pre_block_answer, completed=saw_result)
    if pre_block_answer is not None:
        await asyncio.to_thread(
            record_answer, correlation_id, earlier=pre_block_answer, after_push=accumulated,
            resolved=resolved, completed=saw_result, rule=rule,
        )
    return resolved


def extract_final_from_stream_event(
    event: Dict[str, Any],
    *,
    accumulated: str,
) -> Tuple[str, Optional[str], Optional[int]]:
    etype = str(event.get("type") or "")
    session_id = event.get("session_id")
    duration_ms = event.get("duration_ms")
    dur = int(duration_ms) if isinstance(duration_ms, (int, float)) else None
    sid = str(session_id) if session_id else None

    if etype == "result":
        result = event.get("result")
        if isinstance(result, str) and result.strip():
            return redact_secrets(result.strip()), sid, dur
        if isinstance(result, dict):
            text = str(result.get("result") or result.get("text") or "").strip()
            if text:
                return redact_secrets(text), sid, dur

    assistant_text = _text_blocks_from_assistant(event)
    if assistant_text.strip():
        return redact_secrets(assistant_text.strip()), sid, dur

    return accumulated, sid, dur


def is_progress_frame(step: Dict[str, Any]) -> bool:
    """True for the CLI's `tool_progress` heartbeat frames ("still running", no content).

    They arrive in bulk (~21% of recorded harness steps over 48h, ~75% inside the largest
    runs), carry no work of their own, and were being recorded as a started+completed grammar
    atom pair each -- flooding one sql-writer lane at run end (2026-09-29: 722 events shed).
    """
    if not isinstance(step, dict):
        return False
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    return str(raw.get("type") or step.get("type") or "") == "tool_progress"


def _extract_tool_result_errors(step: Dict[str, Any]) -> List[str]:
    """Error text for each tool_result content block where is_error is true.

    This -- not the once-per-turn fcc-subprocess `error` event branch in runner.py --
    is the real substrate for repeated-tool-failure detection: is_error is set per
    tool_result block on every step, so an in-turn tool_use -> tool_result round-trip
    (e.g. a denied permission) surfaces here even when the overall turn otherwise
    succeeds. Mirrors _extract_tool_name's shape/traversal.
    """
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return []
    message = raw.get("message")
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    if not isinstance(content, list):
        return []
    errors: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result" and block.get("is_error"):
            errors.append(_tool_result_body_text(block.get("content")))
    return errors


# Fixed allowlist for context_gathering_ratio (2026-07-24) -- a deterministic
# tool-name match, NOT a taxonomy service. Any tool name not listed here is
# uncounted (neither bucket), rather than guessed into one. MCP prefixes are
# limited to servers this codebase has confirmed are read-only-by-construction
# (gitnexus: graph queries only; firecrawl: search/scrape only; orion-introspect:
# SELECT-only lookups) -- an unlisted MCP server defaults to uncounted since there's
# no way to verify it can't mutate state.
_CONTEXT_GATHERING_TOOLS = frozenset({"Read", "Grep", "Glob", "WebSearch", "WebFetch", "ToolSearch"})
_CONTEXT_GATHERING_MCP_PREFIXES = ("mcp__gitnexus__", "mcp__firecrawl__", "mcp__orion-introspect__")
_EXECUTION_TOOLS = frozenset({"Bash", "Edit", "Write", "MultiEdit", "NotebookEdit"})


def classify_step_tool_kind(tool_name: str | None) -> str | None:
    """"context_gathering", "execution", or None (uncounted) for one tool_use call."""
    name = str(tool_name or "")
    if not name:
        return None
    if name in _CONTEXT_GATHERING_TOOLS:
        return "context_gathering"
    if name in _EXECUTION_TOOLS:
        return "execution"
    if name.startswith(_CONTEXT_GATHERING_MCP_PREFIXES):
        return "context_gathering"
    return None


def extract_result_output_tokens(step: Dict[str, Any]) -> Optional[int]:
    """Real output_tokens from the harness CLI's own end-of-turn result event.

    Confirmed live 2026-07-24: Claude Code's stream-json `result` message carries a
    top-level `usage` object with real provider-computed token counts (input_tokens,
    output_tokens, cache_read_input_tokens, ...) -- exactly one per FCC-motor
    invocation (the CLI's own cumulative-run summary), not one per step.
    """
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict) or str(raw.get("type") or "") != "result":
        return None
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        return None
    tokens = usage.get("output_tokens")
    if isinstance(tokens, bool) or not isinstance(tokens, int):
        return None
    return max(0, tokens)


def expand_env_path(raw: str) -> Path:
    return Path(os.path.expanduser(str(raw or "").strip() or "~/.fcc/.env"))


def load_fcc_env(path: Path | str) -> Dict[str, str]:
    p = Path(path)
    if not p.is_file():
        return {}
    out: Dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    # These become the Claude subprocess env; its trace must not echo them.
    remember_secret_env(out)
    return out


def resolve_auth_token(env: Dict[str, str], *, override: str = "") -> str:
    token = str(override or "").strip()
    if token:
        return token
    return str(env.get("ANTHROPIC_AUTH_TOKEN") or "").strip()


def label_to_claude_model_id(label: str, env: Dict[str, str]) -> str:
    """Resolve a turn's model selector to the string `claude --model` receives.

    Two accepted shapes, checked in this order:

    1. An already-resolved ``"<backend>/<route>"`` spec (``"llamacpp/agent"``) is
       returned verbatim. This is what the FCC server itself speaks -- the
       ``MODEL*`` values in ``~/.fcc/.env`` are exactly these strings -- so a
       caller that already knows which gateway route it wants does not have to
       round-trip through an env key that would have to be hand-added to a file
       whose own header says "Managed by Free Claude Code /admin". Hub's COMPUTE
       lane arrives this way, via `orion.llm.routes.fcc_model_for_route`.
    2. Otherwise the label is an env KEY (``"MODEL_SONNET"``) and is looked up,
       falling back to ``MODEL``. Unchanged: this is the path every existing
       caller takes.

    The order matters. Shape 1 must be checked FIRST, because ``env.get()`` on a
    ``"llamacpp/agent"`` key misses and the ``or env.get("MODEL")`` fallback
    would then silently serve `harness` -- the wrong model, with no error, which
    is the exact failure this function is being asked to fix.
    """
    key = str(label or DEFAULT_FCC_MODEL_LABEL).strip() or DEFAULT_FCC_MODEL_LABEL
    if _route_key_from_fcc_env_value(key) is not None:
        return key
    model_id = str(env.get(key) or env.get("MODEL") or "").strip()
    if not model_id:
        raise ValueError(f"FCC env missing model for label {key!r}")
    return model_id


# Backends orion-llm-gateway's anthropic_passthrough actually routes (see
# services/orion-llm-gateway/app/anthropic_passthrough.py's
# _ANTHROPIC_COMPAT_BACKENDS) -- the only ones the GPU pool's route view can answer for.
_ROUTE_PROBE_BACKENDS = frozenset({"llamacpp", "llama-cpp"})


def _route_key_from_fcc_env_value(raw_value: str) -> Optional[Tuple[str, str]]:
    """Split a ~/.fcc/.env MODEL_* value like "llamacpp/chat" into
    (backend, route_key). None on anything that doesn't have exactly this
    "<backend>/<route>" shape (e.g. a bare model id with no "/") so callers
    fail open instead of guessing.
    """
    raw_value = str(raw_value or "").strip()
    if "/" not in raw_value:
        return None
    backend, _, route_key = raw_value.partition("/")
    backend = backend.strip().lower().replace("_", "-")
    route_key = route_key.strip()
    if not backend or not route_key:
        return None
    return backend, route_key


def resolve_fcc_backend(
    fcc_model_label: str | None, *, env: Dict[str, str] | None = None
) -> Optional[Tuple[str, str]]:
    """``(backend, route)`` a turn's FCC label resolves to (``("llamacpp", "agent")``,
    ``("nvidia-nim", "z-ai/glm-5.2")``), any backend, or None. Same two label shapes and order as
    `label_to_claude_model_id`."""
    label = str(fcc_model_label or "").strip()
    if not label:
        return None
    parsed = _route_key_from_fcc_env_value(label)
    if parsed is None:
        resolved_env = (
            env
            if env is not None
            else load_fcc_env(expand_env_path(os.environ.get("HARNESS_FCC_ENV_PATH", "~/.fcc/.env")))
        )
        parsed = _route_key_from_fcc_env_value(resolved_env.get(label, ""))
    return parsed


def resolve_fcc_route_key(
    fcc_model_label: str | None, *, env: Dict[str, str] | None = None
) -> Optional[str]:
    """The orion-llm-gateway route a turn's FCC label asks for (``"agent"``), or None.

    Same two label shapes `label_to_claude_model_id` accepts, in the same
    order: an already-resolved "<backend>/<route>" spec is itself the answer,
    otherwise the label is an env key to look up. Without the first branch a
    COMPUTE-lane turn ("llamacpp/agent") misses the env lookup and fails open
    to None -- costing the harness prompt its "what model am I about to run
    on" self-context on exactly the lane where it differs most from the
    default. None for a non-llamacpp backend (not a gateway pool route).
    """
    parsed = resolve_fcc_backend(fcc_model_label, env=env)
    if parsed is None:
        return None
    backend, route_key = parsed
    if backend not in _ROUTE_PROBE_BACKENDS:
        return None
    return route_key


def _positive_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


async def probe_route_runtime(
    fcc_model_label: str | None,
    *,
    env: Dict[str, str] | None = None,
    pool_state: Mapping[str, Any] | None = None,
) -> Tuple[Optional[str], Optional[int]]:
    """Orion capability: best-effort "what backend am I about to run on"
    read, for the harness system prompt and the motor's context budget,
    *before* a turn starts.

    `_served_model_from_assistant` above only learns the truth from a
    turn's own stream-json output -- after the prompt was already sent, too
    late for self-context. This is the pre-turn equivalent: resolve
    fcc_model_label (e.g. "MODEL_SONNET") through ~/.fcc/.env to a pool
    route key, then read that route's model and per-slot window out of GPU
    pool state (``orion.gpu_pool.route_view``: the role a call on that route
    would land on right now, and the model/ctx the pool discovered there).

    GPU pool stage 6.3: this used to read orion-llm-gateway's GET /routes
    over HTTP. It now reads the ``pool_state`` the caller already fetched
    (HarnessRunner reads it once per turn over ``orion:gpu_pool:state``, with
    the pool's config) -- no network read of its own.

    Fails open to (None, None) on: no label, missing/malformed env entry, a
    non-llamacpp backend (MODEL_HAIKU's nvidia_nim route is not a pool
    route -- see _ROUTE_PROBE_BACKENDS), no pool state (pool unreachable),
    or a route that is not up (worker down: no model, no window). A None
    window means "fall back to the configured default", never "unlimited".
    A self-context probe must never block or fail a turn over a missing
    fact about itself.
    """
    from orion.gpu_pool.route_view import SOURCE_UNAVAILABLE, build_route_view, route_entry

    label = str(fcc_model_label or "").strip()
    route_key = resolve_fcc_route_key(label, env=env)
    if route_key is None or pool_state is None:
        return None, None
    view = build_route_view(pool_state)
    if view.get("source") == SOURCE_UNAVAILABLE:
        return None, None
    entry = route_entry(view, route_key)
    if entry is None:
        return None, None
    n_ctx = _positive_int(entry.get("n_ctx"))
    model = entry.get("model")
    if isinstance(model, str) and model.strip():
        return _weights_file_basename(model.strip()), n_ctx
    return None, n_ctx


def held_role_window(pool_state: Mapping[str, Any] | None, role: str | None) -> Optional[int]:
    """Per-slot context of the pool role a held turn runs on (the grant, not the route default).

    A turn holding a lease runs every call on its granted role, so that role's discovered
    ``ctx_per_slot`` is the window it will really hit. None when unknown (no state, or the role is
    not confirmed) -- the caller falls back to the configured ceiling."""
    from orion.gpu_pool.placement import discovered_role

    if not role:
        return None
    found = discovered_role(pool_state, role)
    if found is None or found.status not in ("confirmed", "static"):
        return None
    return _positive_int(found.ctx_per_slot)


async def probe_current_served_model(
    fcc_model_label: str | None,
    *,
    env: Dict[str, str] | None = None,
    pool_state: Mapping[str, Any] | None = None,
) -> Optional[str]:
    """Just the served-model half of `probe_route_runtime`, for the prompt.

    Kept as its own name because that is what the harness prefix asks for, and
    what `HarnessRunner.served_model_probe` injects and its tests assert. The
    runner reads pool state once per turn and hands the same state to this
    and (via ``pool_state``) to the motor's window probe, so a turn makes one
    pool read, not two.
    """
    model, _ = await probe_route_runtime(fcc_model_label, env=env, pool_state=pool_state)
    return model


def _preflight_fcc_server(url: str, *, timeout_sec: float = 3.0) -> None:
    health_url = str(url or "").rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=timeout_sec) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"fcc-server health returned {resp.status}")
    except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
        raise RuntimeError(f"fcc-server unreachable at {url}: {exc}") from exc


def _env_truthy(key: str) -> bool:
    return os.environ.get(key, "").strip().lower() in {"1", "true", "yes", "on"}


def _stream_stall_timeout_sec(turn_timeout_sec: float, max_output_tokens: Optional[int] = None) -> float:
    """Max wait for one stream-json line, separate from the whole-turn budget.

    ``max_output_tokens`` (a turn with its own, larger cap): the wait grows with it. A reply can be one silent
    step: 16,384 tokens took up to 245 s on hecate (2026-12-23), so 32,768 can pass the 420 s default.

    Claude Code only writes a stream-json line once a step fully completes (no
    --include-partial-messages), so a single message that never reaches a stop
    condition blocks readline() with no output at all. Before this cap, that
    wait was `timeout_sec` itself (up to HARNESS_FCC_TIMEOUT_SEC, 900s default)
    per *line* rather than per turn, so one stuck message could hang a turn for
    the full 15 minutes. Live-reproduced 2026-07-12: a two-word greeting turn
    streamed 540KB/4333 upstream chunks with zero stream-json output before
    being killed manually at ~11 minutes.

    Deliberately not adding `--include-partial-messages` here: an earlier,
    separate session prototyped that (streamed text deltas, preserved partial
    `llm_response` on cutoff) alongside this same stall cap and a model-id
    "no-thinking" normalization, then reverted all of it with no recorded
    rationale (branch fix/fcc-motor-idle-watchdog, commits a8e8221c/f4c3d5dc,
    reverted by e995278a/7bd8be83). Checked against this incident: thinking
    was already off for this model via ENABLE_MODEL_THINKING=false in
    ~/.fcc/.env, so that piece wasn't the cause here. Partial-message
    streaming would give real visibility into a runaway generation instead of
    just killing it blind, but it's a bigger behavioral change with an
    unknown-but-presumably-real reason it was backed out; revisit only with a
    fresh understanding of why, not a blind re-apply.
    """
    raw = str(os.environ.get("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC") or "").strip()
    configured = DEFAULT_STREAM_STALL_TIMEOUT_SEC
    if raw:
        try:
            configured = float(raw)
        except ValueError:
            logger.warning(
                "invalid HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC=%r; using default %.1fs",
                raw,
                DEFAULT_STREAM_STALL_TIMEOUT_SEC,
            )
    if configured <= 0:
        return max(1.0, float(turn_timeout_sec))
    if max_output_tokens:
        configured *= max(1.0, max_output_tokens / fcc_max_output_tokens())
    effective = max(1.0, min(float(turn_timeout_sec), configured))
    if effective != configured:
        logger.warning(
            "HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC=%s clamped to %.1fs (turn budget %.1fs)",
            configured,
            effective,
            turn_timeout_sec,
        )
    return effective


def _should_skip_claude_permissions() -> bool:
    """Whether claude -p should get full-auto-approve permission argv.

    The actual flag differs by caller (see claude_permission_argv() in
    orion/fcc/claude_spawn.py): --dangerously-skip-permissions on the host,
    --permission-mode bypassPermissions as root (this function only decides
    whether to auto-approve at all, not which flag). Docker harness runs as
    root; HARNESS_FCC_SKIP_PERMISSIONS=true (default in governor compose)
    avoids blocking Bash/MCP on approval prompts with no operator. When
    unset, preserve legacy host-dev behavior: skip only for non-root euid.
    """
    raw = os.environ.get("HARNESS_FCC_SKIP_PERMISSIONS", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if _env_truthy("HARNESS_FCC_SKIP_PERMISSIONS"):
        return True
    return os.geteuid() != 0


def _harness_aitown_env(fcc_env: Dict[str, str]) -> Dict[str, str]:
    """Merge harness service overrides into FCC env for AI Town MCP probes."""
    ae = dict(fcc_env)
    override = str(os.environ.get("HARNESS_AITOWN_CONVEX_URL") or "").strip()
    if override:
        ae["AITOWN_CONVEX_URL"] = override
    return ae


def _maybe_render_mcp_config(
    *,
    correlation_id: str,
    reading_binding=None,
    reading_only=False,
    wonder_binding=None,
    warm_binding_files: Optional[Tuple[Path, Path]] = None,
) -> Optional[Path]:
    """``warm_binding_files`` = (reading, introspect) files a warm slot rewrites per
    turn; the reading/introspect servers then follow whichever turn is bound.
    No GitHub MCP server any more (spec 2026-12-03, A1); read-only gh is ``gh_read_only`` in the
    subprocess env."""
    from orion.fcc.mcp_config import render_mcp_config, render_wonder_mcp_config
    from orion.introspect.binding import introspect_binding_for_turn, introspect_enabled, outward_tools_attached

    if wonder_binding is not None:
        return render_wonder_mcp_config(correlation_id=correlation_id, binding=wonder_binding)
    if reading_only:
        return render_mcp_config(correlation_id=correlation_id, fcc_env={}, reading_only=True)
    if not _env_truthy("HARNESS_FCC_MCP_ENABLED"):
        return None
    env = load_fcc_env(expand_env_path(os.environ.get("HARNESS_FCC_ENV_PATH", "~/.fcc/.env")))
    include_aitown = _env_truthy("HARNESS_AITOWN_ENABLED")
    include_context_mode = _env_truthy("HARNESS_FCC_CONTEXT_MODE_ENABLED")
    if _env_truthy("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED"):
        # Hook mode: the context-mode Claude Code plugin owns its MCP server;
        # a standalone entry would double-register the ctx_* tools.
        if include_context_mode:
            logger.warning(
                "context_mode_hooks_mode_wins corr=%s: both "
                "HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED and "
                "HARNESS_FCC_CONTEXT_MODE_ENABLED are set; hook mode wins, "
                "skipping the standalone context-mode MCP server",
                correlation_id,
            )
        include_context_mode = False
    return render_mcp_config(
        correlation_id=correlation_id,
        fcc_env=env,
        reading_binding=reading_binding,
        reading_only=reading_only,
        reading_bus_url=os.environ.get("ORION_BUS_URL"),
        introspect_binding=introspect_binding_for_turn(reading_binding, reading_only=reading_only),
        introspect_bus_url=os.environ.get("ORION_BUS_URL"),
        **(
            {
                "reading_binding_file": warm_binding_files[0],
                "introspect_binding_file": warm_binding_files[1] if introspect_enabled() else None,
                "introspect_memory_allowed": not outward_tools_attached(),
            }
            if warm_binding_files is not None
            else {}
        ),
        include_aitown=include_aitown,
        aitown_env=_harness_aitown_env(env) if include_aitown else None,
        include_gitnexus=_env_truthy("HARNESS_FCC_GITNEXUS_ENABLED"),
        include_context_mode=include_context_mode,
        context_mode_dir=os.environ.get("HARNESS_FCC_CONTEXT_MODE_DIR"),
        context_mode_project_dir=os.environ.get("HARNESS_FCC_WORKSPACE"),
    )


#: The turn's correlation id, as the turn's Bash sees it (per-turn spawns: process env; warm slots:
#: the per-turn CLAUDE_ENV_FILE). Read by orion/dig/look.py turn_id().
TURN_CORRELATION_ENV = "ORION_TURN_CORRELATION_ID"


def _skills_disabled() -> bool:
    return os.environ.get("HARNESS_FCC_DISABLE_SKILLS", "true").strip().lower() not in {"0", "false", "no", "off"}


def _fcc_context_env(env: dict[str, str], *, n_ctx: Optional[int] = None) -> None:
    """Align llamacpp context ceiling + auto-compact with the served window.

    `n_ctx`, when known, is the window the route's worker is actually serving
    and overrides the container-wide env default -- see
    `orion.fcc.context_budget.max_context_tokens`. It matters most right here:
    CLAUDE_CODE_AUTO_COMPACT_WINDOW is what the claude subprocess compacts
    against, so on the 32768-token `agent` lane an unadjusted 131072 means the
    subprocess never compacts before the worker rejects the request.
    """
    max_ctx = max_context_tokens(n_ctx)
    read_max = int(os.environ.get("HARNESS_FCC_FILE_READ_MAX_TOKENS", "8192") or "8192")
    autocompact_pct = float(os.environ.get("HARNESS_FCC_AUTOCOMPACT_PCT_OVERRIDE", "90") or "90")
    if max_ctx > 0:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(max_ctx)
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(max_ctx)
    if read_max > 0:
        env["CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"] = str(read_max)
    if 0 < autocompact_pct <= 100:
        pct = int(autocompact_pct) if autocompact_pct == int(autocompact_pct) else autocompact_pct
        env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(pct)
    from orion.fcc.context_budget import extend_fcc_subprocess_env

    extend_fcc_subprocess_env(
        env,
        workspace=os.environ.get("HARNESS_FCC_WORKSPACE"),
        n_ctx=n_ctx,
    )


# The gh shim's read-only switch (scripts/gh_shim.sh).
GH_READ_ONLY_ENV = "ORION_GH_READ_ONLY"
# The gh shim's no-merge switch: Orion's fix turn on their own pull request may push, never merge (PR #6041).
GH_NO_MERGE_ENV = "ORION_GH_NO_MERGE"


def _build_subprocess_env(
    *,
    fcc_server_url: str,
    auth_token: str,
    fcc_env: Optional[Mapping[str, str]] = None,
    turn_budget_sec: Optional[float] = None,
    turn_deadline_epoch: Optional[float] = None,
    turn_step_stall_sec: Optional[float] = None,
    n_ctx: Optional[int] = None,
    gpu_lease: dict | None = None,
    chat_reply: bool = False,
    turn_workflow: Optional[str] = None,
    correlation_id: Optional[str] = None,
    gh_read_only: bool = False,
    gh_no_merge: bool = False,
    max_output_tokens: Optional[int] = None,
    no_tools: bool = False,
    no_transcript: bool = False,
) -> Dict[str, str]:
    env = os.environ.copy()
    if max_output_tokens:
        # This turn's own cap on one reply, thinking included; _fcc_context_env sets the default only when unset.
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(int(max_output_tokens))
    from orion.harness.fcc_warm_relay import CALLER_HEADER, CALLER_NAME, CORRELATION_HEADER
    from orion.llm.resource_lease import GPU_LEASE_HEADER, encode_gpu_lease_header
    # Never inherit another run's lease, turn id, or caller name; preserve unrelated custom headers.
    ours = {GPU_LEASE_HEADER.lower(), CORRELATION_HEADER.lower(), CALLER_HEADER.lower()}
    headers = [line for line in env.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
               if line.partition(":")[0].strip().lower() not in ours]
    # Anthropic-door chat is named `fcc` (issue #4260). Warm slots get the same name from the relay.
    headers.append(f"{CALLER_HEADER}: {CALLER_NAME}")
    corr = str(correlation_id or "").strip()
    if corr and "\n" not in corr and "\r" not in corr:
        # The turn's id on every model call: the gateway's per-call token ledger joins on it.
        headers.append(f"{CORRELATION_HEADER}: {corr}")
        # ...and for the turn's own Bash (`dig look` stamps its act with it). Warm slots get it per
        # turn from fcc_warm_pool.acquire instead: their process outlives one turn.
        env[TURN_CORRELATION_ENV] = corr
    else:
        env.pop(TURN_CORRELATION_ENV, None)
    label = "chat" if chat_reply else str(turn_workflow or "").strip()
    if label:
        env["ORION_TURN_WORKFLOW"] = label
    else:
        env.pop("ORION_TURN_WORKFLOW", None)
    if gpu_lease is not None:
        # The run's GPU pool hold. The gateway attaches every call to it, so the run's own
        # calls never queue behind the hold that reserves their slot.
        headers.append(f"{GPU_LEASE_HEADER}: {encode_gpu_lease_header(gpu_lease)}")
    env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(headers)
    if gpu_lease is not None:
        # FCC's external proxy has no header-forwarding contract. Send this
        # protected request directly to the existing Anthropic Gateway route.
        env["ANTHROPIC_BASE_URL"] = os.environ.get(
            "HARNESS_LLM_GATEWAY_URL", "http://llm-gateway:8210"
        ).rstrip("/")
        # Claude requires a token, but the pool fences this request (the gateway
        # attaches it to the hold). Do not send the external FCC proxy's credential.
        env["ANTHROPIC_AUTH_TOKEN"] = "orion-resource-lease"
        env.pop("ANTHROPIC_API_KEY", None)
    else:
        env["ANTHROPIC_BASE_URL"] = str(fcc_server_url).rstrip("/")
        env["ANTHROPIC_AUTH_TOKEN"] = auth_token
    env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] = "1"
    env["TERM"] = "dumb"
    # cwd=workspace below is the repo checkout, so this claude -p subprocess
    # picks up .claude/settings.json's SessionStart/Stop hooks same as any
    # interactive session. Those hooks (agent board checkin/checkout) are
    # scoped to human/agent coding sessions in a worktree, not per-turn FCC
    # chat calls -- without this marker they fire on every Orion chat turn,
    # inflating step counts and writing spurious board presence rows for the
    # shared checkout. See scripts/hooks/session_start_agent_board.py and
    # session_stop_agent_board.py, which no-op when this is set.
    env["ORION_FCC_SUBPROCESS"] = "1"
    if gh_read_only:
        # Session round-up turns: Orion's gh shim (scripts/gh_shim.sh, mounted as the container's gh) refuses
        # every gh call that is not a known read. Second layer under the Bash hook, which reads only the command
        # text and so misses a gh call made from a script or through a variable (Orion, #4141 r2 Q4).
        env[GH_READ_ONLY_ENV] = "1"
    else:
        env.pop(GH_READ_ONLY_ENV, None)
    if gh_no_merge:
        env[GH_NO_MERGE_ENV] = "1"
    else:
        env.pop(GH_NO_MERGE_ENV, None)
    if _skills_disabled():
        # Warm pool (chat replies) cannot take --disable-slash-commands (it breaks /clear), so it
        # drops the CLI's built-in coding skills here instead: 26 -> 11 listed, /clear still
        # resets (proved live 2026-10-16). context-mode's plugin skills stay listed.
        env["CLAUDE_CODE_DISABLE_BUNDLED_SKILLS"] = "1"
    else:
        env.pop("CLAUDE_CODE_DISABLE_BUNDLED_SKILLS", None)
    _fcc_context_env(env, n_ctx=n_ctx)
    if _env_truthy("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED") and not no_transcript:
        # Point the context-mode plugin's hooks + MCP server at the same
        # storage root the standalone stage would use.
        env["CONTEXT_MODE_PLATFORM"] = "claude-code"
        env["CONTEXT_MODE_PROJECT_DIR"] = (
            os.environ.get("HARNESS_FCC_WORKSPACE") or os.getcwd()
        )
        env["CONTEXT_MODE_DIR"] = (
            os.environ.get("HARNESS_FCC_CONTEXT_MODE_DIR") or "/var/lib/orion/context-mode"
        )
    env.pop("DISABLE_COMPACT", None)
    env.pop("DISABLE_AUTO_COMPACT", None)
    # Orion's own read-only Postgres DSN and its FalkorDB graph credentials,
    # allowlisted out of ~/.fcc/.env. `os.environ.copy()` above is the harness
    # CONTAINER's environment and has never carried them (measured live
    # 2026-08-26: 0 matches for ORION_CURIOSITY inside the container), while
    # the file itself is already mounted and already readable from inside a
    # turn -- so this makes reaching them ergonomic, not newly possible. The
    # boundary is enforced by the role and the ACL, not here. See
    # orion/curiosity/sandbox_env.py for the full account, including why the
    # kill switch is the absence of the keys rather than a new flag.
    if fcc_env:
        from orion.curiosity.sandbox_env import inject_curiosity_credentials

        inject_curiosity_credentials(env, fcc_env)
    # The turn's own deadline, in the sandbox, sourced from the code that
    # enforces it. HARNESS_FCC_TIMEOUT_SEC lives in the harness-governor's env
    # and no other service can read it, so any budget a *prompt builder* stated
    # would be a second copy free to drift from the real wall. Stamping it here
    # means the only number Orion ever sees is the one the killer is using.
    #
    # Wall-clock (`time.time()`), not the monotonic clock the timeout loop runs
    # on, because the consumer is `date +%s` inside a Bash tool call. The two
    # can disagree if the host clock steps mid-turn; that is a rounding-level
    # risk on a ~26-minute budget and the alternative is a number the sandbox
    # cannot compare against anything.
    #
    # THE WHOLE-TURN DEADLINE IS NOT THE ONLY WALL, which is why the per-step
    # stall cap is stamped alongside it. `_stream_stall_timeout_sec` bounds a
    # SINGLE readline, and the CLI emits no stream-json line until a step
    # completes -- so one query that runs past it dies with
    # `fcc_stream_stalled` while the whole-turn clock still reads generous. A
    # prompt that showed only the outer number would be encouraging exactly the
    # unbounded single step that trips the inner one.
    #
    # Cleared rather than merely left unset when the caller does not know these:
    # `os.environ.copy()` above would otherwise pass through a value inherited
    # from an enclosing process. Clearing does NOT make the absent state
    # self-evident to a shell -- `$(( $UNSET - $(date +%s) ))` prints a
    # confident negative and exits 0 -- it only makes the wrong number absurd
    # (~-1.8e9) instead of plausible (~-3000). The prompt carries the actual
    # guard, testing for emptiness before doing the arithmetic.
    #
    # The warm chat pool cannot change a live process's env, so it writes the
    # same three values (from `turn_clock_env`, one source for both) to the
    # slot's CLAUDE_ENV_FILE before every turn instead -- see fcc_warm_pool.py.
    for key in TURN_CLOCK_ENV_KEYS:
        env.pop(key, None)
    env.update(
        turn_clock_env(
            turn_budget_sec=turn_budget_sec,
            turn_deadline_epoch=turn_deadline_epoch,
            turn_step_stall_sec=turn_step_stall_sec,
        )
    )
    # Claude Code auto-memory is keyed by working directory, and every FCC turn
    # runs in the same sandbox checkout, so chat replies were reading notes that
    # curiosity/urgent/self-inquiry/mutation runs wrote there -- ungoverned, no
    # provenance (spec 2026-10-06-unified-turn-latency-design.md, L7). Chat
    # replies get it switched off; anything that should reach a conversation
    # comes through recall instead. Investigation turns keep it. Popped rather
    # than left alone otherwise, so a container-wide value cannot silently
    # change investigation turns too.
    if no_transcript:
        env["ORION_TURN_NOT_KEPT"] = "1"    # Orion's own lookups store their words (orion/dig/know.py); not in this turn
    else:
        env.pop("ORION_TURN_NOT_KEPT", None)
    if no_tools or no_transcript or (chat_reply and chat_auto_memory_disabled()):
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    else:
        env.pop("CLAUDE_CODE_DISABLE_AUTO_MEMORY", None)
    if no_tools:
        # Without this the CLI puts the branch, the changed files and the newest commit titles of its folder in front of the model.
        env["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] = "1"
    # DOCKER_HOST is not set per turn: the governor container's own env points every docker
    # call at Orion's Docker door, and the container has no socket (spec 2026-12-03, A1).
    # A2: cold/spawn path stamps X-Orion-Turn via DOCKER_CONFIG (warm path sets a
    # per-generation DOCKER_CONFIG dir in process env and rewrites config.json per turn).
    if corr:
        from orion.harness.turn_docker_config import docker_config_env

        env.update(docker_config_env(corr, Path(tempfile.gettempdir()) / "orion-fcc-docker-config"))
    else:
        env.pop("DOCKER_CONFIG", None)
    return env


@contextlib.contextmanager
def empty_folder() -> Iterator[Path]:
    """Where a turn somebody other than Juniper hears runs: the CLI tells the model its folder, and in a git repo also what is in it.
    A new one for each turn, removed after it, so what one process left there is not in front of the next. Raises when it would be inside
    a repo: such a turn fails and does not start in the wrong place."""
    folder = Path(tempfile.mkdtemp(prefix="orion-empty-turn-")).resolve()
    try:
        if any((parent / ".git").exists() for parent in folder.parents):
            raise RuntimeError("the folder for a turn without tools is inside a git repo")
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


TURN_CLOCK_ENV_KEYS = ("ORION_TURN_BUDGET_SEC", "ORION_TURN_DEADLINE_EPOCH", "ORION_TURN_STEP_STALL_SEC")


def turn_clock_env(
    *,
    turn_budget_sec: Optional[float],
    turn_deadline_epoch: Optional[float],
    turn_step_stall_sec: Optional[float],
) -> Dict[str, str]:
    """The turn's own clock as sandbox env values; a None value is left out."""
    out: Dict[str, str] = {}
    for key, value in zip(TURN_CLOCK_ENV_KEYS, (turn_budget_sec, turn_deadline_epoch, turn_step_stall_sec)):
        if value is not None:
            out[key] = str(int(value))
    return out


def chat_auto_memory_disabled() -> bool:
    """HARNESS_FCC_CHAT_DISABLE_AUTO_MEMORY: keep Claude Code auto-memory out
    of chat-reply turns. Default ON; only an explicit false-y value turns it off."""
    raw = os.environ.get("HARNESS_FCC_CHAT_DISABLE_AUTO_MEMORY", "").strip().lower()
    if not raw:
        return True
    return raw not in {"0", "false", "no", "off"}


def repeat_failure_threshold() -> int:
    """HARNESS_FCC_REPEAT_FAILURE_THRESHOLD: identical failed calls before the
    breaker blocks that call for the rest of the turn. 0 disables it."""
    from orion.fcc.repeat_failure_breaker import DEFAULT_THRESHOLD

    raw = os.environ.get("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_THRESHOLD
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "invalid HARNESS_FCC_REPEAT_FAILURE_THRESHOLD=%r; using default %d", raw, DEFAULT_THRESHOLD
        )
        return DEFAULT_THRESHOLD


def _reading_env_number(key: str, default: float, *, cast=float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return max(0, cast(raw))
    except ValueError:
        logger.warning("invalid %s=%r; using default %s", key, raw, default)
        return default


DEFAULT_READING_REFETCH_LIMIT = 1
DEFAULT_READING_TOOL_WINDOW_FRACTION = 0.5


def reading_refetch_limit() -> int:
    """HARNESS_FCC_READING_REFETCH_LIMIT: successful WebFetches of one URL a
    reading-only turn may make before a repeat is blocked. 0 disables."""
    return int(_reading_env_number("HARNESS_FCC_READING_REFETCH_LIMIT", DEFAULT_READING_REFETCH_LIMIT, cast=int))


def reading_tool_window_fraction() -> float:
    """HARNESS_FCC_READING_TOOL_WINDOW_FRACTION: share of a reading-only turn's
    budget after which new tool calls are blocked. 0 disables; >=1 never closes."""
    return float(_reading_env_number("HARNESS_FCC_READING_TOOL_WINDOW_FRACTION", DEFAULT_READING_TOOL_WINDOW_FRACTION))


def repeat_failure_breaker_argv(
    *,
    correlation_id: str,
    reading_only: bool = False,
    gh_read_only: bool = False,
) -> List[str]:
    """``--settings`` installing the repeat-failing-call PreToolUse hook (all tools).

    Passed as flag settings so it applies regardless of --setting-sources
    (reading-only turns pass an empty source list). See
    orion/fcc/repeat_failure_breaker.py for the rule and the incident.
    Reading-only turns also get the refetch and tool-window rules (seed
    c31227dc, 2026-10-14). Every turn also gets the mesh-edge hook
    (orion/fcc/mesh_edge_hook.py, issue #3409) on Bash, even when the breaker
    is off: it refuses a GitHub write that quotes a core-page or lived-memory
    sentence verbatim. ``gh_read_only`` (session round-up turns) makes that hook refuse
    every GitHub write.
    """
    from orion.fcc.mesh_edge_hook import hook_entry as mesh_edge_hook_entry
    from orion.fcc.repeat_failure_breaker import hook_settings_json

    threshold = repeat_failure_threshold()
    refetch = reading_refetch_limit() if reading_only else 0
    window = reading_tool_window_fraction() if reading_only else 0.0
    pre_tool_use: List[Dict[str, Any]] = []
    if threshold <= 0 and refetch <= 0 and window <= 0:
        logger.info("fcc_repeat_failure_breaker_disabled corr=%s", correlation_id)
    else:
        breaker = json.loads(hook_settings_json(
            threshold=threshold, python_bin=sys.executable,
            refetch_limit=refetch, tool_window_fraction=window,
        ))
        pre_tool_use.extend(breaker["hooks"]["PreToolUse"])
    # Mesh-edge check (issue #3409): every Bash GitHub write is checked for verbatim core-page /
    # lived-memory sentences. Always on: GitHub is public and Orion's gh is authenticated.
    pre_tool_use.append(mesh_edge_hook_entry(sys.executable, gh_read_only=gh_read_only))
    # What Juniper says while the turn runs reaches it after its next step, also after a failed one (orion/fcc/interject.py).
    from orion.fcc.interject import hook_entry as interject_entry

    heard = [interject_entry(sys.executable)]
    # A feeling that won Orion's attention reaches the run they are in, the same way (orion/fcc/feeling_hook.py). The hook
    # does nothing on a turn that the governor did not register for it.
    from orion.fcc import feeling_hook

    if feeling_hook.enabled():
        heard.append(feeling_hook.hook_entry(sys.executable))
    hooks: Dict[str, Any] = {"PreToolUse": pre_tool_use, "PostToolUse": heard, "PostToolUseFailure": heard}
    # Turn-end review (issue #4769): one push back when a Juniper chat turn tries to end. The hook skips
    # every other kind itself (from the governor's per-turn record), so it is the same on every turn and
    # a warm slot can carry it from spawn. The same hook reads what Juniper said last, so it is there also with
    # ORION_TURN_END_REVIEW=off, which it then says itself.
    from orion.fcc.turn_end_review_hook import hook_entry as turn_end_review_entry

    hooks["Stop"] = [turn_end_review_entry(sys.executable)]
    # Map & ways PostToolUse reminder hook (PR #6010 Patch 3): skips disallowed turn kinds and helpers itself.
    # It stands beside the hook that hands over what Juniper said; Claude Code gives Orion the text of both.
    from orion.fcc.map_reminder_hook import hook_entry as map_reminder_hook_entry
    from orion.ways.record import map_reminder_enabled

    if map_reminder_enabled():
        hooks["PostToolUse"] = [*heard, map_reminder_hook_entry(sys.executable)]
    # One --settings flag only: also blanks Claude Code's "Generated with Claude Code" signature.
    return ["--settings", json.dumps({"hooks": hooks, **ATTRIBUTION_BLANK})]


_MESH_EDGE_RULE = re.compile(r"Rule: (.+?)(?::|\.\s*$|\. |$)")


def _log_mesh_edge_refusals(parsed: Dict[str, Any], *, correlation_id: str) -> None:
    """Trace: one log line per tool_result the mesh-edge Bash hook refused, with the rule that matched (Orion, PR
    #4364 r2 Q5: the hook writes its refusal only to stderr, which Claude Code hands back to the model as the
    tool_result; nothing on the harness side recorded it). Query: docker logs orion-athena-harness-governor |
    grep fcc_mesh_edge_refused."""
    from orion.fcc.mesh_edge_hook import BLOCK_MARKER as MESH_EDGE_MARKER

    for err in _extract_tool_result_errors(parsed):
        if MESH_EDGE_MARKER not in err:
            continue
        flat = " ".join(err.split())
        found = _MESH_EDGE_RULE.search(flat)
        rule = found.group(1).strip() if found else ("read-only" if "read-only on GitHub" in flat else "mesh-edge")
        logger.warning("fcc_mesh_edge_refused corr=%s rule=%s detail=%s", correlation_id, rule, flat[:400])


def _log_repeat_failure_blocks(parsed: Dict[str, Any], *, correlation_id: str) -> None:
    """Trace: one log line per tool_result the breaker blocked."""
    from orion.fcc.repeat_failure_breaker import BLOCK_MARKER

    for err in _extract_tool_result_errors(parsed):
        if BLOCK_MARKER in err:
            logger.warning(
                "fcc_repeat_failure_breaker_fired corr=%s detail=%s",
                correlation_id,
                " ".join(err.split())[:400],
            )


async def _arm_write_stamper(
    fcc_env: Dict[str, str], *, reading_only: bool, correlation_id: str
) -> Optional[WriteStamper]:
    """A baselined stamper for this turn, or None (no graph creds, or unreachable).

    Reading-only turns never get the curiosity credentials, so they cannot
    write the graph and get no stamper."""
    if reading_only:
        return None
    stamper = WriteStamper.from_env(fcc_env)
    if stamper is None:
        return None
    if not await asyncio.to_thread(stamper.take_baseline):
        logger.warning(
            "write_stamp_disarmed corr=%s -- no baseline, so this turn's graph "
            "writes will not be stamped (legacy nodes cannot be told apart)",
            correlation_id,
        )
        return None
    return stamper


async def _run_write_stamp(stamper: WriteStamper, *, correlation_id: str, phase: str) -> None:
    count = await asyncio.to_thread(stamper.stamp)
    if count:
        logger.info(
            "write_stamp_applied corr=%s phase=%s stamped=%s total=%s graph=%s",
            correlation_id, phase, count, stamper.stamped_total, stamper.graph_name,
        )


async def run_fcc_turn(
    *,
    prompt: str,
    correlation_id: str,
    fcc_model_label: str | None = None,
    workspace: str,
    fcc_server_url: str,
    auth_token: str,
    claude_bin: str,
    timeout_sec: float,
    stream_read_limit: int = DEFAULT_STREAM_READ_LIMIT,
    reading_binding=None,
    reading_only=False,
    wonder_binding: Optional[Mapping[str, Any]] = None,
    gpu_lease: dict | None = None,
    pool_state: Mapping[str, Any] | None = None,
    chat_reply: bool = False,
    turn_workflow: str | None = None,
    resume_key: str | None = None,
    task_anchor: str | None = None,
    gh_read_only: bool = False,
    gh_no_merge: bool = False,
    max_output_tokens: int | None = None,
    reply_cap: Dict[str, Any] | None = None,
    no_tools: bool = False,
    no_transcript: bool = False,
) -> AsyncIterator[Dict[str, object]]:
    """Orion capability: the actual FCC-Claude process.

    ``no_transcript``: a turn that is not kept ("Don't keep what is said", the Talk panel). A fresh process that writes no transcript and
    no memory, and loads no settings, whose plugins keep notes of their own. So nothing can resume it. Its tools work.

    ``no_tools``: a turn somebody other than Juniper hears (orion/common_ground). A fresh process with no tool, no MCP server, no
    settings or CLAUDE.md, no memory folder and none of Orion's credentials; a call written as text is not resumed.

    ``max_output_tokens``: this turn's cap on one model reply, thinking included, in place of
    HARNESS_FCC_MAX_OUTPUT_TOKENS, on a window of LONG_REPLY_MIN_WINDOW_TOKENS or more. Spawned turns only: a warm chat process keeps the one it started with.
    ``reply_cap``: the caller's dict, filled with the cap such a turn really ran under and the window that decided it. A
    dict, not an event field: a turn that fails or times out has it too.

    ``gh_read_only``: the turn's Bash hook refuses every GitHub write (session round-up turns:
    durable-runs may re-send them, and Hub posts their answer itself).

    ``gh_no_merge``: the gh shim refuses to merge a pull request in this turn (Orion's fix turns). Spawned turns only.

    Spawns `claude -p` against the FCC server and yields step/final/error
    frames from its stream-json output, annotated with context pressure, with
    a per-turn ephemeral MCP config (GitHub/Firecrawl and, when flagged,
    AI Town, GitNexus, Context Mode). This is the lowest seam that still
    speaks Orion frames; below it is a subprocess.

    Runtime evidence: step frames carrying raw stream-json events, fcc_*
    error codes, and final metadata with claude_session_id and exit code.
    Start here when the motor died before producing any steps (spawn, MCP
    preflight, model label, or timeout failures).
    """
    label = str(fcc_model_label or DEFAULT_FCC_MODEL_LABEL).strip() or DEFAULT_FCC_MODEL_LABEL
    env = load_fcc_env(expand_env_path(os.environ.get("HARNESS_FCC_ENV_PATH", "~/.fcc/.env")))
    try:
        model_id = label_to_claude_model_id(label, env)
    except ValueError as exc:
        yield {"type": "error", "error": str(exc), "error_code": "fcc_bad_model_label"}
        return

    # The window the lane's worker is actually serving, so every budget below is the
    # ceiling THIS turn will really hit rather than the container's one-size default.
    # From the GPU pool state the runner read for this turn (stage 6.3; this used to be a
    # GET /routes read): a held turn runs on its granted role, so that role's window; an
    # unheld one, the role its route lands on right now. Best-effort by construction: None
    # (pool unreachable, worker down, non-llamacpp backend) falls the whole chain back to the
    # env ceiling, exactly as before.
    held_role = str((gpu_lease or {}).get("role") or "").strip() or None
    if held_role:
        lane_n_ctx = held_role_window(pool_state, held_role)
    else:
        lane_n_ctx = (await probe_route_runtime(label, env=env, pool_state=pool_state))[1]

    # A lane can be too small to host this turn AT ALL, and that has to be said
    # before spawning rather than discovered as a provider error mid-stream.
    # Live 2026-09-03: `quick` and `metacog` serve n_ctx=4096 while `agent`
    # serves 32768 and `chat`/`harness` serve 131072 -- and `quick` is the
    # COMPUTE dropdown's DEFAULT, so "Mode=Agent with whatever Compute was
    # already selected" lands on 4096 routinely. Real harness prompts measured
    # 6.3k tokens median and 25k at the top, so that lane cannot start one.
    #
    # The comparison uses only values already in hand -- the prompt actually
    # built, and the window the worker actually reported -- so there is no
    # invented minimum-context constant to drift. Deliberately NOT a silent
    # fallback to the default label: quietly running a different model than the
    # operator selected is the exact class of bug this whole patch removes.
    if lane_n_ctx and len(prompt) >= max_context_chars(lane_n_ctx):
        yield {
            "type": "error",
            "error": (
                f"selected compute lane cannot host this turn: prompt is {len(prompt)} chars "
                f"but {model_id} serves only {lane_n_ctx} tokens "
                f"(~{max_context_chars(lane_n_ctx)} chars). Pick a lane with a larger context window."
            ),
            "error_code": "fcc_lane_context_too_small",
            "metadata": {"fcc_model_label": label, "fcc_lane_n_ctx": lane_n_ctx},
        }
        return


    try:
        _preflight_fcc_server(fcc_server_url)
    except RuntimeError as exc:
        yield {"type": "error", "error": str(exc), "error_code": "fcc_spawn_failed"}
        return

    long_answer = bool(max_output_tokens)
    if max_output_tokens and max_context_tokens(lane_n_ctx) < LONG_REPLY_MIN_WINDOW_TOKENS:
        max_output_tokens = None
    if long_answer and reply_cap is not None:
        reply_cap.update(cap=max_output_tokens or fcc_max_output_tokens(), window=max_context_tokens(lane_n_ctx),
                         window_known=bool(lane_n_ctx), lane=held_role or label)

    # One clock for the whole turn, both modes: a warm acquire, a fallback spawn
    # after a failed warm attempt, and the spawn path all count against the same
    # deadline. Wall clock alongside, for the sandbox's `date +%s` comparisons.
    started = time.monotonic()
    deadline = started + float(timeout_sec)
    deadline_epoch = time.time() + float(timeout_sec)
    stall_timeout_sec = _stream_stall_timeout_sec(timeout_sec, max_output_tokens)
    if stream_read_limit < 65536:
        stream_read_limit = 65536
    drive_kwargs: Dict[str, Any] = dict(
        prompt=prompt,
        correlation_id=correlation_id,
        label=label,
        timeout_sec=float(timeout_sec),
        started=started,
        deadline=deadline,
        stall_timeout_sec=stall_timeout_sec,
        lane_n_ctx=lane_n_ctx,
        fcc_env=env,
        reading_only=reading_only,
        workspace=workspace,
        max_output_tokens=max_output_tokens,
        long_answer=long_answer,
    )

    # Warm pool (spec L5): Juniper's chat replies only. Every Unified Chat turn
    # carries a reading binding (orion/hub/turn_orchestrator.py); the warm slot
    # hosts the reading/introspect servers against a per-turn binding file, so
    # the binding no longer forces a spawn. Reading-only turns (an empty MCP
    # config) still spawn.
    fallback_reason: Optional[str] = None
    from orion.harness.fcc_warm_pool import get_warm_pool

    if no_tools:
        warm_decision = "spawn:no_tools"
    elif no_transcript:
        warm_decision = "spawn:no_transcript"
    elif wonder_binding is not None:
        warm_decision = "spawn:wonder"
    elif not chat_reply:
        warm_decision = "spawn:not_chat_reply"
    elif reading_only:
        warm_decision = "spawn:reading_only"
    elif gh_read_only:
        # A warm slot's hooks are fixed when it spawns, without the read-only flag.
        warm_decision = "spawn:gh_read_only"
    elif get_warm_pool() is None:
        warm_decision = "spawn:no_pool_running"
    else:
        warm_decision = "try_warm"
    warm_eligible = warm_decision == "try_warm"
    # One line per turn saying why it did or did not try the warm path; a
    # failed warm attempt adds fcc_warm_pool_fallback with the pool's reason.
    logger.info(
        "fcc_warm_path_decision corr=%s decision=%s chat_reply=%s reading_only=%s has_reading_binding=%s",
        correlation_id, warm_decision, bool(chat_reply), bool(reading_only), reading_binding is not None,
    )
    if warm_eligible:
        warm_turn, fallback_reason = await _acquire_warm_turn(
            model_id=model_id,
            n_ctx=lane_n_ctx,
            correlation_id=correlation_id,
            gpu_lease=gpu_lease,
            fcc_server_url=fcc_server_url,
            auth_token=auth_token,
            fcc_env=env,
            turn_env=turn_clock_env(
                turn_budget_sec=float(timeout_sec),
                turn_deadline_epoch=deadline_epoch,
                turn_step_stall_sec=stall_timeout_sec,
            ),
            reading_binding=reading_binding,
        )
        if warm_turn is not None:
            outcome: Dict[str, Any] = {"retry_spawn": False}
            warm_held: Optional[Dict[str, object]] = None
            try:
                async for frame in _drive_fcc_turn(
                    io=_WarmTurnIO(warm_turn, prompt), outcome=outcome, mcp_config_path=None, **drive_kwargs
                ):
                    if _resume_need(frame, reading_only=reading_only) is not None:
                        warm_held = frame
                        continue
                    yield frame
            finally:
                # Idempotent. Covers a failure/cancel before _drive_fcc_turn's own
                # try (stamper baseline, turn lock): without it the slot stays busy
                # forever with the turn's lease still bound on the relay.
                await warm_turn.release()
            if warm_held is not None or not outcome["retry_spawn"]:
                if warm_held is not None:
                    # The warm slot is already released (and /clear-ed for the next turn); its
                    # session transcript stays on disk, so the resume is a `--resume` spawn.
                    try:
                        resume_env = _build_subprocess_env(
                            chat_reply=chat_reply, gpu_lease=gpu_lease, correlation_id=correlation_id,
                            n_ctx=lane_n_ctx, fcc_server_url=fcc_server_url, auth_token=auth_token,
                            fcc_env=None if reading_only else env, turn_budget_sec=float(timeout_sec),
                            turn_deadline_epoch=deadline_epoch, turn_step_stall_sec=stall_timeout_sec,
                            gh_read_only=gh_read_only,
                        )
                    except Exception:  # noqa: BLE001 -- never lose the held final
                        logger.warning("fcc_warm_resume_env_failed corr=%s", correlation_id, exc_info=True)
                        yield warm_held
                        return
                    async for frame in _resume_held_final(
                        warm_held,
                        correlation_id=correlation_id, reading_only=reading_only,
                        reading_binding=reading_binding, deadline=deadline, started=started,
                        stall_timeout_sec=stall_timeout_sec, claude_bin=claude_bin, model_id=model_id,
                        gh_read_only=gh_read_only,
                        # The warm process never carried the anchor; the resume adds nothing new.
                        task_anchor=None, workspace=workspace, stream_read_limit=stream_read_limit,
                        drive_kwargs=drive_kwargs, spawn_env=resume_env,
                    ):
                        yield frame
                return
            fallback_reason = "warm_process_died_before_first_event"
    if fallback_reason is not None:
        logger.warning("fcc_warm_pool_fallback corr=%s reason=%s", correlation_id, fallback_reason)

    mcp_config_path: Optional[Path] = None
    try:
        from orion.fcc.mcp_config import McpPreflightError

        mcp_config_path = None if no_tools else _maybe_render_mcp_config(
            correlation_id=correlation_id,
            **({"wonder_binding": wonder_binding} if wonder_binding is not None else {}),
            **({"reading_binding": reading_binding, "reading_only": reading_only}
               if wonder_binding is None and (reading_binding is not None or reading_only) else {}),
        )
    except McpPreflightError as exc:
        yield {"type": "error", "error": str(exc), "error_code": exc.error_code}
        return

    # A durable run's retry picks its killed session back up (session_resume.py).
    # Spawn path only: chat replies are warm-pooled and have no resume key.
    session_plan = None
    if resume_key and not chat_reply and not no_tools and not no_transcript:
        from orion.harness import session_resume

        try:
            # Off the event loop: a compaction reads the whole transcript (MBs) under the run's lock.
            session_plan = await asyncio.to_thread(
                session_resume.plan_attempt,
                str(resume_key),
                # Headroom: the resumed turn still has to do its remaining work.
                window_chars=int(max_context_chars(lane_n_ctx) * 0.6) if lane_n_ctx else None,
                prompt_chars=len(prompt or ""),
            )
        except Exception:  # noqa: BLE001 -- fall back to a plain turn
            logger.warning("fcc_session_resume_plan_failed corr=%s", correlation_id, exc_info=True)
        else:
            if session_plan.resume:
                # The live context is the whole resumed transcript, not just the short
                # continuation prompt, or the ceiling guard would start at ~0.
                found = session_resume.find_transcript(session_resume.claude_home(), session_plan.session_id)
                drive_kwargs["context_seed_chars"] = session_resume.transcript_chars_estimate(found) if found else 0
            elif session_plan.carry:
                # Too big to reload: a fresh session gets the task plus a digest of what the killed one did.
                prompt = session_resume.compacted_prompt(prompt, session_plan)
                drive_kwargs["prompt"] = prompt
            logger.info(
                "fcc_session_resume_decision corr=%s key=%s resumed=%s resumes=%s reason=%s seed_chars=%s "
                "carry_chars=%s",
                correlation_id, resume_key, session_plan.resume, session_plan.resumes, session_plan.reason,
                drive_kwargs.get("context_seed_chars", 0), len(session_plan.carry),
            )
            # The decision above is made before the CLI starts. The drive compares it
            # with the session id the CLI's result event reports, and keeps the
            # durable run's key and generation on that same record.
            drive_kwargs["requested_session_id"] = session_plan.session_id
            drive_kwargs["resume_requested"] = bool(session_plan.resume)
            drive_kwargs["resume_key"] = str(resume_key)
            drive_kwargs["generation"] = int(session_plan.generation)
            drive_kwargs["plan_session_id"] = session_plan.session_id
            drive_kwargs["resume_reason"] = session_plan.reason
            drive_kwargs["resumes"] = int(session_plan.resumes)
            drive_kwargs["carry_chars"] = len(session_plan.carry)
            drive_kwargs["drives"] = 1
    argv = build_claude_argv(
        claude_bin=claude_bin,
        model_id=model_id,
        prompt=prompt,
        correlation_id=correlation_id,
        reading_only=reading_only,
        wonder_only=wonder_binding is not None,
        mcp_config_path=mcp_config_path,
        session_plan=session_plan,
        task_anchor=None if wonder_binding is not None or no_tools else task_anchor,
        gh_read_only=gh_read_only,
        no_tools=no_tools,
        no_transcript=no_transcript,
    )
    if task_anchor and not no_tools:
        logger.info("fcc_task_anchor corr=%s chars=%s", correlation_id, len(task_anchor))
        drive_kwargs["task_anchor_chars"] = len(task_anchor)
    spawn_env = _build_subprocess_env(
        chat_reply=chat_reply,
        turn_workflow=turn_workflow,
        gpu_lease=gpu_lease,
        correlation_id=correlation_id,
        n_ctx=lane_n_ctx,
        fcc_server_url=fcc_server_url,
        auth_token=auth_token,
        # Already loaded above for the model label; passed on so the
        # curiosity credentials reach the subprocess too.
        fcc_env=None if reading_only or no_tools else env,
        no_tools=no_tools,
        no_transcript=no_transcript,
        turn_budget_sec=float(timeout_sec),
        turn_deadline_epoch=deadline_epoch,
        turn_step_stall_sec=stall_timeout_sec,
        gh_read_only=gh_read_only,
        gh_no_merge=gh_no_merge,
        max_output_tokens=max_output_tokens,
    )
    with empty_folder() if no_tools else contextlib.nullcontext(workspace) as cwd:
        io = _SpawnTurnIO(argv, cwd=str(cwd), env=spawn_env, limit=stream_read_limit, claude_bin=claude_bin)
        held_final: Optional[Dict[str, object]] = None
        words = _WonderWords(wonder_binding) if wonder_binding is not None else None
        async for frame in _drive_fcc_turn(
            io=io, outcome={"retry_spawn": False}, mcp_config_path=mcp_config_path, **drive_kwargs
        ):
            if words is not None:
                frame = words.take(frame)
            if not no_tools and not no_transcript and _resume_need(frame, reading_only=reading_only) is not None:
                # The session's end is recorded on whichever frame finally leaves (below), so a resume
                # that is killed reads `interrupted` and a durable retry picks the session back up.
                held_final = frame
                continue
            if session_plan is not None and frame.get("type") in ("final", "error"):
                frame = _record_session_end(frame, resume_key=str(resume_key), plan=session_plan)
            yield frame
        if held_final is None:
            return
        async for frame in _resume_held_final(
            held_final,
            correlation_id=correlation_id, reading_only=reading_only, reading_binding=reading_binding,
            deadline=deadline, started=started, stall_timeout_sec=stall_timeout_sec, claude_bin=claude_bin,
            model_id=model_id, task_anchor=task_anchor, workspace=workspace, stream_read_limit=stream_read_limit,
            drive_kwargs=drive_kwargs, spawn_env=spawn_env, gh_read_only=gh_read_only, wonder_binding=wonder_binding,
        ):
            if words is not None:
                frame = words.take(frame, resumed=True)
            if session_plan is not None and frame.get("type") in ("final", "error"):
                frame = _record_session_end(frame, resume_key=str(resume_key), plan=session_plan)
            yield frame


class _WonderWords:
    """All Orion wrote in one wonder turn. The CLI's answer is only the last message, so a pick or a thought written before
    reaching for a hand was lost. A page that ends on a call that never ran is not finished, and is given back as it is."""

    def __init__(self, binding: Mapping[str, Any]) -> None:
        self.said: List[str] = []
        self.page_turn = bool(binding.get("page_turn"))

    def take(self, frame: Dict[str, object], *, resumed: bool = False) -> Dict[str, object]:
        """``resumed``: no resume is left, so an answer that still ends on a text call is given without the call."""
        from orion.curiosity.wonder import MESSAGE_BREAK, MESSAGE_MARK, without_reach

        if frame.get("type") == "step":
            raw = (frame.get("step") or {}).get("raw") or {}  # type: ignore[union-attr]
            text = _text_blocks_from_assistant(raw) if raw.get("type") == "assistant" else ""
            text = without_reach(text.replace(MESSAGE_MARK, " "))  # a call written as text never ran
            if text:
                self.said.append(text)
            return frame
        answer = str(frame.get("llm_response") or "").replace(MESSAGE_MARK, " ").strip()
        last = without_reach(answer)
        if (frame.get("type") != "final" or not self.said or (text_tool_call(answer) and not resumed)
                or (last != answer and self.page_turn)):
            return frame
        if last and last != self.said[-1]:
            self.said.append(last)
        return {**frame, "llm_response": MESSAGE_BREAK.join(self.said)}


RESUME_TEXT_TOOL_CALL = "text_tool_call"


def _resume_need(frame: Mapping[str, Any], *, reading_only: bool) -> Optional[Tuple[str, Optional[str]]]:
    """Why a final frame needs the turn's one resume, as ``(reason, tool)``, or None.

    Reading turns: ``reading_resume_need`` (an undeclared tool, or not the JSON asked for).
    Every other turn: a final that ENDS on a ``<tool_call>`` -- Strata only leaves a call as
    text when it could not read it as a call of a declared tool, so it never ran."""
    if frame.get("type") != "final":
        return None
    text = frame.get("llm_response")
    if reading_only:
        return reading_resume_need(text)
    tool = text_tool_call(text)
    return (RESUME_TEXT_TOOL_CALL, tool) if tool else None


def _with_metadata(frame: Mapping[str, Any], **extra: Any) -> Dict[str, object]:
    return {**frame, "metadata": {**dict(frame.get("metadata") or {}), **extra}}


async def _resume_held_final(
    held_final: Dict[str, object],
    *,
    correlation_id: str,
    reading_only: bool,
    reading_binding: Any,
    deadline: float,
    started: float,
    stall_timeout_sec: float,
    claude_bin: str,
    model_id: str,
    task_anchor: Optional[str],
    workspace: str,
    stream_read_limit: int,
    drive_kwargs: Dict[str, Any],
    spawn_env: Dict[str, str],
    gh_read_only: bool = False,
    wonder_binding: Optional[Mapping[str, Any]] = None,
) -> AsyncIterator[Dict[str, object]]:
    """Resume, once, the CLI session behind a held final; yield the frames that replace it.

    Once only, for any reason: the resumed turn's answer is final whatever it says. Yields
    ``held_final`` (stamped with why) when a resume is impossible. For an ordinary turn the
    runner turns a still-unexecuted text call into a cut-short draft (orion/harness/runner.py)."""
    reason, tool = _resume_need(held_final, reading_only=reading_only) or (RESUME_NOT_JSON, None)
    skipped_key = "fcc_reading_resume_skipped" if reading_only else "fcc_text_tool_call_resume_skipped"
    session_id = str((held_final.get("metadata") or {}).get("claude_session_id") or "")
    from orion.harness import session_resume

    found = None
    if session_id:
        try:
            found = session_resume.find_transcript(session_resume.claude_home(), session_id)
        except Exception:  # noqa: BLE001 -- treated as missing: `--resume` would only fail on it
            found = None
    skip = None
    if not session_id:
        skip = "no_session"
    elif deadline - time.monotonic() < min(float(stall_timeout_sec), RESUME_MIN_BUDGET_SEC):
        # Too little time left: a resume would only end in a bare timeout that loses the cause.
        skip = "deadline"
    elif found is None:
        # `claude --resume` would exit "No conversation found" and replace a usable held final.
        skip = "no_transcript"
    if skip:
        # Stamped, so "resume skipped" reads differently from "resume never needed".
        skipped = {"reason": skip, "need": reason, **({"tool": tool} if tool else {})}
        logger.warning("%s corr=%s reason=%s need=%s tool=%s", skipped_key,
                       correlation_id, skip, reason, tool or "-")
        yield _with_metadata(held_final, **{skipped_key: skipped})
        return
    if reason == RESUME_UNDECLARED_TOOL:
        logger.warning("fcc_reading_undeclared_tool_resume corr=%s tool=%s session=%s",
                       correlation_id, tool, session_id)
        note = UNDECLARED_TOOL_NOTE.format(tool=tool)
        record_key = "fcc_undeclared_tool_resume"
    elif reason == RESUME_TEXT_TOOL_CALL:
        logger.warning("fcc_text_tool_call_resume corr=%s tool=%s session=%s", correlation_id, tool, session_id)
        note = wonder_text_call_note(str(tool), wonder_binding) if wonder_binding is not None else text_tool_call_note(str(tool))
        record_key = "fcc_text_tool_call_resume"
    else:
        logger.warning("fcc_reading_json_resume corr=%s session=%s chars=%s", correlation_id, session_id,
                       len(str(held_final.get("llm_response") or "")))
        note = JSON_ONLY_NOTE
        record_key = "fcc_reading_json_resume"
    try:
        seed_chars = session_resume.transcript_chars_estimate(found)
    except Exception:  # noqa: BLE001 -- the ceiling guard re-anchors on observed usage
        seed_chars = 0
    try:
        if reading_only:
            resume_mcp = _maybe_render_mcp_config(correlation_id=correlation_id, reading_binding=reading_binding,
                                                  reading_only=True)
        else:
            # Same kwargs the spawn path renders with (run_fcc_turn).
            resume_mcp = _maybe_render_mcp_config(
                correlation_id=correlation_id,
                **({"wonder_binding": wonder_binding} if wonder_binding is not None else {}),
                **({"reading_binding": reading_binding} if reading_binding is not None else {}),
            )
    except Exception:  # noqa: BLE001 -- McpPreflightError included: keep the original answer
        logger.warning("fcc_resume_mcp_failed corr=%s reason=%s", correlation_id, reason, exc_info=True)
        yield _with_metadata(held_final, **{skipped_key: {"reason": "mcp_config", "need": reason}})
        return
    resume_argv = build_claude_argv(
        claude_bin=claude_bin, model_id=model_id, prompt=note, correlation_id=correlation_id,
        reading_only=reading_only, wonder_only=wonder_binding is not None, mcp_config_path=resume_mcp,
        task_anchor=None if wonder_binding is not None else task_anchor,
        resume_session_id=session_id, gh_read_only=gh_read_only,
    )
    # Own start time, so the resumed final's spawn/first-event timings are its own process's.
    # Override the session this process asks for. resume_requested becomes true
    # for this process even when the plan started fresh. The plan's id, reason,
    # resumes, generation, and resume key stay. resumes 0 is still that fresh
    # start. drives=2 marks the second process. Chat has no resume key, so it
    # still writes no continuation record.
    resume_kwargs = {**drive_kwargs, "prompt": note, "context_seed_chars": seed_chars,
                     "started": time.monotonic(),
                     "requested_session_id": session_id, "resume_requested": True, "drives": 2}
    held_meta = held_final.get("metadata") or {}
    resume_record: Dict[str, Any] = {
        "session_id": session_id,
        "held_text": str(held_final.get("llm_response") or "")[:500],
        # The first run's own numbers; the resumed final's metadata describes the second run.
        "held_metadata": {k: v for k, v in dict(held_meta).items()
                          if isinstance(v, (str, int, float, bool)) or v is None},
    }
    if tool:
        resume_record["tool"] = tool
    resume_io = _SpawnTurnIO(resume_argv, cwd=workspace, env=spawn_env, limit=stream_read_limit, claude_bin=claude_bin)
    resumed_steps = 0
    async for frame in _drive_fcc_turn(
        io=resume_io, outcome={"retry_spawn": False}, mcp_config_path=resume_mcp, **resume_kwargs
    ):
        ftype = frame.get("type")
        if ftype not in ("final", "error"):
            resumed_steps += 1
            yield frame
            continue
        exit_code = (frame.get("metadata") or {}).get("exit_code")
        if (ftype == "error" and not reading_only and resumed_steps == 0
                and not (isinstance(exit_code, int) and exit_code < 0)):
            # The resume run did nothing and failed on its own (not a kill a durable retry should
            # resume): keep the held final, which the runner turns into a cut-short draft.
            logger.warning("fcc_text_tool_call_resume_failed corr=%s code=%s", correlation_id,
                           frame.get("error_code"))
            yield _with_metadata(held_final, **{skipped_key: {
                "reason": "resume_failed", "need": reason, "error_code": frame.get("error_code")}})
            continue
        # The turn is both runs: a second one that was refused at once does not undo that a model answered the first.
        served = (frame.get("metadata") or {}).get("fcc_served_model") or held_meta.get("fcc_served_model")
        frame = _with_metadata(frame, **{record_key: resume_record, "fcc_served_model": served,
                                         "duration_ms": int((time.monotonic() - started) * 1000)})  # both runs
        yield frame


def _record_session_end(frame: Dict[str, object], *, resume_key: str, plan: Any) -> Dict[str, object]:
    """Close the attempt's resume record and stamp the decision on the frame.

    A SIGKILL cancel DOES reach here, as an `fcc_nonzero_exit` frame with a
    negative exit code -> `interrupted`. A generator cancelled mid-stream never
    does, which leaves the record `running` (also resumable). A context-ceiling
    death is recorded so it is not resumed into the same full window.
    """
    from orion.harness import session_resume

    code = str(frame.get("error_code") or "") if frame.get("type") == "error" else ""
    exit_code = (frame.get("metadata") or {}).get("exit_code")
    if code in (FCC_CONTEXT_CEILING_ERROR_CODE, LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE):
        state = session_resume.STATE_CEILING
    elif code and isinstance(exit_code, int) and exit_code < 0:
        # Killed by an outside signal (a cancel's SIGKILL, OOM, restart): the
        # governor reports it failed and the durable run retries -- resume it.
        state = session_resume.STATE_INTERRUPTED
    else:
        # Finished, or ended by the motor's own verdict (timeout, stall, line
        # limit, a CLI that errored on its own). The governor finalizes those,
        # so the turn is DONE: a later request under this key is a new turn.
        state = session_resume.STATE_COMPLETED
    try:
        session_resume.mark_end(resume_key, state, plan=plan)
    except Exception:  # noqa: BLE001 -- bookkeeping must not break the turn
        logger.warning("fcc_session_resume_mark_end_failed key=%s", resume_key, exc_info=True)
    metadata = dict(frame.get("metadata") or {})
    metadata["session_resume"] = {**plan.metadata(), "ended": state}
    return {**frame, "metadata": metadata}


# The only tools a reading-only (source-model) turn is given: it reads untrusted pages, so no shell,
# filesystem, graph tools or operator MCP servers (build_claude_argv).
READING_ONLY_TOOLS = ("WebFetch", "WebSearch")
# A resume needs at least this long (or the stall window, if shorter) left on the turn deadline.
RESUME_MIN_BUDGET_SEC = 60.0

_TOOL_CALL_NAME = re.compile(
    r"<tool_call>\s*(?:<function=([\w.:-]+)>|\{\s*\"name\"\s*:\s*\"([\w.:-]+)\")", re.S)

# Sent once, on the resumed session, when a reading turn's answer was a call to a tool it was never
# given. Live 2026-10-31 (Qwen3.8-Flash-Next on Strata): WebFetch said a PDF was "also saved to
# /root/.claude/.../tool-results/...", the model planned to pdftotext it and wrote a Bash call; Bash
# was not declared, so the call came back as the turn's final text and the reading failed (4 of 57).
UNDECLARED_TOOL_NOTE = (
    "You wrote a call to {tool}, which does not exist in this reading. Only WebFetch and WebSearch "
    "exist here; there is no shell, and files the tools say they saved locally cannot be opened. "
    "Do not call any other tool. Answer now from what you have already read, in the format the task "
    "asked for, and say what you could not read."
)


# Sent once, on the resumed session, when a reading turn's final answer is not the JSON object its
# task asked for (orion/harness/structured_output.py, the same check finalize applies). Live
# 2026-10-31..11-03 (Qwen3.8-Flash-Next on Strata): 19 readings failed "Could not parse JSON object
# from LLM text" -- 10 answered in prose ("Stance pass -- ...", "Now writing the Stage 2 output."),
# 5 wrote a JSON object with a syntax error (a single-quoted string, an unquoted key).
JSON_ONLY_NOTE = (
    "Your last message was not the JSON object this reading's task asked for, so nothing could use "
    "it. Reply now with only that JSON object, nothing else: no prose before or after it, no code "
    "fence, no tool calls. Use what you have already read. Every key and string in double quotes."
)

RESUME_UNDECLARED_TOOL = "undeclared_tool"
RESUME_NOT_JSON = "not_json"


def reading_resume_need(text: object) -> Optional[Tuple[str, Optional[str]]]:
    """Why a reading turn's final answer needs its one resume, as ``(reason, tool)``, or None.

    An undeclared tool call wins (its note names the tool). Otherwise a final that finalize's
    structured-output check would reject is resumed for the JSON object. Every ``reading_only``
    turn carries that contract: the governor finalizes it with ``preserve_structured_output``.
    """
    tool = undeclared_tool_call(text, READING_ONLY_TOOLS)
    if tool:
        return RESUME_UNDECLARED_TOOL, tool
    if not is_structured_output(text):
        return RESUME_NOT_JSON, None
    return None


# Sent once, on the resumed session, when an ordinary (non-reading) turn's answer was a tool call
# written as text. Live 2026-10-31..11-03 (Strata, Qwen3.8-Flash-Next): 23 turns, every one a
# context-mode MCP tool (ctx_batch_execute 14, ctx_execute 7, ctx_execute_file 1, ctx_search 1).
# FCC spawns run with ENABLE_TOOL_SEARCH=true (orion/fcc/context_budget.py), so an MCP tool's schema
# is only sent to the model after ToolSearch loads it. The model called those tools by name without
# loading them; Strata reads a call only for a tool the request declared (its tool_calls_unread
# counter on the chat engine read exactly 23), so the call came back as text, the CLI ended the turn
# on it and finalize "repaired" the raw call into a summary of work that never happened.
UNLOADED_TOOL_NOTE = (
    "Your last message was a call to {tool}, written as plain text. It did not run: {tool} was not "
    "loaded in this session, so nothing executed and you have no result from it. MCP tools (names "
    "that start with mcp__) must be loaded before use: call ToolSearch with the query "
    "\"select:{tool}\", then call {tool} again. Or do the same step with Bash or Read. Then "
    "continue the task you were working on and finish it."
)
# Any other name: it may not exist, or the call may be in a form the engine did not read.
OTHER_TEXT_TOOL_NOTE = (
    "Your last message was a call to {tool}, written as plain text. It did not run, so nothing "
    "executed and you have no result from it. Make the call again as a real tool call, or do the "
    "same step another way (Bash, Read, or ToolSearch to find the right tool). Then continue the "
    "task you were working on and finish it."
)


def text_tool_call(text: object) -> Optional[str]:
    """The tool named by a ``<tool_call>`` that ``text`` ENDS on, else None.

    A final answer that ends on a call is a call the CLI never ran: Strata only turns a call into a
    real tool_use when the request declared that tool, so anything else comes back as text. Covers
    the Qwen XML (``<function=NAME>``) and JSON (``{"name": ...}``) forms."""
    body = str(text or "").rstrip()
    # Only an answer that ENDS on a call: a JSON answer quoting tool-call syntax ends in `"}`, and
    # must never be thrown away for a resume.
    if not body.endswith("</tool_call>"):
        return None
    last = body.rfind("<tool_call>")
    m = _TOOL_CALL_NAME.match(body, last) if last >= 0 else None
    return (m.group(1) or m.group(2)) if m else None


def undeclared_tool_call(text: object, declared: Iterable[str]) -> Optional[str]:
    """The tool a trailing ``<tool_call>`` in ``text`` names when that tool is not in ``declared``, else None."""
    name = text_tool_call(text)
    return name if name and name not in set(declared) else None


def text_tool_call_note(tool: str) -> str:
    """The resume note for an ordinary turn whose answer was a text call to ``tool``."""
    template = UNLOADED_TOOL_NOTE if tool.startswith("mcp__") else OTHER_TEXT_TOOL_NOTE
    return template.format(tool=tool)


def wonder_text_call_note(tool: str, binding: Mapping[str, Any]) -> str:
    """The resume note inside a wonder sitting, where the hands are the only tools and nothing is a task to finish."""
    from orion.wonder.hands import called_names

    names = ", ".join(called_names(allow_living_it=bool(binding.get("allow_living_it"))))
    return (
        f"You reached for {tool}, but it was written as plain text, so nothing happened and nothing came back. "
        f"The whole names are: {names}. Reach again if you still want to, or leave it. Then go on from where you were."
    )


def build_claude_argv(
    *,
    claude_bin: str,
    model_id: str,
    prompt: Optional[str],
    correlation_id: str,
    reading_only: bool = False,
    wonder_only: bool = False,
    mcp_config_path: Optional[Path] = None,
    session_plan: Any = None,
    task_anchor: Optional[str] = None,
    resume_session_id: Optional[str] = None,
    gh_read_only: bool = False,
    no_tools: bool = False,
    no_transcript: bool = False,
) -> List[str]:
    """The ``claude`` argv for one FCC turn.

    ``resume_session_id``: continue that CLI session with ``prompt`` as the next user message.

    ``prompt=None`` builds the warm pool's long-lived streaming-input process
    (``--input-format stream-json``; prompts arrive on stdin). Everything after
    the prompt is identical in both modes, so a warm chat process runs with the
    same tools, settings sources, breaker hook, MCP servers and permissions a
    spawned chat turn gets.
    """
    if prompt is None:
        argv = [claude_bin, "-p", "--input-format", "stream-json"]
    elif resume_session_id:
        argv = [claude_bin, "-p", prompt, "--resume", resume_session_id]
    elif session_plan is not None and session_plan.resume:
        # The task is already in the resumed transcript; say only what happened.
        from orion.harness.session_resume import continuation_prompt

        argv = [claude_bin, "-p", continuation_prompt(session_plan), "--resume", session_plan.session_id]
    elif session_plan is not None:
        argv = [claude_bin, "-p", prompt, "--session-id", session_plan.session_id]
    else:
        argv = [claude_bin, "-p", prompt]
    argv.extend(["--output-format", "stream-json", "--verbose", "--model", model_id])
    if prompt is not None and _skills_disabled():
        # The CLI lists its own coding skills (claude-api, keybindings-help, ...) in every turn's
        # context and has no per-skill filter. Orion has no skills of its own; 0 Skill calls in 5,056
        # governor transcripts. Dropping the list frees ~6k chars of a 64k-token window.
        # NOT for the warm pool (prompt=None): the flag also turns the built-in `/clear` into plain
        # text, so the pool's reset handshake (conversation_reset) never arrives (proved live 2026-10-16).
        argv.append("--disable-slash-commands")
    if task_anchor:
        # System-prompt text is never rewritten by CLI compaction (orion/harness/task_anchor.py).
        argv.extend(["--append-system-prompt", task_anchor])
    if wonder_only or no_tools:
        # Wonder sitting (design section 3): zero built-in tools (no Bash, no Read, no Web, no Task),
        # strict MCP config with ONLY the wonder hands server. ``no_tools``: no server either.
        argv.extend(["--tools", "", "--strict-mcp-config", "--setting-sources", ""])
    elif reading_only:
        # Source models can fetch/search, but cannot reach shell, filesystem,
        # graph tools, memory writers or operator-installed MCP servers/plugins.
        argv.extend(["--tools", ",".join(READING_ONLY_TOOLS), "--strict-mcp-config", "--setting-sources", ""])
    else:
        argv.extend(["--setting-sources", ""] if no_transcript else setting_sources_argv("HARNESS_FCC_SETTING_SOURCES"))
        # Orion's repo sub-agent (#3650): project scope stays off, so pass the agent itself.
        argv.extend(fcc_agents_argv("HARNESS_FCC_REPO_AGENT_ENABLED"))
    if no_tools or no_transcript:
        # No transcript of it on disk: nothing resumes such a turn, and no later one may find it.
        argv.append("--no-session-persistence")
    if not wonder_only and not no_tools:
        argv.extend(repeat_failure_breaker_argv(
            correlation_id=correlation_id, reading_only=reading_only, gh_read_only=gh_read_only,
        ))
    if mcp_config_path is not None:
        extra_allowed_tools: Optional[List[str]] = None
        if not reading_only and not wonder_only and not no_transcript and _env_truthy("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED"):
            # Claude Code 2.1 pre-approval pattern is the bare server name,
            # mirroring mcp_allowed_tool_patterns; the plugin-owned server is
            # not in the rendered config, so pre-approve it explicitly.
            extra_allowed_tools = [f"mcp__{mcp_names.CONTEXT_MODE_PLUGIN}"]
        extend_mcp_argv(argv, mcp_config_path, extra_allowed_tools=extra_allowed_tools)
    if _should_skip_claude_permissions():
        perm = claude_permission_argv(auto_approve=True)
        if perm:
            model_idx = argv.index("--model")
            for offset, token in enumerate(perm):
                argv.insert(model_idx + offset, token)
    return argv


def relay_binding_for_turn(
    *,
    correlation_id: str,
    gpu_lease: dict | None,
    fcc_server_url: str,
    auth_token: str,
):
    """What the warm relay must do for this turn's requests.

    Same upstream/credential rule as `_build_subprocess_env`: a leased turn goes
    straight to llm-gateway with the lease header (FCC's proxy forwards no
    headers) and a placeholder token; anything else goes to the FCC server with
    its own token.
    """
    from orion.harness.fcc_warm_relay import RelayTurnBinding, RelayUpstream
    from orion.llm.resource_lease import encode_gpu_lease_header

    if gpu_lease is not None:
        return RelayTurnBinding(
            correlation_id=str(correlation_id),
            upstream=RelayUpstream(
                base_url=os.environ.get("HARNESS_LLM_GATEWAY_URL", "http://llm-gateway:8210").rstrip("/"),
                auth_token="orion-resource-lease",
            ),
            gpu_lease_header=encode_gpu_lease_header(gpu_lease),
        )
    return RelayTurnBinding(
        correlation_id=str(correlation_id),
        upstream=default_relay_upstream(fcc_server_url=fcc_server_url, auth_token=auth_token),
    )


def default_relay_upstream(*, fcc_server_url: str, auth_token: str):
    """The FCC upstream with the credentials a spawned non-leased turn would send."""
    from orion.harness.fcc_warm_relay import RelayUpstream

    return RelayUpstream(
        base_url=str(fcc_server_url).rstrip("/"),
        auth_token=auth_token,
        # A spawned turn inherits the container's ANTHROPIC_API_KEY (if any) on the
        # non-leased path; the leased path pops it. Mirror that.
        api_key=(os.environ.get("ANTHROPIC_API_KEY") or None),
    )


async def _acquire_warm_turn(
    *,
    model_id: str,
    n_ctx: Optional[int],
    correlation_id: str,
    gpu_lease: dict | None,
    fcc_server_url: str,
    auth_token: str,
    fcc_env: Dict[str, str],
    turn_env: Dict[str, str],
    reading_binding: Any = None,
) -> Tuple[Optional[Any], Optional[str]]:
    """(warm turn, None) on a hit; (None, reason) on a miss; (None, None) when no pool runs here."""
    from orion.harness.fcc_warm_pool import get_warm_pool

    pool = get_warm_pool()
    if pool is None:
        return None, None
    try:
        binding = relay_binding_for_turn(
            correlation_id=correlation_id,
            gpu_lease=gpu_lease,
            fcc_server_url=fcc_server_url,
            auth_token=auth_token,
        )
        return await pool.acquire(
            model_id=model_id,
            n_ctx=n_ctx,
            correlation_id=correlation_id,
            binding=binding,
            turn_env=turn_env,
            fcc_env=fcc_env,
            reading_binding=reading_binding,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 -- any pool failure falls back to a spawn
        logger.warning("fcc_warm_pool_acquire_error corr=%s error=%r", correlation_id, exc, exc_info=True)
        return None, f"acquire_error:{type(exc).__name__}"


# Linux refuses any single exec argument longer than MAX_ARG_STRLEN (32 pages = 131,072 bytes)
# with E2BIG, before the process exists. A prompt past this size goes in on stdin instead
# (`claude -p` with no positional prompt reads it from stdin). Margin under the kernel limit.
# This is the per-argument limit only; the argv+env total (ARG_MAX, ~2 MB) is far off.
ARGV_PROMPT_MAX_BYTES = 100_000


def split_oversized_prompt(argv: List[str]) -> Tuple[List[str], Optional[bytes]]:
    """``argv`` without its ``-p`` prompt when that prompt cannot be one exec argument.

    Returns ``(argv, None)`` unchanged for a prompt that fits, or for argv with no
    positional prompt (the warm pool's ``-p --input-format ...``)."""
    try:
        idx = argv.index("-p") + 1
    except ValueError:
        return argv, None
    if idx >= len(argv) or argv[idx].startswith("--"):
        return argv, None
    data = argv[idx].encode("utf-8")
    if len(data) <= ARGV_PROMPT_MAX_BYTES:
        return argv, None
    return argv[:idx] + argv[idx + 1:], data


class _SpawnTurnIO:
    """Today's path: one ``claude -p <prompt>`` process per turn, ends at EOF.

    An oversized prompt goes in on stdin (``split_oversized_prompt``)."""

    mode = "spawn"

    def __init__(self, argv: List[str], *, cwd: str, env: Dict[str, str], limit: int, claude_bin: str) -> None:
        self.argv, self.stdin_prompt = split_oversized_prompt(argv)
        self.cwd = cwd
        self.env = env
        self.limit = limit
        self.claude_bin = claude_bin
        self.proc: Any = None
        self.died_before_output = False
        self._stdin_writer: Optional[asyncio.Future] = None

    async def start(self) -> Any:
        stdin_kw = {"stdin": asyncio.subprocess.PIPE} if self.stdin_prompt is not None else {}
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv,
            cwd=self.cwd,
            env=self.env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=self.limit,
            # Its own process group, so a kill reaches the tool children too (_kill_tree).
            start_new_session=True,
            **stdin_kw,
        )
        self.proc._orion_pgid = getattr(self.proc, "pid", None)  # start_new_session: its pid is its group id
        assert self.proc.stdout is not None
        if self.stdin_prompt is not None:
            logger.info("fcc_prompt_on_stdin bytes=%s", len(self.stdin_prompt))
            # In the background: a CLI that hangs before reading must still meet the turn's
            # stall timer and deadline in the readline loop, which only start once we return.
            self._stdin_writer = asyncio.ensure_future(self._write_stdin(self.proc.stdin, self.stdin_prompt))
        return self.proc

    @staticmethod
    async def _write_stdin(stdin: Any, data: bytes) -> None:
        try:
            stdin.write(data)
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # The CLI exited (or was killed) before reading its prompt; its exit code and
            # stderr tell why.
            pass
        finally:
            stdin.close()

    async def readline(self) -> bytes:
        return await self.proc.stdout.readline()

    def kill(self) -> None:
        _kill_tree(self.proc)

    async def wait(self) -> int:
        return await self.proc.wait()

    async def stderr_snippet(self) -> str:
        stderr_stream = getattr(self.proc, "stderr", None) if self.proc is not None else None
        if stderr_stream is None:
            return ""
        try:
            stderr_bytes = await stderr_stream.read()
            return stderr_bytes.decode("utf-8", errors="replace").strip()[:500]
        except Exception:
            return ""

    async def close(self) -> None:
        # A writer still blocked here means the CLI never read its prompt; the turn is over.
        if self._stdin_writer is not None and not self._stdin_writer.done():
            self._stdin_writer.cancel()
        return None


class _WarmTurnIO:
    """A borrowed warm process: prompt goes in on stdin, the turn ends at its `result` event."""

    mode = "warm"

    def __init__(self, turn: Any, prompt: str) -> None:
        self.turn = turn
        self.prompt = prompt

    @property
    def died_before_output(self) -> bool:
        return bool(self.turn.died_unexpectedly)

    async def start(self) -> Any:
        await self.turn.send_prompt(self.prompt)
        return self.turn.killable

    async def readline(self) -> bytes:
        return await self.turn.readline()

    def kill(self) -> None:
        self.turn.kill()

    async def wait(self) -> int:
        return await self.turn.wait()

    async def stderr_snippet(self) -> str:
        return self.turn.stderr_snippet()

    async def close(self) -> None:
        await self.turn.release()


async def _drive_fcc_turn(
    *,
    io: Any,
    outcome: Dict[str, Any],
    mcp_config_path: Optional[Path],
    prompt: str,
    correlation_id: str,
    label: str,
    timeout_sec: float,
    started: float,
    deadline: float,
    stall_timeout_sec: float,
    lane_n_ctx: Optional[int],
    long_answer: bool = False,
    fcc_env: Dict[str, str],
    reading_only: bool,
    workspace: str,
    context_seed_chars: int = 0,
    task_anchor_chars: int = 0,
    requested_session_id: Optional[str] = None,
    resume_requested: bool = False,
    resume_key: Optional[str] = None,
    generation: Optional[int] = None,
    plan_session_id: Optional[str] = None,
    resume_reason: Optional[str] = None,
    carry_chars: Optional[int] = None,
    resumes: Optional[int] = None,
    drives: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
) -> AsyncIterator[Dict[str, object]]:
    """Read one turn's stream-json and yield Orion frames. Shared by spawn and warm modes."""
    steps_seen = 0
    accumulated = ""
    claude_session_id: Optional[str] = None
    # Set only from a `result` event. Assistant events also carry session_id and
    # still update claude_session_id; they are not proof the CLI continued.
    reported_session_id: Optional[str] = None
    # Null until a result event. False when that event omits is_error.
    result_is_error: Optional[bool] = None
    served_model: Optional[str] = None
    # Who wrote the last assistant text: True = the CLI itself ("<synthetic>"), False = a model, None = no such text.
    cli_wrote_last: Optional[bool] = None

    def _stamp_continuation(meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Attach requested-vs-reported session ids. Empty unless this drive has a resume key.

        A chat reply, including one that resumes a held final, has no resume key.
        """
        out = dict(meta or {})
        if not isinstance(resume_key, str) or not resume_key.strip():
            return out
        from orion.harness.session_resume import continuation_record

        record = continuation_record(
            requested_session_id,
            reported_session_id,
            asked_to_resume=bool(resume_requested),
            result_is_error=result_is_error,
            resume_key=resume_key,
            generation=generation,
            reason=resume_reason,
            resumes=resumes,
            plan_session_id=plan_session_id,
            drives=drives,
            carry_chars=carry_chars,
        )
        logger.info(
            "fcc_session_continued corr=%s requested=%s reported=%s continued=%s "
            "resume_requested=%s result_is_error=%s key=%s generation=%s reason=%s drives=%s",
            correlation_id,
            record["requested_session_id"] or "-",
            record["reported_session_id"] or "-",
            record["continued"],
            record["resume_requested"],
            record["result_is_error"],
            record["resume_key"] or "-",
            record["generation"] if record["generation"] is not None else "-",
            record["reason"] or "-",
            record["drives"] if record["drives"] is not None else "-",
        )
        out["session_continuation"] = record
        return out

    exit_code = 1
    # Estimated chars currently in the model's context, NOT a lifetime total:
    # rebased to the post-compaction size on every CLI `compact_boundary`.
    budget_chars = len(prompt) + max(0, int(context_seed_chars))
    compactions = 0
    # Compactions whose summary kept no record of the task (no `Summary:` section).
    degenerate_compactions = 0
    # The CLI's own "turn complete" event arrived. A timeout/stall AFTER it is the
    # process hanging on exit (e.g. MCP teardown), not a turn cut short: the
    # runner must keep `accumulated` as the finished answer.
    saw_result = False
    # Turn-end review (orion/fcc/turn_end_review_hook.py): the answer written before the hook's push.
    # The CLI's result holds only the last assistant message, so without this the push's reply
    # ("KEEP_ANSWER", a review summary) would replace Orion's answer to Juniper.
    from orion.fcc import interject, turn_end_review_hook as turn_end_review

    # What Orion had answered when a late message of Juniper's held the turn (orion/fcc/interject.py).
    said_before = ""

    def all_said() -> str:
        return interject.join_answers(said_before, accumulated) if said_before else accumulated

    def no_answer(text: str) -> bool:
        """What Orion wrote to a late message is no answer to it: nothing, an error line, a call that never ran, a rest."""
        return bool(
            not text.strip() or is_provider_error_envelope(text)
            or (cli_wrote_last is not False and is_cli_error_line(text)) or is_context_overflow_text(text)
            or text_tool_call(text) or output_cap.lost_head(text))

    def late_message_cut(why: str, metadata: Dict[str, object]) -> Dict[str, object]:
        """Her late message held the turn, and what Orion was writing to it never came to an end. The answer from before it
        is a finished one: she gets that, unmarked, and the late message gets a turn of its own."""
        logger.info("interject_late_cut corr=%s answer_chars=%s why=%s", correlation_id, len(said_before), why[:200])
        return {
            "type": "error", "error": f"the answer to a late message was cut ({why}); the one before it is kept",
            "error_code": interject.LATE_CUT_ERROR_CODE, "steps_seen": steps_seen, "llm_response": said_before,
            "metadata": metadata,
        }

    pre_block_answer: Optional[str] = None
    # Set when the review push is seen. The next loop cuts the turn if the review
    # is still running at this clock. The hook sentence alone does not stop it.
    review_deadline: Optional[float] = None
    ceiling_chars = max_context_chars(lane_n_ctx)
    pressure_chars = context_pressure_threshold_chars(lane_n_ctx, max_output_tokens)
    compact_at_chars = autocompact_trigger_chars(lane_n_ctx, max_output_tokens)
    # Start-up telemetry (spec L5): turn start -> the turn's first system/init
    # (the point the L5 probe measured), and -> its first assistant/user event.
    init_ms: Optional[int] = None
    first_event_ms: Optional[int] = None

    context_nudge_sent = False
    output_cap = OutputCapStitcher(long_answer=long_answer)
    # `written_at` on the run nodes Orion writes into its own graph is enforced
    # here, not by the prompt: see orion/curiosity/write_stamp.py. Baseline is
    # taken BEFORE the subprocess exists, so nothing this turn writes can be
    # mistaken for a legacy node.
    stamper = await _arm_write_stamper(fcc_env, reading_only=reading_only, correlation_id=correlation_id)
    pending_graph_writes: set[str] = set()
    saw_tool_use = False

    # Hold the shared sandbox lock for the whole turn. Hub refreshes the sandbox to
    # origin/main on every browser refresh (hard reset + clean), and its only prior
    # interlock was the Hub bridge's active_turns() -- a dict local to the *hub*
    # process, blind to this one. Since live chat turns dispatch here via the
    # governor's bus RPC path, that dict is empty during essentially every real turn,
    # so a refresh mid-turn could reset the tree out from under this subprocess.
    # See orion/fcc/turn_lock.py.
    _turn_lock = turn_in_progress(workspace)
    _turn_lock.__enter__()
    try:
        killable = await io.start()
        _register_process(correlation_id, killable)

        async def _cut_review_at_ceiling() -> Dict[str, object]:
            # Same reply as a Stop during the review: the answer from before the push,
            # not a findings reconstruction. See REVIEW_CEILING_ERROR_CODE.
            io.kill()
            logger.info(
                "turn_end_review_ceiling corr=%s ceiling_sec=%s grace_sec=%s",
                correlation_id,
                turn_end_review.REVIEW_CEILING_SEC,
                turn_end_review.REVIEW_CEILING_GRACE_SEC,
            )
            return {
                "type": "error",
                "error": (
                    f"turn-end review ran past {turn_end_review.REVIEW_CEILING_SEC:.0f}s "
                    f"plus {turn_end_review.REVIEW_CEILING_GRACE_SEC:.0f}s grace; "
                    "the answer from before the review is kept"
                ),
                "error_code": turn_end_review.REVIEW_CEILING_ERROR_CODE,
                "steps_seen": steps_seen,
                "llm_response": (
                    await _resolve_cut_answer(
                        correlation_id, accumulated, pre_block_answer, False, rule="ceiling",
                    )
                ) or None,
                "metadata": _stamp_continuation(
                    {"fcc_served_model": served_model, "fcc_result_seen": False}
                ),
            }

        while True:
            if review_deadline is not None and not saw_result and time.monotonic() >= review_deadline:
                yield await _cut_review_at_ceiling()
                return
            remaining = deadline - time.monotonic()
            read_wait = max(0.0, min(stall_timeout_sec, remaining))
            if review_deadline is not None and not saw_result:
                read_wait = min(read_wait, max(0.0, review_deadline - time.monotonic()))
            try:
                line_bytes = await asyncio.wait_for(io.readline(), timeout=read_wait)
            except asyncio.TimeoutError:
                now = time.monotonic()
                if review_deadline is not None and not saw_result and now + 0.05 >= review_deadline:
                    yield await _cut_review_at_ceiling()
                    return
                io.kill()
                stalled = stall_timeout_sec < remaining
                if stalled:
                    error_code = "fcc_stream_stalled"
                    error_msg = (
                        f"fcc stream stalled for {stall_timeout_sec:.1f}s without "
                        f"completing a step (turn_timeout={timeout_sec:.1f}s, "
                        f"steps_seen={steps_seen})"
                    )
                else:
                    error_code = "fcc_timeout"
                    error_msg = f"fcc turn timed out after {timeout_sec}s"
                if said_before and (not saw_result or no_answer(accumulated)):
                    yield late_message_cut(error_msg, _stamp_continuation(
                        {"fcc_served_model": served_model, "fcc_result_seen": False}))
                    return
                yield {
                    "type": "error",
                    "error": error_msg,
                    "error_code": error_code,
                    "steps_seen": steps_seen,
                    "llm_response": (await _resolve_cut_answer(correlation_id, all_said(), pre_block_answer, saw_result)) or None,
                    # Carry forward any served_model already discovered from an
                    # earlier assistant event this turn -- a stall/timeout after
                    # partial progress shouldn't lose identity that was already
                    # known (see the identical carry-forward on the ceiling-
                    # exceeded and line-limit error yields below, and the
                    # authoritative one on the "final"/fcc_nonzero_exit yields).
                    "metadata": _stamp_continuation(
                        {"fcc_served_model": served_model, "fcc_result_seen": saw_result}
                    ),
                }
                return
            except asyncio.LimitOverrunError as exc:
                io.kill()
                if said_before and (not saw_result or no_answer(accumulated)):
                    yield late_message_cut(f"stream line over the read limit: {exc}", _stamp_continuation(
                        {"fcc_served_model": served_model, "fcc_result_seen": False}))
                    return
                yield {
                    "type": "error",
                    "error": f"fcc stream line exceeded read limit: {exc}",
                    "error_code": "fcc_stream_line_limit",
                    "llm_response": (await _resolve_cut_answer(correlation_id, all_said(), pre_block_answer, saw_result)) or None,
                    "metadata": _stamp_continuation(
                        {"fcc_served_model": served_model, "fcc_result_seen": saw_result}
                    ),
                }
                return

            if not line_bytes:
                break

            parsed = parse_stream_json_line(line_bytes.decode("utf-8", errors="replace"))
            if parsed is None:
                continue
            # Claude emits a counter update for individual thinking tokens.
            # Its UUID/session metadata is neither prompt content nor a
            # reasoning step. Publishing thousands of these inflated both
            # the draft budget and the finalizer's grammar receipts. Actual
            # thinking text is counted in the completed assistant block.
            if parsed.get("type") == "system" and parsed.get("subtype") == "thinking_tokens":
                continue
            ptype = str(parsed.get("type") or "")
            if init_ms is None and ptype == "system" and parsed.get("subtype") == "init":
                init_ms = int((time.monotonic() - started) * 1000)
            elif first_event_ms is None and ptype in ("assistant", "user"):
                first_event_ms = int((time.monotonic() - started) * 1000)
            steps_seen += 1
            if stamper is not None:
                if _extract_tool_name(parsed):
                    saw_tool_use = True
                pending_graph_writes |= graph_write_tool_use_ids(parsed)
                finished = completed_tool_use_ids(parsed) & pending_graph_writes
                if finished:
                    pending_graph_writes -= finished
                    await _run_write_stamp(stamper, correlation_id=correlation_id, phase="tool_result")

            _log_repeat_failure_blocks(parsed, correlation_id=correlation_id)
            _log_mesh_edge_refusals(parsed, correlation_id=correlation_id)
            step = build_step_frame(parsed)
            if is_compact_boundary_event(parsed):
                # The CLI just dropped the old transcript for a summary; what the
                # turn saw before this point is no longer in context.
                before = budget_chars
                budget_chars = post_compaction_context_chars(parsed, prompt_chars=len(prompt))
                compactions += 1
                # Re-arm the pressure nudge: context can legitimately fill again.
                context_nudge_sent = False
                logger.info(
                    "fcc_context_compacted corr=%s compactions=%s budget_chars=%s->%s ceiling=%s",
                    correlation_id, compactions, before, budget_chars, ceiling_chars,
                )
            # Re-anchor on the provider's own usage when the event carries it: the
            # char estimate never sees the CLI's ~24k-token system prompt and tool
            # schemas, and read 18% on a turn the CLI compacted (live 2026-10-17).
            observed = observed_context_chars(parsed)
            if observed is not None:
                budget_chars = max(budget_chars, observed)
            step = annotate_harness_step(
                step, accumulated_chars=budget_chars, max_chars=ceiling_chars, compact_at_chars=compact_at_chars
            )
            if observed is None:
                budget_chars += measure_step_payload_chars(step)
            yield {"type": "step", "step": step}
            summary_text = compact_summary_text(parsed) if compactions else None
            # Once per compaction: the model echoing the summary is not a second loss.
            if (
                summary_text is not None
                and degenerate_compactions < compactions
                and is_degenerate_compact_summary(summary_text)
            ):
                degenerate_compactions += 1
                logger.warning(
                    "fcc_compaction_degenerate corr=%s compactions=%s task_anchor_chars=%s",
                    correlation_id, compactions, task_anchor_chars,
                )
                yield {"type": "step", "step": build_degenerate_compaction_step()}
            if (
                not context_nudge_sent
                and budget_chars >= pressure_chars
            ):
                fill = context_fill_pct(accumulated_chars=budget_chars, max_chars=ceiling_chars)
                yield {
                    "type": "step",
                    "step": annotate_harness_step(
                        build_context_pressure_step(fill_pct=fill),
                        accumulated_chars=budget_chars,
                        max_chars=ceiling_chars,
                        compact_at_chars=compact_at_chars,
                    ),
                }
                context_nudge_sent = True

            # A "result" event is the CLI's own authoritative signal that the
            # turn already completed -- never kill on it. Without this guard,
            # a legitimately long-but-successful answer can get its own
            # already-generated result payload counted against the ceiling
            # (measure_step_payload_chars has no result-specific branch, so
            # it falls back to json.dumps(raw), re-measuring text already
            # counted via the preceding assistant deltas) and lose the
            # completed answer to a false-positive runaway-draft error.
            #
            # Reaching the ceiling now means the estimated LIVE context (rebased on
            # every compaction above) passed the lane window -- the CLI's own
            # autocompact (CLAUDE_AUTOCOMPACT_PCT_OVERRIDE, below 100%) did not
            # fire in time. That is the runaway this guard exists for.
            if ptype != "result" and budget_chars >= ceiling_chars:
                io.kill()
                if said_before and (not saw_result or no_answer(accumulated)):
                    yield late_message_cut(f"live context over the lane ceiling ({budget_chars} chars)", _stamp_continuation({
                        "fcc_served_model": served_model, "fcc_compactions": compactions,
                        "fcc_degenerate_compactions": degenerate_compactions, "fcc_result_seen": False}))
                    return
                yield {
                    "type": "error",
                    "error": (
                        f"fcc estimated live context exceeded the lane ceiling ({budget_chars} >= "
                        f"{ceiling_chars} chars, {compactions} CLI compaction(s) this turn) "
                        "without completing the turn"
                    ),
                    "error_code": FCC_CONTEXT_CEILING_ERROR_CODE,
                    "steps_seen": steps_seen,
                    "llm_response": (await _resolve_cut_answer(correlation_id, all_said(), pre_block_answer, saw_result)) or None,
                    "metadata": _stamp_continuation({
                        "fcc_served_model": served_model,
                        "fcc_compactions": compactions,
                        "fcc_degenerate_compactions": degenerate_compactions,
                    }),
                }
                return

            if ptype == "user" and interject.is_late_feedback(parsed):
                # Orion had an answer when her late message came in. It stays, and theirs to that message goes under it.
                said_before, accumulated = interject.join_answers(said_before, accumulated), ""
                logger.info("interject_late_seen corr=%s answer_chars=%s", correlation_id, len(said_before))
            if ptype == "user" and turn_end_review.is_review_feedback(parsed):
                if said_before and no_answer(accumulated):
                    # The review would keep the first answer, and the late message would count as answered by it.
                    io.kill()
                    yield late_message_cut("no answer to it when the review began", _stamp_continuation({
                        "fcc_served_model": served_model, "fcc_compactions": compactions,
                        "fcc_degenerate_compactions": degenerate_compactions, "fcc_result_seen": False}))
                    return
                said_before, accumulated = "", interject.join_answers(said_before, accumulated)
                pre_block_answer = accumulated
                if review_deadline is None:
                    review_deadline = (
                        time.monotonic()
                        + turn_end_review.REVIEW_CEILING_SEC
                        + turn_end_review.REVIEW_CEILING_GRACE_SEC
                    )
                logger.info(
                    "turn_end_review_push_seen corr=%s answer_chars=%s ceiling_sec=%s grace_sec=%s",
                    correlation_id, len(accumulated),
                    turn_end_review.REVIEW_CEILING_SEC, turn_end_review.REVIEW_CEILING_GRACE_SEC,
                )
            output_cap.observe(parsed)
            text, sid, _dur = extract_final_from_stream_event(parsed, accumulated=accumulated)
            if ptype == "user" and interject.is_late_feedback(parsed):
                text = ""    # the hook's words are never Orion's answer, also when Orion writes nothing after them
            if pre_block_answer is not None and ptype == "assistant" and parsed.get("parent_tool_use_id"):
                # After a turn-end review push only: the review agent's report is never Orion's answer.
                # Other turns keep today's draft behaviour.
                text = ""
            # The CLI's compaction summary is context, never Orion's answer: stored
            # drafts began "This session is being continued..." (harness_turn_trace,
            # 2026-09-15..10-11) when a turn died after compacting.
            if text and summary_text is None and not is_compact_summary_draft(text):
                # An answer the output cap split across responses keeps its head:
                # the CLI's `result` holds only the last piece (orion/fcc/output_cap_continuation.py).
                stitched = output_cap.draft_for(parsed, text, accumulated)
                accumulated = redact_secrets(stitched) if stitched is not text else text
            if sid:
                claude_session_id = sid
            if ptype == "result":
                saw_result = True
                # A result that omits session_id leaves reported empty, even when an
                # earlier assistant event carried the id we asked for.
                reported_session_id = sid
                # The session can continue and then fail. is_error stays on its own
                # field so continued keeps meaning "same session id". An omitted
                # flag is null: false is only what the event itself said.
                flag = parsed.get("is_error")
                result_is_error = flag if isinstance(flag, bool) else None
            if ptype == "assistant":
                seen_model = _served_model_from_assistant(parsed)
                if seen_model:
                    served_model = seen_model
                if text and not parsed.get("parent_tool_use_id"):    # a subagent's text is not this turn's answer
                    cli_wrote_last = (parsed.get("message") or {}).get("model") == "<synthetic>"

        exit_code = await io.wait()
    except FileNotFoundError:
        missing = {
            "type": "error",
            "error": f"claude binary not found: {getattr(io, 'claude_bin', 'claude')!r}",
            "error_code": "fcc_spawn_failed",
        }
        stamped = _stamp_continuation()
        if stamped:
            missing["metadata"] = stamped
        yield missing
        return
    except asyncio.CancelledError:
        # A governor restart cuts the turn: the CLI must not keep writing to the sandbox once
        # the turn lock below is released.
        with suppress(Exception):
            io.kill()
        raise
    finally:
        _unregister_process(correlation_id)
        # Taken on every exit path (the motor's own kills return early), so a
        # finished turn never leaves its entry behind.
        cancel_reason = _take_cancel_reason(correlation_id)
        _turn_lock.__exit__(None, None, None)
        if stamper is not None:
            # Every exit path, including kills and timeouts: a write the
            # command check missed still gets a (turn-end) stamp. Skipped when
            # the turn ran no tool at all -- it cannot have written the graph,
            # and a plain chat reply should not wait on a graph write.
            try:
                if saw_tool_use:
                    await _run_write_stamp(stamper, correlation_id=correlation_id, phase="turn_end")
            except Exception:  # noqa: BLE001 -- cancellation must propagate
                logger.warning("write_stamp_turn_end_failed corr=%s", correlation_id, exc_info=True)
            finally:
                stamper.close()
        if mcp_config_path is not None:
            from orion.fcc.mcp_config import cleanup_mcp_config

            cleanup_mcp_config(mcp_config_path)
        try:
            await io.close()
        except Exception:  # noqa: BLE001 -- a pool bookkeeping failure must not mask the turn's result
            logger.warning("fcc_turn_io_close_failed corr=%s mode=%s", correlation_id, io.mode, exc_info=True)
        logger.info(
            "fcc_turn_start_timing corr=%s mode=%s spawn_or_acquire_ms=%s first_event_ms=%s steps=%s",
            correlation_id, io.mode, init_ms, first_event_ms, steps_seen,
        )

    if io.mode == "warm" and io.died_before_output and steps_seen == 0:
        # The borrowed process died after the prompt went in but before it said
        # anything: no tool can have run, so the turn is retried as a spawn.
        # A cancel's kill is not a death here (WarmTurn.died_unexpectedly).
        outcome["retry_spawn"] = True
        return

    stderr_snippet = await io.stderr_snippet()

    duration_ms = int((time.monotonic() - started) * 1000)
    metadata = _stamp_continuation({
        "fcc_model_label": label,
        # Real served model, when the CLI's stream-json "assistant" events
        # echoed one back (see _served_model_from_assistant). None when the
        # backend never revealed it (e.g. a fast-fail before any assistant
        # turn, or a non-discovery-aware backend) -- callers fall back to
        # fcc_model_label.
        "fcc_served_model": served_model,
        "claude_session_id": claude_session_id,
        "duration_ms": duration_ms,
        "exit_code": exit_code,
        # How many times the CLI compacted this turn's context (compact_boundary).
        "fcc_compactions": compactions,
        # Of those, how many kept no summary of the task (the reply after it is ungrounded).
        "fcc_degenerate_compactions": degenerate_compactions,
        # Answer pieces the CLI's output cap split off and the draft stitched back on.
        "fcc_output_cap_continuations": output_cap.continuations,
        # Whether the turn carried a task anchor (0 = none). Read next to fcc_compactions.
        "task_anchor_chars": task_anchor_chars,
        # Spec L5 start-up telemetry: "warm" (pooled process) or "spawn".
        "fcc_spawn_mode": io.mode,
        "fcc_spawn_or_acquire_ms": init_ms,
        "fcc_first_event_ms": first_event_ms,
    })

    # Her Stop ends all of it: that turn goes the way of every stopped one.
    if said_before and cancel_reason != "user_stop" and (exit_code != 0 or no_answer(accumulated)):
        # Looked at on its own: under the first answer an error line would pass every check below, and be Orion's words.
        if cancel_reason is not None:
            metadata["cancel_reason"] = cancel_reason
        yield late_message_cut(f"exit code {exit_code}, {len(accumulated)} chars", metadata)
        return

    accumulated = all_said()
    if pre_block_answer is not None:
        resolved = turn_end_review.keep_answer(
            accumulated, pre_block_answer, completed=(exit_code == 0 or saw_result)
        )
        logger.info(
            "turn_end_review_answer corr=%s kept_earlier=%s earlier_chars=%s after_push_chars=%s",
            correlation_id, resolved == pre_block_answer and accumulated != pre_block_answer,
            len(pre_block_answer), len(accumulated),
        )
        from orion.fcc.turn_end_review_hook import record_answer

        await asyncio.to_thread(
            record_answer, correlation_id, earlier=pre_block_answer, after_push=accumulated,
            resolved=resolved, completed=(exit_code == 0 or saw_result),
        )
        accumulated = resolved or ""

    # A model's own words can open with an error line that Orion quotes. Only the CLI's own line is a failed call
    # (no assistant text at all: the line is the CLI's too).
    if (cancel_reason is None and cli_wrote_last is not False and is_cli_error_line(accumulated)
            and not is_context_overflow_text(accumulated)):
        from orion.hub.chat_turn_path import refused_for_no_gpu

        no_gpu = refused_for_no_gpu(accumulated)
        # A pool refusal is never an answer. Any other API error only when the process failed as well.
        if no_gpu or exit_code != 0:
            # No `llm_response`, for the reason given at `is_provider_error_envelope` below. The code says "no GPU": the
            # turn record keeps only the code, and orion-durable-runs waits for a card on it.
            yield {
                "type": "error",
                "error": accumulated.strip().splitlines()[0],
                "error_code": "gpu_pool_unavailable" if no_gpu else "fcc_provider_error",
                "metadata": {**metadata, "provider_error_text": accumulated},
            }
            return

    if exit_code != 0:
        err_msg = f"claude exited with code {exit_code}"
        if stderr_snippet:
            err_msg = f"{err_msg}: {stderr_snippet}"
        if is_context_overflow_text(accumulated) or is_context_overflow_text(err_msg):
            # n_ctx=lane_n_ctx or the hint quotes the container default and tells the
            # operator the wrong window. Seen live 2026-09-03: a turn that overran the
            # agent lane's 32768 reported "context window full (~131072 tokens)".
            accumulated = apply_context_overflow_hint(accumulated, n_ctx=lane_n_ctx)
            err_msg = apply_context_overflow_hint(err_msg, n_ctx=lane_n_ctx)
        if cancel_reason is not None:
            # A harness cancel killed it: say who, so the turn record does not read
            # as Orion failing (orion/harness/stop_reason.py).
            metadata["cancel_reason"] = cancel_reason
        yield {
            "type": "error",
            "error": err_msg,
            "error_code": "fcc_nonzero_exit",
            "metadata": metadata,
            "llm_response": accumulated,
        }
        return

    if is_context_overflow_text(accumulated):
        accumulated = apply_context_overflow_hint(accumulated, n_ctx=lane_n_ctx)

    # A zero exit code is not evidence the turn produced cognition. FCC returns an
    # upstream failure as a 200 whose assistant text IS the error (see
    # `is_provider_error_envelope`), so without this the motor's happy path hands a
    # provider error report onward as Orion's answer and every consumer -- finalize,
    # chat history, the WS final frame -- records a success. Emitting `error` here is
    # what makes CLAUDE.md's "no empty-shell cognition" hold on this path: the reply is
    # preserved on the error frame for diagnosis rather than spoken as an answer.
    if is_provider_error_envelope(accumulated):
        # `llm_response` on an error frame is the PARTIAL-DRAFT contract, not a
        # diagnostic slot: `orion/harness/runner.py`'s error branch promotes any
        # non-empty value straight into `draft_text` with verdict "partial", the
        # governor then only aborts on an EMPTY draft
        # (services/orion-harness-governor/app/bus_listener.py), and the finalize
        # + voice chain would speak the provider's error envelope as Orion's
        # answer and persist it to chat history. Putting the envelope here would
        # have re-created, one layer up, the exact laundering this branch exists
        # to stop -- caught in review, not by the tests, which only exercised the
        # detector in isolation.
        #
        # So: leave `llm_response` empty so the motor reads as failed, and carry
        # the text where it can be read but never spoken.
        yield {
            "type": "error",
            "error": accumulated.strip().splitlines()[0] if accumulated.strip() else "provider error",
            "error_code": (
                "fcc_context_overflow"
                if is_context_overflow_text(accumulated)
                else "fcc_provider_error"
            ),
            "metadata": {**metadata, "provider_error_text": accumulated},
        }
        return

    if output_cap.lost_head(accumulated):
        # Half an answer that reads like a whole one (Orion's day letter). No `llm_response`: the turn is tried again.
        yield {
            "type": "error",
            "error": "the output cap cut the answer, and its first half did not come back after a compaction",
            "error_code": "fcc_answer_half_lost",
            "metadata": metadata,
        }
        return

    yield {
        "type": "final",
        "llm_response": accumulated,
        "metadata": metadata,
    }
