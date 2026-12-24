"""Shared FCC / harness context budget helpers (llamacpp parity)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

ContextRisk = Literal["ok", "warn", "critical"]

DEFAULT_MAX_CONTEXT_TOKENS = 65536
DEFAULT_CHARS_PER_TOKEN = 4
DEFAULT_PRESSURE_THRESHOLD_PCT = 70.0
DEFAULT_MCP_TOOL_RESULT_MAX_CHARS = 12_000
# Passed to claude as CLAUDE_CODE_MAX_OUTPUT_TOKENS. The CLI holds back
# min(max_output, 20k) of the window before it auto-compacts (see
# autocompact_trigger_tokens), and FCC turns carry ~24k tokens of fixed
# overhead, so on a 64k lane this cap directly sets the working room.
DEFAULT_FCC_MAX_OUTPUT_TOKENS = 16_384
CLI_AUTOCOMPACT_OUTPUT_RESERVE_CAP = 20_000
CLI_AUTOCOMPACT_MARGIN_TOKENS = 13_000
#: Fixed opening of the CLI's post-compaction message (Claude Code 2.1.x).
COMPACT_SUMMARY_PREAMBLE = "This session is being continued from a previous conversation"

CONTEXT_PRESSURE_NUDGE = (
    "Context nearly full — answer from what you have; no more tools."
)


def _env_float(key: str, default: float) -> float:
    raw = str(os.environ.get(key) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    raw = str(os.environ.get(key) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def max_context_tokens(n_ctx: int | None = None) -> int:
    """Motor context ceiling: the live worker's own window when known, else env.

    `n_ctx` is the context size the route's llama.cpp worker was actually
    STARTED with, read from GPU pool state (`ctx_per_slot` of the role the
    turn lands on, or of its granted role when it holds a lease -- see
    `orion.harness.fcc_motor.probe_route_runtime` / `held_role_window`). It wins over the env
    ceiling because it is the number the upstream will actually enforce, and
    the env value is a single process-wide constant that cannot be right for
    more than one lane at a time: `chat`/`harness` serve 131072 while `agent`
    serves 32768, and `HARNESS_FCC_MAX_CONTEXT_TOKENS` says 131072 for both.

    That mismatch is not cosmetic. Every consumer below derives the
    context-pressure threshold ("answer from what you have; no more tools")
    from this number, so a 32768-token lane budgeted at 131072 would nudge at
    ~91750 -- i.e. never, because the worker hard-fails first. Live-confirmed
    2026-09-03 that the hard failure returns HTTP 200 with the provider error
    as the assistant's own text, so nothing downstream would have called it a
    failure either.

    None means "not known" (older gateway, worker down, non-llamacpp backend)
    and falls back to the env ceiling exactly as before -- never to unlimited.
    """
    if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
        return n_ctx
    val = _env_int("HARNESS_FCC_MAX_CONTEXT_TOKENS", 0)
    if val > 0:
        return val
    return DEFAULT_MAX_CONTEXT_TOKENS


def chars_per_token_estimate() -> int:
    return max(1, _env_int("ORION_FCC_CHARS_PER_TOKEN", DEFAULT_CHARS_PER_TOKEN))


def max_context_chars(n_ctx: int | None = None) -> int:
    return max_context_tokens(n_ctx) * chars_per_token_estimate()


def fcc_max_output_tokens() -> int:
    val = _env_int("HARNESS_FCC_MAX_OUTPUT_TOKENS", 0)
    if val > 0:
        return val
    return DEFAULT_FCC_MAX_OUTPUT_TOKENS


def autocompact_trigger_chars(n_ctx: int | None = None, max_output_tokens: int | None = None) -> int | None:
    trigger = autocompact_trigger_tokens(n_ctx, max_output_tokens)
    return trigger * chars_per_token_estimate() if trigger is not None else None


def autocompact_pct_override() -> float:
    val = _env_float("HARNESS_FCC_AUTOCOMPACT_PCT_OVERRIDE", 0.0)
    if 0 < val <= 100:
        return val
    return 100.0


def autocompact_trigger_tokens(n_ctx: int | None = None, max_output_tokens: int | None = None) -> int | None:
    """Token count at which the claude CLI auto-compacts on this lane.

    Model: usable = window - min(max_output, 20k); compact at
    min(usable * pct, usable - 13k). It fits both live clusters of 154 measured
    auto-compactions at pct=70 and the default 32k output cap: ~32k on the 64k
    lane (min(31.9k, 32.5k)) and ~76k on the 128k lane (min(77.7k, 98k)).
    UNVERIFIED by a direct probe at other pct/cap values, so it is only
    trusted where it lands at 40%+ of the window (live: 49% on 64k, 59% on
    128k). ``max_output_tokens`` is the turn's own cap when it has one. Below that (the 32768 lane: 3384 tokens, under the ~24k fixed
    overhead) it would mark every step critical; None falls back to the % line.
    """
    window = max_context_tokens(n_ctx)
    usable = window - min(max_output_tokens or fcc_max_output_tokens(), CLI_AUTOCOMPACT_OUTPUT_RESERVE_CAP)
    trigger = min(int(usable * autocompact_pct_override() / 100.0), usable - CLI_AUTOCOMPACT_MARGIN_TOKENS)
    return trigger if trigger >= window * 2 // 5 else None


def context_pressure_threshold_pct() -> float:
    val = _env_float("HARNESS_FCC_CONTEXT_PRESSURE_PCT", 0.0)
    if 0 < val <= 100:
        return val
    return DEFAULT_PRESSURE_THRESHOLD_PCT


def mcp_tool_result_max_chars() -> int:
    return max(
        1024,
        _env_int("ORION_FCC_MCP_TOOL_RESULT_MAX_CHARS", DEFAULT_MCP_TOOL_RESULT_MAX_CHARS),
    )


def orion_fcc_claude_config_dir() -> str | None:
    """Isolated CLAUDE_CONFIG_DIR for FCC's claude subprocess, or None to
    leave CLAUDE_CONFIG_DIR untouched entirely.

    Orion's FCC turns must never inherit the operator's personal
    ~/.claude/CLAUDE.md (or hooks/settings) -- that file is Juniper's own
    coding-session preferences, not instructions for Orion's cognition
    subprocess.

    orion-harness-governor's docker-compose.yml already isolates this for
    free: a named volume (harness-claude-config:/root/.claude) is mounted at
    Claude Code's own default lookup path, so leaving CLAUDE_CONFIG_DIR unset
    there is *correct*, not an oversight -- it also keeps the operator's
    documented plugin-install workflow (see that service's README) pointed
    at the same volume the actual claude subprocess reads. So
    HARNESS_FCC_CLAUDE_CONFIG_DIR is opt-in: set but empty (the operator
    default) means "inherit, don't override" -> None. Set to a real path
    means override.

    Do NOT point the override at ~/.fcc: orion-harness-governor bind-mounts
    ${HOME}/.fcc:/root/.fcc:ro (operator secrets, read-only by design), so
    `claude` couldn't write its own session state there from inside the
    container -- confirmed live (mkdir/touch both fail with "Read-only file
    system"). (The Hub's HUB_AGENT_CLAUDE_CONFIG_DIR went away with its
    agent-claude mode, 2026-12-03.)
    """
    raw = str(os.environ.get("HARNESS_FCC_CLAUDE_CONFIG_DIR") or "").strip()
    return str(Path(raw).expanduser()) if raw else None


def extend_fcc_subprocess_env(
    env: dict[str, str], *, workspace: str | None = None, n_ctx: int | None = None
) -> None:
    """Ensure MCP stdio proxy and orion package resolve in claude subprocess."""
    roots: list[str] = []
    for candidate in (
        workspace,
        os.environ.get("HARNESS_FCC_WORKSPACE"),
        "/app",
        os.getcwd(),
    ):
        text = str(candidate or "").strip()
        if text and text not in roots:
            roots.append(text)
    existing = [p for p in str(env.get("PYTHONPATH") or "").split(":") if p]
    merged = list(dict.fromkeys([*roots, *existing]))
    if merged:
        env["PYTHONPATH"] = ":".join(merged)
    env.setdefault("ORION_FCC_MCP_TOOL_RESULT_MAX_CHARS", str(mcp_tool_result_max_chars()))
    env.setdefault("HARNESS_FCC_CONTEXT_PRESSURE_PCT", str(context_pressure_threshold_pct()))
    # The claude subprocess autocompacts against this (HARNESS_FCC_AUTOCOMPACT_PCT_OVERRIDE),
    # so it has to be the ceiling of the lane THIS turn runs on, not the container's default.
    env.setdefault("HARNESS_FCC_MAX_CONTEXT_TOKENS", str(max_context_tokens(n_ctx)))
    env.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(fcc_max_output_tokens()))
    # Claude Code: custom ANTHROPIC_BASE_URL disables ToolSearch unless set explicitly.
    # Keep MCP attached; defer schema load until the model ToolSearches.
    env.setdefault("ENABLE_TOOL_SEARCH", "true")
    if not env.get("CLAUDE_CONFIG_DIR"):
        config_dir = orion_fcc_claude_config_dir()
        if config_dir:
            Path(config_dir).mkdir(parents=True, exist_ok=True)
            env["CLAUDE_CONFIG_DIR"] = config_dir


def context_pressure_threshold_chars(n_ctx: int | None = None, max_output_tokens: int | None = None) -> int:
    """Warn line: the configured % of the window, but never past 90% of the
    CLI's own compaction line -- a warning that lands after compaction is not
    a warning."""
    pct_line = int(max_context_chars(n_ctx) * (context_pressure_threshold_pct() / 100.0))
    trigger = autocompact_trigger_tokens(n_ctx, max_output_tokens)
    if trigger is None:
        return pct_line
    return min(pct_line, int(trigger * 0.9) * chars_per_token_estimate())


def observed_context_chars(event: Any) -> int | None:
    """Live context size from an assistant event's own `usage`, in chars.

    The motor's running total only counts what streams past it (prompt, tool
    results, model text) -- never the CLI's system prompt, tool schemas or
    skills (~24k tokens on FCC turns). The CLI compacts on the provider's
    reported usage, so this is the same number it acts on. None when the
    event carries no positive usage.

    Prompt side is max(input, cache_read + cache_creation), not their sum:
    Anthropic reports cache as separate from input, but a proxy translating
    llama.cpp may report the whole prompt as input AND the cached part as
    cache_read. A sum would double that, and since the motor only raises its
    estimate on usage, an inflated value could trip the ceiling kill.
    """
    raw = event.get("raw") if isinstance(event, dict) and isinstance(event.get("raw"), dict) else event
    if not isinstance(raw, dict) or raw.get("type") != "assistant":
        return None
    message = raw.get("message")
    usage = message.get("usage") if isinstance(message, dict) else None
    if not isinstance(usage, dict):
        return None
    def _n(key: str) -> int:
        val = usage.get(key)
        return val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else 0

    prompt = max(_n("input_tokens"), _n("cache_read_input_tokens") + _n("cache_creation_input_tokens"))
    total = prompt + _n("output_tokens")
    return total * chars_per_token_estimate() if total > 0 else None


def is_compact_summary_draft(text: str) -> bool:
    """True when extracted draft text is the CLI's compaction message (any event type)."""
    return str(text or "").lstrip().startswith(COMPACT_SUMMARY_PREAMBLE)


def compact_summary_text(event: Any) -> str | None:
    """The CLI's post-compaction message text, or None for any other event."""
    raw = event.get("raw") if isinstance(event, dict) and isinstance(event.get("raw"), dict) else event
    if not isinstance(raw, dict) or raw.get("type") not in ("user", "assistant"):
        return None
    message = raw.get("message") if isinstance(raw.get("message"), dict) else raw
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            str(b.get("text")) for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    if not isinstance(content, str) or not content.lstrip().startswith(COMPACT_SUMMARY_PREAMBLE):
        return None
    return content


def is_degenerate_compact_summary(text: str) -> bool:
    """True when a compaction kept no summary of the task.

    The CLI renders the summarizer's <summary> block as a `Summary:` section.
    When the summarizer instead carries on with the task ("Now let me read the
    remaining files..."), there is no such section and the original request is
    gone from context. Live 2026-09-15..10-11: 9 of 22 stored compactions in
    harness_turn_trace had no `Summary:` section, none of the 13 that had one
    lacked "Primary Request and Intent".
    """
    return not any(line.lstrip().startswith("Summary:") for line in str(text or "").splitlines())


def build_degenerate_compaction_step() -> dict[str, Any]:
    """Synthetic trace step: the CLI compacted and the summary lost the task."""
    return {
        "type": "context_compaction_degenerate",
        "raw": {
            "type": "system",
            "subtype": "context_compaction_degenerate",
            "message": "Compaction kept no summary of the task; the reply after this point has lost the original request.",
        },
    }


def tool_result_body_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        parts = [
            str(b.get("text"))
            for b in body
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


def measure_step_payload_chars(step: dict[str, Any]) -> int:
    """Rough byte budget for one stream-json harness step."""
    if not isinstance(step, dict):
        return 0
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return len(json.dumps(step, default=str))
    if raw.get("type") == "system" and raw.get("subtype") in ("thinking_tokens", "compact_boundary"):
        # Neither is context content: a token-counter tick, and the CLI's marker
        # that it just compacted (the motor rebases its total on that one).
        return 0
    message = raw.get("message") if isinstance(raw.get("message"), dict) else raw
    content = message.get("content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                total += len(block["text"])
            elif block.get("type") == "thinking" and isinstance(block.get("thinking"), str):
                total += len(block["thinking"])
            elif block.get("type") == "tool_result":
                total += len(tool_result_body_text(block.get("content")))
            elif block.get("type") == "tool_use":
                total += len(json.dumps(block.get("input") or {}, default=str))
        return total
    return len(json.dumps(raw, default=str))


def is_compact_boundary_event(event: Any) -> bool:
    """True for the claude CLI's own "I just compacted the conversation" marker.

    Verified against the CLI actually shipped in orion-harness-governor
    (Claude Code 2.1.287, `/usr/local/bin/claude`, 2026-10-02): its SDK output
    schema declares `{"type": "system", "subtype": "compact_boundary",
    "compact_metadata": {"trigger": "manual"|"auto", "pre_tokens": int,
    "post_tokens": int (optional)}}`, and the print-mode stream serializer
    emits exactly that object whenever a compaction lands. A captured live
    turn carries it too: orion/fcc/tests/fixtures/fcc_repeat_failure_a153451fe423.jsonl
    line 41.
    """
    if not isinstance(event, dict):
        return False
    raw = event.get("raw") if isinstance(event.get("raw"), dict) else event
    return raw.get("type") == "system" and raw.get("subtype") == "compact_boundary"


def post_compaction_context_chars(event: Any, *, prompt_chars: int) -> int:
    """Estimated chars still in context right after a `compact_boundary` event.

    The motor's running total (`budget_chars` in orion/harness/fcc_motor.py)
    counts every tool result, tool input, thinking and text block since the
    turn started. After the CLI compacts, almost all of that is gone from the
    model's window -- replaced by a summary -- so carrying the total forward
    kills turns that are, in fact, well inside the window (live 2026-09-22..
    10-01: turns whose own drafts began "This session is being continued from
    a previous conversation that ran out of context" were still killed).

    Uses the CLI's own `post_tokens` when it reports one (its real token
    count, converted with the same chars/token estimate as the ceiling). When
    it does not, falls back to the prompt size: the same baseline the running
    total started from, since the CLI's system prompt was never counted on
    either side. The summary itself, if the CLI streams it as a user message,
    is counted by `measure_step_payload_chars` as the next step.

    Known asymmetry: `post_tokens` very likely includes the CLI's own system
    prompt and tool schemas, which the pre-compaction baseline (`len(prompt)`)
    never counted. So the post_tokens path is the PESSIMISTIC one (larger
    estimate, earlier nudge/kill), never the lenient one. Whether live events
    carry `post_tokens` is UNVERIFIED: the CLI schema marks it optional and the
    captured live fixture is field-stripped (no `compact_metadata` at all).
    """
    raw = event.get("raw") if isinstance(event, dict) and isinstance(event.get("raw"), dict) else event
    meta = raw.get("compact_metadata") if isinstance(raw, dict) else None
    post = meta.get("post_tokens") if isinstance(meta, dict) else None
    if isinstance(post, int) and not isinstance(post, bool) and post > 0:
        return post * chars_per_token_estimate()
    return max(0, int(prompt_chars))


def context_fill_pct(*, accumulated_chars: int, max_chars: int | None = None) -> int:
    ceiling = max_chars or max_context_chars()
    if ceiling <= 0:
        return 0
    return min(100, int((accumulated_chars * 100) / ceiling))


def context_risk_level(
    *,
    accumulated_chars: int,
    step_chars: int = 0,
    max_chars: int | None = None,
    compact_at_chars: int | None = None,
) -> ContextRisk:
    ceiling = max_chars or max_context_chars()
    # Derive the warn line from the SAME ceiling the caller passed, not from the process
    # default. Reading `max_chars` for the critical line and env for the warn line put the
    # two on different lanes: on a 32768-token lane with a 131072 env default, warn_at
    # (~91750 tokens) sat far ABOVE critical (32768), so `warn` was unreachable and the
    # first signal a turn ever got was `critical` -- after the overrun, not before it.
    warn_at = (
        int(ceiling * (context_pressure_threshold_pct() / 100.0))
        if max_chars
        else context_pressure_threshold_chars()
    )
    if compact_at_chars and compact_at_chars > 0:
        # Past the CLI's compaction line the turn is about to lose its transcript,
        # so both lines sit below it -- same rule as context_pressure_threshold_chars.
        ceiling = min(ceiling, compact_at_chars)
        warn_at = min(warn_at, int(compact_at_chars * 0.9))
    total = accumulated_chars + step_chars
    tool_max = mcp_tool_result_max_chars()
    if step_chars >= tool_max or total >= ceiling:
        return "critical"
    if total >= warn_at or step_chars >= int(tool_max * 0.6):
        return "warn"
    return "ok"


def is_context_overflow_text(text: str) -> bool:
    lowered = str(text or "").lower()
    return (
        "exceed_context_size_error" in lowered
        or "exceeds the available context size" in lowered
        or "prompt is too long" in lowered
    )


def is_provider_error_envelope(text: str) -> bool:
    """True when a reply IS an upstream error report rather than prose.

    FCC does not surface an upstream failure as an HTTP error. Confirmed live
    2026-09-03 against the `agent` lane: a request over the worker's window
    came back **HTTP 200**, `stop_reason: "end_turn"`, with the llama.cpp 400
    ("exceed_context_size_error") as the assistant's own text content and a
    zero exit code. Nothing downstream had any reason to call that a failure,
    so Orion would have spoken the provider's error aloud as its answer and the
    turn would have been persisted as a success.

    Matched on the envelope's FRAMING, not on any error word appearing
    anywhere -- the same discipline
    `orion.cognition.cortex_payload_extract.looks_like_error_text` documents,
    and for a sharper reason here: Orion introspects on its own infrastructure,
    so a genuine answer *about* a context overflow is a thing that really
    happens and must not be destroyed. Only a reply that OPENS with the
    provider's own envelope counts.
    """
    head = str(text or "").strip()[:200].lower()
    return head.startswith("upstream provider ") and "returned http" in head


_API_ERROR_REPLY = re.compile(r"\s*API Error: \d{3}\b")


def is_api_error_reply(text: str) -> bool:
    """True when a reply opens with the line Claude Code writes in place of an answer when its model call failed
    ("API Error: 503 GPU pool could not place route ..."). It was once passed on as Orion's words (2026-12-15)."""
    return _API_ERROR_REPLY.match(str(text or "")) is not None


def is_cli_error_line(text: str) -> bool:
    """True when a reply opens with "API Error:", with or without a status code. The CLI also writes "API Error: Claude's
    response exceeded the 16384 output token maximum. ...", which no code follows. Ask this only about text the CLI itself
    wrote: a model may open an answer with these words (2026-12-22 and 12-23: that line was stored as Orion's day letter)."""
    return str(text or "").lstrip().startswith("API Error:")


#: Stable prefix of the operator hint, used to detect "already hinted".
#: The hint text now varies with the lane's window, so an exact-text check
#: stopped deduping: the motor appends a 32768 hint, then `runner.py` appends a
#: 131072 hint to the same string, and the operator reads two contradictory
#: window sizes in one message. Match the invariant part instead.
CONTEXT_OVERFLOW_HINT_MARKER = "Hub: context window full"


def context_overflow_operator_hint(*, n_ctx: int | None = None) -> str:
    ctx = int(n_ctx or max_context_tokens())
    return (
        f"\n\n---\n{CONTEXT_OVERFLOW_HINT_MARKER} (~{ctx} tokens on llamacpp). "
        "Prefer rg/Grep before Read; use Read offset/limit on large files "
        "(orion/bus/channels.yaml is ~65KB). For GitHub: get_pull_request when a PR "
        "number is known; list_pull_requests with perPage=1 only. Raise ctx_size in "
        "config/llm_profiles.yaml or route ~/.fcc/.env MODEL_* to a backend with more headroom."
    )


def apply_context_overflow_hint(text: str, *, n_ctx: int | None = None) -> str:
    body = str(text or "")
    if not is_context_overflow_text(body):
        return body
    # Marker, not the whole hint: a second caller downstream resolves a
    # different `n_ctx` and would otherwise append a contradictory duplicate.
    if CONTEXT_OVERFLOW_HINT_MARKER in body:
        return body
    hint = context_overflow_operator_hint(n_ctx=n_ctx)
    return f"{body.rstrip()}{hint}"


def annotate_harness_step(
    step: dict[str, Any],
    *,
    accumulated_chars: int,
    max_chars: int | None = None,
    compact_at_chars: int | None = None,
) -> dict[str, Any]:
    """Attach observability fields without mutating stream-json raw payload."""
    if not isinstance(step, dict):
        return step
    step_chars = measure_step_payload_chars(step)
    fill = context_fill_pct(accumulated_chars=accumulated_chars + step_chars, max_chars=max_chars)
    risk = context_risk_level(
        accumulated_chars=accumulated_chars,
        step_chars=step_chars,
        max_chars=max_chars,
        compact_at_chars=compact_at_chars,
    )
    out = dict(step)
    out["context_obs"] = {
        "step_chars": step_chars,
        "accumulated_chars": accumulated_chars + step_chars,
        "fill_pct": fill,
        "risk": risk,
    }
    return out


def build_context_pressure_step(*, fill_pct: int) -> dict[str, Any]:
    """Synthetic harness step surfaced to operator UI when budget is tight."""
    return {
        "type": "context_pressure",
        "raw": {
            "type": "system",
            "subtype": "context_pressure",
            "context_fill_pct": fill_pct,
            "message": CONTEXT_PRESSURE_NUDGE,
        },
    }


def summarize_context_risk_suffix(step: dict[str, Any]) -> str:
    obs = step.get("context_obs") if isinstance(step.get("context_obs"), dict) else {}
    risk = str(obs.get("risk") or "")
    step_chars = int(obs.get("step_chars") or 0)
    fill = int(obs.get("fill_pct") or 0)
    if risk == "critical":
        return f" ⚠ context critical ({step_chars} chars, {fill}% fill)"
    if risk == "warn":
        return f" ⚠ context risk ({step_chars} chars, {fill}% fill)"
    if step_chars >= 8000:
        return f" ({step_chars} chars)"
    return ""
