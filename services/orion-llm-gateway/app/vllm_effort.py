"""Translate thinking levels the deep worker's chat template does not know.

The Qwen3.8 template on hecate accepts only low, medium and xhigh and raises on anything else,
which vLLM returns as a 400. Claude Code sends ``output_config.effort: "high"`` on agent turns, so
every FCC turn on that worker failed (2026-12-15). Unsloth's copy of the same template reads high
as xhigh; this does the same for both levels above medium that the template lacks.
"""

from __future__ import annotations

from typing import Any

_EFFORT_ALIASES = {"high": "xhigh", "max": "xhigh"}


def with_supported_effort(payload: dict[str, Any]) -> dict[str, Any]:
    """Map high/max to xhigh wherever a caller can set it; leave every other value alone."""
    result = dict(payload)
    if isinstance(result.get("reasoning_effort"), str):
        result["reasoning_effort"] = _EFFORT_ALIASES.get(result["reasoning_effort"], result["reasoning_effort"])
    for outer, inner in (("output_config", "effort"), ("chat_template_kwargs", "reasoning_effort")):
        block = result.get(outer)
        if isinstance(block, dict) and isinstance(block.get(inner), str):
            result[outer] = {**block, inner: _EFFORT_ALIASES.get(block[inner], block[inner])}
    return result
