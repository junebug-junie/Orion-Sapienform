"""Translate a caller's thinking-effort word into one the granted vLLM model accepts.

Chat templates differ: the Qwen3.8 template on hecate raises on "high" (vLLM returns a 400), the GLM
one accepts it. Claude Code sends ``output_config.effort: "high"`` on every agent turn. So the map
belongs to the model: ``effort.aliases`` on its profile in config/llm_profiles.yaml.
"""

from __future__ import annotations

import logging
from typing import Any

from .settings import settings

logger = logging.getLogger("orion-llm-gateway.vllm_effort")

_registry = settings.load_profile_registry()
if not _registry.profiles:
    logger.error("vllm_effort_no_profiles path=%s: effort words are forwarded untranslated, so a model "
                 "that rejects one answers 400", settings.llm_profiles_config_path)


def effort_aliases(profile_name: str | None) -> dict[str, str]:
    profile = _registry.profiles.get(profile_name or "")
    if profile is None:
        # The worker runs a profile this gateway build does not carry: forward as sent, but say so.
        logger.warning("vllm_effort_profile_unknown profile=%s", profile_name)
        return {}
    return profile.effort.aliases if profile.effort else {}


def with_supported_effort(payload: dict[str, Any], profile_name: str | None,
                          correlation_id: str | None = None) -> dict[str, Any]:
    """Apply the profile's map wherever a caller can set effort; every other value passes unchanged.
    Each rewrite logs one line with the field it changed. On the bus path only chat_template_kwargs goes on
    to the worker, so a top-level reasoning_effort line there does not prove what the worker got."""
    aliases = effort_aliases(profile_name)
    if not aliases:
        return payload

    def translate(field: str, word: str) -> str:
        sent = aliases.get(word, word)
        if sent != word:
            logger.info("vllm_effort_rewritten corr=%s profile=%s field=%s word_in=%s word_out=%s",
                        correlation_id or "-", profile_name, field, word, sent)
        return sent

    result = dict(payload)
    if isinstance(result.get("reasoning_effort"), str):
        result["reasoning_effort"] = translate("reasoning_effort", result["reasoning_effort"])
    for outer, inner in (("output_config", "effort"), ("chat_template_kwargs", "reasoning_effort")):
        block = result.get(outer)
        if isinstance(block, dict) and isinstance(block.get(inner), str):
            result[outer] = {**block, inner: translate(f"{outer}.{inner}", block[inner])}
    return result
