from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any, Set

from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

if TYPE_CHECKING:
    from orion.core.bus.async_service import OrionBusAsync

logger = logging.getLogger("orion.graph-compression.summarizer")

# Cortex verb (orion/cognition/verbs/graph_compression_summarize.yaml). One short
# prose summary. Recall stays off: the cluster text is the whole input.
VERB_NAME = "graph_compression_summarize"
REQUEST_KIND = "cortex.orch.request"

_LLM_PROMPT_TMPL = """You are summarizing a cluster of semantic memory nodes from an AI cognitive system.

Graph scope: {scope}
Cluster kind: {kind}
Number of nodes: {node_count}
Sample node URIs (up to 5):
{sample_nodes}

Write a concise 1-3 sentence summary of what this cluster represents.
Be specific about the topics, entities, or tensions visible in the node URIs.
Max {max_tokens} tokens.
"""


def _final_text(payload: Any) -> str:
    """The prose cortex put on the reply, or empty when the call failed closed."""
    if isinstance(payload, str):
        return payload.strip()
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    if not isinstance(payload, dict):
        return ""
    if payload.get("ok") is False:
        err = payload.get("error") or payload.get("status") or "not_ok"
        raise RuntimeError(f"cortex_summary_failed:{err}")
    text = payload.get("final_text") or payload.get("text") or ""
    return str(text).strip()


class RegionSummarizer:
    def __init__(
        self,
        *,
        bus: "OrionBusAsync",
        request_channel: str,
        result_prefix: str,
        service_name: str,
        service_version: str,
        max_tokens: int = 200,
        timeout_sec: float = 120.0,
    ) -> None:
        self._bus = bus
        self._request_channel = request_channel
        self._result_prefix = result_prefix.rstrip(":")
        self._service_name = service_name
        self._service_version = service_version
        self._max_tokens = max_tokens
        self._timeout_sec = timeout_sec

    async def summarize(
        self,
        *,
        scope: str,
        kind: str,
        nodes: Set[str],
    ) -> tuple[str, str]:
        """
        Returns (summary_text, summary_kind).
        summary_kind is "llm" or "structural".
        Falls back to structural if the cortex call times out or returns nothing.
        """
        try:
            return await asyncio.wait_for(
                self._llm_summarize(scope=scope, kind=kind, nodes=nodes),
                timeout=self._timeout_sec,
            )
        except Exception as exc:
            logger.warning("llm_summarize_failed scope=%s kind=%s reason=%s — using structural", scope, kind, exc)
        return self._structural_summary(scope=scope, kind=kind, nodes=nodes), "structural"

    def _prompt(self, *, scope: str, kind: str, nodes: Set[str]) -> str:
        sample_nodes = "\n".join(sorted(nodes)[:5])
        return _LLM_PROMPT_TMPL.format(
            scope=scope,
            kind=kind,
            node_count=len(nodes),
            sample_nodes=sample_nodes,
            max_tokens=self._max_tokens,
        )

    def build_request(self, *, scope: str, kind: str, nodes: Set[str], corr: uuid.UUID, reply_channel: str) -> BaseEnvelope:
        """The cortex request envelope. reply_to is on the envelope, and it is never empty."""
        prompt = self._prompt(scope=scope, kind=kind, nodes=nodes)
        req = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb=VERB_NAME,
            packs=[],
            options={
                "max_tokens": int(self._max_tokens),
                "temperature": 0.2,
                # Same fast model as `quick`, background admission, so a tick
                # waits instead of taking a slot Juniper's quick turns use.
                # An explicit `quick` would skip the autonomous demotion in
                # cortex-exec (override is never rewritten). `llm_lane=chat`
                # is what makes the gateway keep this route: a background
                # llm_lane drops the caller's route and sends metacog_background.
                # execution_lane stays background, so the verb still runs on
                # the background cortex worker and does not build a chat stance.
                "llm_route": "quick_background",
                "llm_lane": "chat",
                "execution_lane": "background",
                "skip_brain_reply_context": True,
                # Pin these. Node URIs in the prompt can contain words the
                # output-mode classifier treats as a coding or debug request.
                "output_mode": "direct_answer",
                "response_profile": "direct_answer",
                "chat_template_kwargs": {"enable_thinking": False},
                "diagnostic": False,
            },
            recall=RecallDirective(enabled=False, required=False, max_items=0),
            context=CortexClientContext(
                messages=[LLMMessage(role="user", content=prompt)],
                raw_user_text=prompt,
                user_message=prompt,
                trace_id=str(corr),
                metadata={
                    "scope": scope,
                    "kind": kind,
                    "node_count": len(nodes),
                    "graph_compression_summarize": True,
                },
            ),
        )
        if not reply_channel:
            raise ValueError("cortex_reply_channel_empty")
        return BaseEnvelope(
            kind=REQUEST_KIND,
            correlation_id=corr,
            reply_to=reply_channel,
            source=ServiceRef(name=self._service_name, version=self._service_version),
            payload=req.model_dump(mode="json"),
        )

    async def _llm_summarize(self, *, scope: str, kind: str, nodes: Set[str]) -> tuple[str, str]:
        corr = uuid.uuid4()
        reply_channel = f"{self._result_prefix}:{corr}"
        envelope = self.build_request(scope=scope, kind=kind, nodes=nodes, corr=corr, reply_channel=reply_channel)
        msg = await self._bus.rpc_request(
            self._request_channel,
            envelope,
            reply_channel=reply_channel,
            timeout_sec=self._timeout_sec,
        )
        data = msg.get("data") if isinstance(msg, dict) else None
        decoded = self._bus.codec.decode(data)
        if not decoded.ok:
            raise RuntimeError(f"cortex_decode_failed:{decoded.error}")
        text = _final_text(decoded.envelope.payload)
        if not text:
            raise ValueError("cortex_empty_summary")
        return text[:1000], "llm"

    def _structural_summary(self, *, scope: str, kind: str, nodes: Set[str]) -> str:
        sample = sorted(nodes)[:3]
        labels = [n.rsplit("/", 1)[-1].rsplit("#", 1)[-1] for n in sample]
        return (
            f"[structural] {scope} {kind} cluster: {len(nodes)} nodes. "
            f"Sample: {', '.join(labels)}."
        )
