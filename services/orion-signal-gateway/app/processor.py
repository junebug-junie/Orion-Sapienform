"""Signal processing loop: adapts raw bus events into OrionSignalV1 and emits them."""
import logging
import time
from typing import Optional

from opentelemetry import trace

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.signals.adapters import ADAPTERS
from orion.signals.adapters.result import normalize_adapter_result
from orion.signals.causal_helpers import with_missed_parent_notes
from orion.signals.models import OrionSignalV1
from orion.signals.registry import ORGAN_REGISTRY

from .normalization_state import NormalizationStateRegistry
from .passthrough import PassthroughValidator
from .settings import settings
from .signal_window import SignalWindow

logger = logging.getLogger(__name__)


def _otel_dimension_exportable(key: str, allow: list[str]) -> bool:
    """``OTEL_DIMENSION_ALLOWLIST`` plus known metric-decomposition suffixes (e.g. ``gpu_util_level``)."""
    if key in allow:
        return True
    return key.endswith(("_level", "_trend", "_volatility"))


class SignalProcessor:
    def __init__(
        self,
        *,
        bus: OrionBusAsync,
        signal_window: SignalWindow,
        norm_state: NormalizationStateRegistry,
        output_channel_prefix: str,
        passthrough_pattern: str,
        service_ref: ServiceRef,
    ):
        self._bus = bus
        self._window = signal_window
        self._norm_state = norm_state
        self._output_prefix = output_channel_prefix
        self._passthrough_pattern = passthrough_pattern
        self._source = service_ref
        self._passthrough = PassthroughValidator()
        self._passthrough_dedupe_mono: dict[tuple[str, str], float] = {}

    def _prune_passthrough_dedupe(self) -> None:
        now = time.monotonic()
        for k, exp in list(self._passthrough_dedupe_mono.items()):
            if exp < now:
                self._passthrough_dedupe_mono.pop(k, None)

    def _passthrough_dedupe_key(self, signal: OrionSignalV1) -> Optional[tuple[str, str]]:
        sid = (signal.source_event_id or "").strip()
        if not sid:
            return None
        return (signal.organ_id, sid)

    def _should_suppress_adapted(self, signal: OrionSignalV1) -> bool:
        if not settings.SUPPRESS_ADAPTED_WHEN_PASSTHROUGH:
            return False
        key = self._passthrough_dedupe_key(signal)
        if key is None:
            return False
        self._prune_passthrough_dedupe()
        return self._passthrough_dedupe_mono.get(key, 0.0) > time.monotonic()

    def _record_passthrough_dedupe(self, signal: OrionSignalV1) -> None:
        if not settings.SUPPRESS_ADAPTED_WHEN_PASSTHROUGH:
            return
        key = self._passthrough_dedupe_key(signal)
        if key is None:
            return
        self._prune_passthrough_dedupe()
        self._passthrough_dedupe_mono[key] = time.monotonic() + float(settings.PASSTHROUGH_DEDUPE_WINDOW_SEC)

    async def handle_envelope(self, env: BaseEnvelope) -> None:
        """Handle an incoming bus envelope: adapt or passthrough, then emit."""
        payload = env.payload
        if not isinstance(payload, dict):
            if hasattr(payload, "model_dump"):
                payload = payload.model_dump(mode="json")
            else:
                logger.debug(f"Dropping non-dict payload kind={env.kind}")
                return

        if env.kind and env.kind.startswith("signal."):
            if env.source and env.source.name == settings.SERVICE_NAME:
                return
            signal = self._passthrough.validate(payload)
            if signal is not None:
                self._record_passthrough_dedupe(signal)
                await self._emit_passthrough(signal)
            return

        kind = str(env.kind or "")
        kind_lower = kind.lower()
        if (
            env.correlation_id
            and (
                kind_lower.startswith("orion:cognition:trace")
                or kind_lower in {"cognition.trace", "cognition.trace.v1"}
                or "cognition:trace" in kind_lower
            )
        ):
            payload = {**payload, "_envelope_correlation_id": env.correlation_id}

        prior = self._window.get_all()
        for adapter in ADAPTERS:
            try:
                if not adapter.can_handle(env.kind or "", payload):
                    continue
                norm_ctx = self._norm_state.get(adapter.organ_id)
                raw = adapter.adapt(
                    channel=env.kind or "",
                    payload=payload,
                    registry=ORGAN_REGISTRY,
                    prior_signals=prior,
                    norm_ctx=norm_ctx,
                )
                signals = normalize_adapter_result(raw)
                if not signals:
                    continue
                for signal in signals:
                    if self._should_suppress_adapted(signal):
                        logger.debug(
                            "Suppressing adapted signal organ=%s kind=%s",
                            signal.organ_id,
                            signal.signal_kind,
                        )
                        continue
                    signal = with_missed_parent_notes(signal, prior, ORGAN_REGISTRY)
                    await self._emit_traced(signal, prior=prior)
                break
            except Exception as exc:
                logger.error(f"Adapter {adapter.organ_id} raised: {exc}", exc_info=True)

    async def _emit_passthrough(self, signal: OrionSignalV1) -> None:
        """Self-hardened signal: re-emit without adapting."""
        # Dedupe key recorded in handle_envelope before this call when suppress mode is on.
        await self._publish(signal)

    async def _emit_traced(self, signal: OrionSignalV1, *, prior: dict[str, OrionSignalV1]) -> None:
        """Start a local span, then publish the signal unchanged.

        Chat-turn trace ids are not copied onto OrionSignalV1. ``prior`` is
        unused now that parent span ids are not read off other signals.
        """
        del prior
        tracer = trace.get_tracer(__name__)
        allow = settings.OTEL_DIMENSION_ALLOWLIST
        with tracer.start_as_current_span(
            f"signal.{signal.organ_id}.{signal.signal_kind}",
        ) as span:
            span.set_attribute("organ_id", signal.organ_id)
            span.set_attribute("organ_class", signal.organ_class.value)
            span.set_attribute("signal_kind", signal.signal_kind)
            span.set_attribute("correlation_id", signal.source_event_id or "")
            for k, v in signal.dimensions.items():
                if not _otel_dimension_exportable(k, allow):
                    continue
                span.set_attribute(f"dim.{k}", float(v))
        await self._publish(signal)

    async def _publish(self, signal: OrionSignalV1) -> None:
        self._window.put(signal)
        channel = f"{self._output_prefix}:{signal.organ_id}"
        env = BaseEnvelope(
            kind=f"signal.{signal.organ_id}.{signal.signal_kind}",
            source=self._source,
            payload=signal.model_dump(mode="json"),
        )
        try:
            await self._bus.publish(channel, env)
            logger.debug(
                f"Emitted signal organ={signal.organ_id} kind={signal.signal_kind} id={signal.signal_id}"
            )
        except Exception as exc:
            logger.error(f"Failed to emit signal: {exc}")
