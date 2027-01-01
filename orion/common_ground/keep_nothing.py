"""A turn whose words may not be stored ("Don't keep what is said", the Talk panel).

The bus half. Most records of a turn leave their service as a publish, and orion-sql-writer stores them. So such a turn gets a bus that
sends requests and answers, and nothing else: a record somebody adds later is stopped too, without being named here. It asks at each
record, because the panel can be used while the turn runs.

It does NOT reach what a service writes itself: direct SQL, files, Redis, its log, or a publisher with a bus of its own. Each of those
asks ``orion.core.bus.not_kept.nothing_is_kept()``. services/orion-hub/tests/test_not_kept_walk.py walks one turn through all the
services with a planted word, and looks at every one of those ways out."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger("orion.common_ground.keep_nothing")


class KeepNothingBus:
    """The bus of one turn. Requests (``rpc_request``), reads and everything else go through. ``publish`` reaches only ``answers``."""

    def __init__(self, bus: Any, *, answers: frozenset[str] = frozenset(), when: Callable[[], bool] = lambda: True) -> None:
        self._bus, self._answers, self._when = bus, answers, when

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bus, name)

    async def publish(self, channel: str, message: Any, *args: Any, **kwargs: Any) -> Any:
        if channel in self._answers or not self._when():
            return await self._bus.publish(channel, message, *args, **kwargs)
        logger.info("keep_nothing_not_published channel=%s", channel)
        return None


def quiet(bus: Any, *, answers: frozenset[str] = frozenset(), when: Callable[[], bool] = lambda: True) -> Any:
    return bus if bus is None or isinstance(bus, KeepNothingBus) else KeepNothingBus(bus, answers=answers, when=when)


class _QuietCortexClient:
    """The client itself, with the word added to each request that is made while nothing is kept."""

    def __init__(self, client: Callable[[Any], Awaitable[Any]], when: Callable[[], bool]) -> None:
        self._client, self._when = client, when

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def __call__(self, plan_request: Any) -> Any:
        if self._when():
            plan_request = plan_request.model_copy(update={"context": {**(plan_request.context or {}), "keep_nothing": True}})
        return await self._client(plan_request)


def quiet_cortex_client(client: Callable[[Any], Awaitable[Any]], *, when: Callable[[], bool] = lambda: True) -> Callable[[Any], Awaitable[Any]]:
    """orion-cortex-exec publishes a trace of every plan, with the prompt and the answer. This tells it not to."""
    return _QuietCortexClient(client, when)


__all__ = ["KeepNothingBus", "quiet", "quiet_cortex_client"]
