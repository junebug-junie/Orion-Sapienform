"""The mark on every message of a turn whose words may not be stored ("Don't keep what is said", the Talk panel).

It is ``trace["keep_nothing"]`` of the envelope, so it needs no field in any payload, and an older service lets it pass. Whoever starts
such a turn says so once (``keeping_nothing``). From then on every envelope that is sent from there through ``OrionBusAsync`` is marked,
and also from a task that was started there. A service that takes in a marked message does its work the same way (``handling``), so its
own requests and its answer are marked too. orion-bus-mirror, which records every message, then records only that there was one
(services/orion-bus-mirror/app/private_payloads.py).

A mark stops nothing by itself. A publisher that does not use ``OrionBusAsync``, a direct SQL write, a file, a Redis key and a log line
have no mark, and orion-sql-writer does not read it. Whatever writes words of a turn in one of those ways asks ``nothing_is_kept()``
first. A worker thread sees it through ``asyncio.to_thread``; a bare ``run_in_executor`` needs ``contextvars.copy_context()``."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Union

from .bus_schemas import BaseEnvelope

MARK = "keep_nothing"

_when: ContextVar[Callable[[], bool]] = ContextVar("orion_bus_keeping_nothing", default=lambda: False)


@contextmanager
def keeping_nothing(when: Union[bool, Callable[[], bool]] = True) -> Iterator[None]:
    """``when`` can be a question that is asked for every message: the choice can be made while the turn runs."""
    token = _when.set(when if callable(when) else lambda: when)
    try:
        yield
    finally:
        _when.reset(token)


def from_here_on(when: Union[bool, Callable[[], bool]]) -> None:
    """The same for the rest of this task, and for tasks it starts. A loop says it anew for each thing it takes."""
    _when.set(when if callable(when) else lambda: when)


def handling(envelope: Any) -> Any:
    """Around the work that a received message asks for."""
    return keeping_nothing(is_marked(getattr(envelope, "trace", None)))


def nothing_is_kept() -> bool:
    return _when.get()()


def is_marked(trace: Any) -> bool:
    return isinstance(trace, dict) and trace.get(MARK) is True


def marked(message: Any) -> Any:
    """The message as it is sent from here."""
    if not nothing_is_kept():
        return message
    if isinstance(message, BaseEnvelope):
        return message.model_copy(update={"trace": {**(message.trace or {}), MARK: True}})
    if isinstance(message, dict) and message.get("schema") == "orion.envelope":
        return {**message, "trace": {**(message.get("trace") or {}), MARK: True}}
    return message


__all__ = ["MARK", "from_here_on", "handling", "is_marked", "keeping_nothing", "marked", "nothing_is_kept"]
