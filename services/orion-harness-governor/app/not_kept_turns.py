"""Turns whose words may not be stored any more, because "Don't keep what is said" was pressed while they ran.

A turn that started that way says so in its request. This is for the press in between: Hub sends it (app/interject_listener.py,
op ``keep_nothing``) and every record of that turn asks here right before it leaves. In memory only: a restart ends the turn too."""

from __future__ import annotations

from collections import OrderedDict

_KEPT_IN_MIND = 500
_told: "OrderedDict[str, None]" = OrderedDict()


def stop_keeping(chat_id: str) -> None:
    """Also before the turn has reached this service."""
    _told[str(chat_id)] = None
    while len(_told) > _KEPT_IN_MIND:
        _told.popitem(last=False)


def was_told(chat_id: str) -> bool:
    return bool(chat_id) and str(chat_id) in _told


__all__ = ["stop_keeping", "was_told"]
