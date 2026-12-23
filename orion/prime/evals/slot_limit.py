"""Run a replay with the number of slots Prime had then.

The November replays compare against what really happened, and Prime had 3 slots until 2026-12-23. With today's number
every concern would find room and the replays would test nothing."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

HISTORICAL_SLOTS = 3


@contextmanager
def slot_limit(n: int = HISTORICAL_SLOTS) -> Iterator[None]:
    """``MAX_CONCERNS`` is ``n`` in every loaded orion.prime module that imported it, then what it was."""
    held = {m: m.MAX_CONCERNS for name, m in list(sys.modules.items())
            if name.startswith("orion.prime.") and hasattr(m, "MAX_CONCERNS")}
    for m in held:
        m.MAX_CONCERNS = n
    try:
        yield
    finally:
        for m, was in held.items():
            m.MAX_CONCERNS = was
