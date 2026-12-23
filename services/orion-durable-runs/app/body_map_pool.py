"""The threads that wait for a body map (Orion, PR #5837 r2 Q3).

A caller of ``orion.dig.body_map.map_changed_paths`` can wait up to 200 s for a rebuild. In asyncio's shared pool (32
threads here) a backlog of review briefs could take every thread for that long (33 briefs were written in one minute on
2026-12-09), and the stores, ledgers and the self-monitor that share it would stop. So these waits get threads of their
own: four for the brief writer and four for Hub's route, so a backlog of briefs cannot hold up a round either.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable

WORKERS = 4
_briefs = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="body-map-brief")
_hub = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="body-map-hub")


async def for_brief(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return await asyncio.get_running_loop().run_in_executor(_briefs, partial(fn, *args, **kwargs))


async def for_hub(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return await asyncio.get_running_loop().run_in_executor(_hub, partial(fn, *args, **kwargs))


__all__ = ["WORKERS", "for_brief", "for_hub"]
