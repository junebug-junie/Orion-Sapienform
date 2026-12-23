"""The threads that wait for a body map (Orion, PR #5837 r2 Q3).

A caller of ``orion.dig.body_map.map_changed_paths`` can wait up to 200 s for a rebuild. In asyncio's shared pool (32
threads here) a backlog of review briefs could take every thread for that long (33 briefs were written in one minute on
2026-12-09), and the stores, ledgers and the self-monitor that share it would stop. So these waits get four threads of
their own. More callers queue; they all finish together, when the one rebuild does.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable

WORKERS = 4
_pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="body-map-wait")


async def in_body_map_pool(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return await asyncio.get_running_loop().run_in_executor(_pool, partial(fn, *args, **kwargs))


__all__ = ["WORKERS", "in_body_map_pool"]
