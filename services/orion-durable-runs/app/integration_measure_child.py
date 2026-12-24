"""The integration measure's own process: about a CPU-hour at the lowest priority, away from the service's event loop.

    python -m app.integration_measure_child  < {"dsn": ..., "window_end": "2026-12-28", "workers": 2}

Prints one JSON object, the row without its id and times, and exits 0. Anything that breaks goes to stderr with exit 1.
The parent (app/integration_measure_graph.py) sets the time limit and kills the whole process group. Reads only.
"""
from __future__ import annotations

import os

# Before numpy: each worker is one thread, so the worker count is the CPU count.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from typing import Any  # noqa: E402

STATEMENT_TIMEOUT_MS = 600_000
NICE = 19


def as_text(value: Any) -> str:
    """A value as psql -At prints it: the loaders were written against that text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "t" if value else "f"
    return str(value)


def reader(dsn: str, connect: Any = None):
    """One read-only connection a query. None is open when the workers are forked."""
    if connect is None:
        import psycopg

        connect = psycopg.connect

    def read(sql: str) -> list[list[str]]:
        options = f"-c default_transaction_read_only=on -c timezone=UTC -c statement_timeout={STATEMENT_TIMEOUT_MS}"
        with connect(dsn, options=options) as conn:
            return [[as_text(v) for v in row] for row in conn.execute(sql).fetchall()]
    return read


def main() -> int:
    os.nice(NICE)  # the workers are forked from here and keep it
    began = time.monotonic()
    asked = json.load(sys.stdin)
    from orion.substrate import integration_measure as im
    from orion.substrate.integration_rung_load import pool_runner

    workers = int(asked["workers"])
    row = im.measure(reader(asked["dsn"]), date.fromisoformat(asked["window_end"]), runner=lambda world: pool_runner(world, workers),
                     say=lambda text: print(f"integration_measure window_end={asked['window_end']} {text}", file=sys.stderr, flush=True))
    used = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]  # the workers have ended by now
    row |= {"wall_sec": round(time.monotonic() - began, 1), "cpu_sec": round(sum(u.ru_utime + u.ru_stime for u in used), 1)}
    json.dump(row, sys.stdout, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
