"""orion-prediction's own FastAPI app, tables' SQL and settle loop, in a process of its own: both services call their package ``app``.

Started by test_expecting_end_to_end_postgres.py with that service's folder as the working directory. Left out: the forecast loops, the
bus and the role check of its startup. argv: port, a database address whose options name the test's schema."""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import uvicorn
from app import main
from app.mind_expectations import TABLES, MindExpectations
from app.store import PostgresStore


class Redis:
    async def get(self, key):
        return '{"concerns": []}'


async def serve(port: int, dsn: str) -> None:
    store = PostgresStore(dsn)
    store.check_schema(TABLES)
    main.mind_expectations = MindExpectations(store)
    main._bus = SimpleNamespace(redis=Redis())
    main.MIND_EXPECTATION_TICK_SEC = 0.2
    settling = asyncio.create_task(main._mind_expectations_forever())
    try:
        await uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, lifespan="off", log_level="warning")).serve()
    finally:
        settling.cancel()
        store.close()


if __name__ == "__main__":
    asyncio.run(serve(int(sys.argv[1]), sys.argv[2]))
