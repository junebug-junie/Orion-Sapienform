"""After a test on Orion's own mind has ended: did the other draw on the feed get in its way? (issues #3291 and #5155)

    python -m orion.self_tests.evals.run_shuffle_check <test_id> --dsn <a login that may read experience_shown_shuffle>

One feed in ten is shuffled by orion-durable-runs. Hub runs the tests and may not read that mark, so the answer does not hold it. A person
with a login that may read both runs this. It refuses a test that has not ended, and prints counts and means only.
"""
from __future__ import annotations

import argparse
import asyncio
from typing import Any

SQL = """
SELECT CASE WHEN d.lost THEN 'without the feed' WHEN s.shuffled THEN 'shuffled feed' WHEN s.shuffled IS NULL THEN 'no mark' ELSE 'usual feed' END AS grp,
       d.kind, count(*) AS runs, count(r.novelty) AS scored, avg(r.novelty) AS novelty
FROM orion_self_test_draw d
JOIN orion_self_test t ON t.test_id = d.test_id AND t.ended_at IS NOT NULL
LEFT JOIN curiosity_offer_decisions o ON o.run_id = d.run_id
LEFT JOIN experience_shown_shuffle s ON s.shown_id = o.constants->>'now_shown_id'
LEFT JOIN curiosity_finding_register r ON r.run_id = d.run_id
WHERE d.test_id = $1 GROUP BY 1, 2 ORDER BY 2, 1"""


async def check(conn: Any, test_id: str) -> list[str]:
    rows = await conn.fetch(SQL, test_id)
    if not rows:
        return [f"{test_id}: no such test, or it has not ended."]
    return [f"{r['kind']}, {r['grp']}: {r['runs']} runs, {r['scored']} scored, mean novelty "
            + ("none" if r["novelty"] is None else f"{r['novelty']:.3f}") for r in rows]


async def _main(test_id: str, dsn: str) -> None:
    import asyncpg

    conn = await asyncpg.connect(dsn)
    try:
        print("\n".join(await check(conn, test_id)))
    finally:
        await conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("test_id")
    ap.add_argument("--dsn", required=True)
    args = ap.parse_args()
    asyncio.run(_main(args.test_id, args.dsn))
