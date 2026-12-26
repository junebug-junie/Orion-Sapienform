"""SQL for the daily work-in-play page. Hub uses $1 placeholders (asyncpg)."""

UPSERT_SQL = """
INSERT INTO orion_dev_arc_roundup (day_id, written_at, payload, sources)
VALUES ($1, $2, $3::jsonb, $4::jsonb)
ON CONFLICT (day_id) DO UPDATE
SET written_at = EXCLUDED.written_at, payload = EXCLUDED.payload, sources = EXCLUDED.sources
"""
NEWEST_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup ORDER BY day_id DESC LIMIT 1"
DAY_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup WHERE day_id = $1"
PRUNE_SQL = "DELETE FROM orion_dev_arc_roundup WHERE day_id < $1"
