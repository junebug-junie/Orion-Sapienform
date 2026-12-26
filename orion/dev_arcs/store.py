"""SQL for the daily work-in-play page. Hub uses $1 placeholders (asyncpg)."""

TABLE = "orion_dev_arc_roundup"


def is_missing_table(exc: BaseException) -> bool:
    """True when the read failed because the page's table does not exist (SQLSTATE 42P01)."""
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate:
        return sqlstate == "42P01"  # a missing column also says "does not exist"
    text = str(exc).lower()
    return "undefined table" in text or (TABLE in text and "does not exist" in text)


UPSERT_SQL = """
INSERT INTO orion_dev_arc_roundup (day_id, written_at, payload, sources)
VALUES ($1, $2, $3::jsonb, $4::jsonb)
ON CONFLICT (day_id) DO UPDATE
SET written_at = EXCLUDED.written_at, payload = EXCLUDED.payload, sources = EXCLUDED.sources
"""
NEWEST_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup ORDER BY day_id DESC LIMIT 1"
DAY_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup WHERE day_id = $1"
PRUNE_SQL = "DELETE FROM orion_dev_arc_roundup WHERE day_id < $1"
