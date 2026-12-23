"""Find Orion's old daydream pictures, for the orion-introspect ``daydream_pictures`` tool (issue #5432).

Read-only SELECTs over ``reverie_visual_chain``, run by orion-hub's responder in a READ ONLY transaction.

Only ``created_at`` and two keys of ``chain_json`` are read: ``artifact_sha256`` and ``description``. The
sibling keys (``prompt``, ``context_text``, ``self_study_text``, ``memory_text``) hold recall and self-study
seed text and are left alone on purpose, as in ``endogenous_outreach._fetch_current_daydream``. The
``prior_description`` column is not used either: when captioning fails it carries the previous picture's caption.

Search is by the caption's words, not by meaning. Each word of the query counts for more the fewer
captions hold it, so "a picture of a lighthouse" ranks the lighthouse above every caption that says "picture".
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from orion.schemas.introspect import IntrospectItemV1, clip_text

CAPTION_BY = "a vision host, not you"

_PICTURES = """
pictures as (
  select distinct on (sha) sha, caption, created_at
  from (
    select chain_json->>'artifact_sha256' as sha,
           btrim(coalesce(chain_json->>'description', '')) as caption,
           created_at
    from reverie_visual_chain
  ) rows
  where sha ~ '^[0-9a-f]{64}$'
  order by sha, (caption = ''), created_at
)"""

RECENT_SQL = f"""
with {_PICTURES}
select sha, caption, created_at, count(*) over () as total
from pictures
where $1::timestamptz is null or created_at >= $1
order by created_at desc, sha
limit $2
"""

# 0 when the query holds only words Postgres drops ("the", "of"): nothing was searched, so it is not "no match".
QUERY_WORDS_SQL = "select cardinality(tsvector_to_array(to_tsvector('english', $1))) as words"

SEARCH_SQL = f"""
with {_PICTURES},
docs as materialized (
  select sha, caption, created_at, tsvector_to_array(to_tsvector('english', caption)) as words
  from pictures
  where $1::timestamptz is null or created_at >= $1
),
asked as (select unnest(tsvector_to_array(to_tsvector('english', $3))) as word),
hits as (select d.sha, a.word from docs d join asked a on a.word = any(d.words)),
weights as (
  select word, ln(1 + (select count(*) from docs)::float8 / count(*)) as weight from hits group by word
)
select d.sha, d.caption, d.created_at, sum(w.weight) as score,
       array_agg(h.word order by h.word) as matched, count(*) over () as total
from hits h join weights w using (word) join docs d using (sha)
group by d.sha, d.caption, d.created_at
order by score desc, d.created_at desc, d.sha
limit $2
"""

# Two rows are enough to know that a short id names more than one picture.
RESOLVE_SQL = f"""
with {_PICTURES}
select sha, caption, created_at from pictures where sha like $1 || '%' order by created_at desc limit 2
"""


class NothingToSearch(ValueError):
    """The query has no word that a caption search can use."""


async def find_pictures(
    conn: Any, *, query: str | None, since: datetime | None, limit: int,
) -> tuple[list[IntrospectItemV1], int]:
    if query is None:
        rows = await conn.fetch(RECENT_SQL, since, limit)
    else:
        words = await conn.fetch(QUERY_WORDS_SQL, query)
        if not words or not words[0]["words"]:
            raise NothingToSearch("query has only very common words; name something the picture shows")
        rows = await conn.fetch(SEARCH_SQL, since, limit, query)
    items = [picture_item(row) for row in rows]
    if query is not None:
        for item, row in zip(items, rows):
            item.extra["matched_words"] = list(row["matched"])
    return items, int(rows[0]["total"]) if rows else 0


async def resolve_picture(conn: Any, prefix: str) -> list[Any]:
    """The rows whose hash starts with ``prefix``: none, one, or two (ambiguous)."""
    return list(await conn.fetch(RESOLVE_SQL, prefix))


def picture_item(row: Any, **extra: Any) -> IntrospectItemV1:
    caption, truncated = clip_text(row["caption"])
    return IntrospectItemV1(
        id=f"daydream_picture:{row['sha']}",
        occurred_at=row["created_at"],
        kind="daydream_picture",
        epistemic_status="unsettled",
        text=caption or "(no caption was written for this picture)",
        truncated=truncated,
        extra={"picture": row["sha"], "caption_by": CAPTION_BY if caption else None, **extra},
    )
