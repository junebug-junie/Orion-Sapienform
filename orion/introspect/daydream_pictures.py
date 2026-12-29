"""Find the pictures Orion made, for the orion-introspect ``daydream_pictures`` tool (issue #5432).

Read-only SELECTs, run by orion-hub's responder in a READ ONLY transaction. Four places hold them:

* ``reverie_visual_chain``: painted from a waking daydream (kind ``daydream``).
* ``dreams.fragments``: painted inside a dream (kind ``dream``). A dream picture writes no chain row on purpose,
  so that it does not count as a waking painting. It is listed once its dream has ended, with the dream's time.
  That column has no zone. It is UTC because orion-dream stamps UTC and the database runs in UTC.
* ``orion_paint_notice``: painted because Orion asked with `dig paint` (kind ``asked``). It has a chain row too;
  the ask wins, because it says why the picture exists.
* ``chat_history_log.client_meta``: an image file from Orion's folder that they put on a reply (kind ``file``).
  Only what that message carries is read: the hash and the file's name, never the words of the chat.

From the chain only ``created_at`` and two keys of ``chain_json`` are read: ``artifact_sha256`` and ``description``. The
sibling keys (``prompt``, ``context_text``, ``self_study_text``, ``memory_text``) hold recall and self-study
seed text and are left alone on purpose, as in ``endogenous_outreach._fetch_current_daydream``. The
``prior_description`` column is not used either: when captioning fails it carries the previous picture's caption.
A dream gives only its picture's hash and caption, not the passage. An ask gives the words Orion asked with.

Search is by the words of the caption, and of the ask, not by meaning. Each word of the query counts for more the
fewer pictures hold it, so "a picture of a lighthouse" ranks the lighthouse above every caption that says "picture".
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from orion.schemas.introspect import IntrospectItemV1, clip_text

CAPTION_BY = "a vision host, not you"

_PICTURES = """
pictures as (
  select distinct on (sha) sha, caption, made, asked_for, dream_id, created_at
  from (
    select chain_json->>'artifact_sha256' as sha,
           btrim(coalesce(chain_json->>'description', '')) as caption,
           'daydream' as made, null::text as asked_for, null::text as dream_id, created_at, 3 as rank
    from reverie_visual_chain
    union all
    select hop->>'sha256', btrim(coalesce(hop->>'caption', '')),
           'dream', null, 'dream:' || d.id, d.created_at at time zone 'UTC', 2
    from dreams d
    cross join lateral jsonb_array_elements(
      case when jsonb_typeof(d.fragments) = 'array' then d.fragments else '[]'::jsonb end) hop
    -- the same test as Hub's /api/dream/carry/image, which serves the file to her page
    where d.metrics->'_dream_audit'->>'profile' = 'dream.carry' and hop->>'kind' = 'image'
    union all
    select file_sha256, btrim(coalesce(caption, '')), 'asked', clipped_prompt, null, created_at, 1
    from orion_paint_notice
    union all
    select pic->>'sha256', btrim(coalesce(pic->>'caption', '')), 'file', null, null, c.created_at at time zone 'UTC', 4
    from chat_history_log c
    cross join lateral jsonb_array_elements(
      case when jsonb_typeof(c.client_meta->'attachments') = 'array' then c.client_meta->'attachments'
           else '[]'::jsonb end) pic
    where c.client_meta @> '{"attachments": [{"origin": "file"}]}' and pic->>'origin' = 'file'
  ) rows
  where sha ~ '^[0-9a-f]{64}$'
  order by sha, rank, (caption = ''), created_at
)"""

_COLUMNS = "sha, caption, made, asked_for, dream_id, created_at"

RECENT_SQL = f"""
with {_PICTURES}
select {_COLUMNS}, count(*) over () as total
from pictures
where ($1::timestamptz is null or created_at >= $1) and ($3::text is null or made = $3)
order by created_at desc, sha
limit $2
"""

# 0 when the query holds only words Postgres drops ("the", "of"): nothing was searched, so it is not "no match".
QUERY_WORDS_SQL = "select cardinality(tsvector_to_array(to_tsvector('english', $1))) as words"

SEARCH_SQL = f"""
with {_PICTURES},
docs as materialized (
  select *, tsvector_to_array(to_tsvector('english', caption || ' ' || coalesce(asked_for, ''))) as words
  from pictures
  where ($1::timestamptz is null or created_at >= $1) and ($4::text is null or made = $4)
),
asked as (select unnest(tsvector_to_array(to_tsvector('english', $3))) as word),
hits as (select d.sha, a.word from docs d join asked a on a.word = any(d.words)),
weights as (
  select word, ln(1 + (select count(*) from docs)::float8 / count(*)) as weight from hits group by word
)
select d.sha, d.caption, d.made, d.asked_for, d.dream_id, d.created_at, sum(w.weight) as score,
       array_agg(h.word order by h.word) as matched, count(*) over () as total
from hits h join weights w using (word) join docs d using (sha)
group by d.sha, d.caption, d.made, d.asked_for, d.dream_id, d.created_at
order by score desc, d.created_at desc, d.sha
limit $2
"""

# Two rows are enough to know that a short id names more than one picture.
RESOLVE_SQL = f"""
with {_PICTURES}
select {_COLUMNS} from pictures where sha like $1 || '%' order by created_at desc limit 2
"""


class NothingToSearch(ValueError):
    """The query has no word that a caption search can use."""


async def find_pictures(
    conn: Any, *, query: str | None, since: datetime | None, limit: int, kind: str | None = None,
) -> tuple[list[IntrospectItemV1], int]:
    if query is None:
        rows = await conn.fetch(RECENT_SQL, since, limit, kind)
    else:
        words = await conn.fetch(QUERY_WORDS_SQL, query)
        if not words or not words[0]["words"]:
            raise NothingToSearch("query has only very common words; name something the picture shows")
        rows = await conn.fetch(SEARCH_SQL, since, limit, query, kind)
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
    why = {}
    if row["dream_id"]:
        why["dream_id"] = row["dream_id"]
    if row["asked_for"]:
        why["you_asked_for"] = row["asked_for"]
    return IntrospectItemV1(
        id=f"{row['made']}_picture:{row['sha']}",
        occurred_at=row["created_at"],
        kind=f"{row['made']}_picture",
        epistemic_status="unsettled",
        text=caption or "(no caption was written for this picture)",
        truncated=truncated,
        extra={"picture": row["sha"], "caption_by": CAPTION_BY if caption and row["made"] != "file" else None, **why, **extra},
    )
