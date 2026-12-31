"""The one place that reads words somebody carried to Orion (a Reddit answer Juniper pasted in, with its own author as speaker).

Those stored parts belong to another pull request of the same design (section 1, "Said"). Until it is merged there is no such table, and
SOURCE is None: every reader here says NOT_THERE, and nothing reads that as "they said nothing". To connect it, set SOURCE to the names of
the table that pull request makes. No other file has to change.

Only a part whose words are the speaker's OWN counts as an exchange with them. A summary by the carrier is somebody else's description.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

NOT_THERE = "carried words are not stored anywhere yet, so none could be read"
OWN = "own"


@dataclass(frozen=True)
class CarriedSource:
    table: str
    id_col: str
    speaker_col: str
    text_col: str
    words_col: str    # holds "own" when the words are the speaker's own
    at_col: str       # timestamptz: when it was stored


SOURCE: Optional[CarriedSource] = None


def own_words_sql(source: CarriedSource, *, where: str) -> str:
    """The speakers' own carried words, in the same columns as THEIR_ROWS_SQL. ``where`` is over s (speaker), at and id."""
    return (f"SELECT * FROM (SELECT 'carried_part:' || {source.id_col} AS ref, {source.id_col}::text AS id, NULL::text AS corr, "
            f"{source.speaker_col} AS s, {source.at_col} AS at, {source.text_col} AS words, 'carried' AS kind FROM {source.table} "
            f"WHERE {source.words_col} = '{OWN}') carried WHERE {where}")


def one_part_sql(source: CarriedSource, id_sql: str) -> str:
    return (f"SELECT {source.id_col}::text AS id, {source.speaker_col} AS s, {source.at_col} AS at, {source.text_col} AS words, "
            f"{source.words_col} = '{OWN}' AS own FROM {source.table} WHERE {source.id_col}::text = {id_sql}")


__all__ = ["CarriedSource", "NOT_THERE", "OWN", "SOURCE", "one_part_sql", "own_words_sql"]
