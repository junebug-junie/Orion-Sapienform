"""The one place that reads, for somebody Orion met, the words Juniper brought from them (a Reddit answer she pasted in).

They are stored beside her own line, one part per speaker (orion/schemas/carried.py). Only a part that she marked as the speaker's exact
words counts as theirs. A summary, or a part she said nothing about, is a description: it can be cited as ``told_about``, never as theirs.
"""
from __future__ import annotations

from typing import Optional

from orion.schemas.carried import PARTS_SQL

OWN = "own"
# A part in the columns of THEIR_ROWS_SQL. corr: Juniper's turn, the one that brought it. how: what she said the words are.
_ROWS = ("SELECT 'carried_part:' || part_id AS ref, part_id AS id, split_part(part_id, '#', 1) AS corr, speaker AS s, brought_at AS at, text AS words, "
         f"'carried' AS kind, words AS how FROM {PARTS_SQL}")


def own_words_sql(*, where: str) -> str:
    """The speakers' own words. ``where`` is over s (speaker), at and id."""
    return f"SELECT * FROM ({_ROWS}) brought WHERE how = '{OWN}' AND ({where})"


def all_parts_sql(*, where: str) -> str:
    """Every part, also the ones that are not exact words. For showing, with ``how_words`` beside each."""
    return f"SELECT * FROM ({_ROWS}) brought WHERE {where}"


def how_words(how: Optional[str]) -> str:
    return {OWN: "their exact words", "summary": "a summary, not their exact words"}.get(str(how), "Juniper did not say whether these are their exact words")


def cite_of(part: str, how: Optional[str]) -> str:
    """The cite that a part can have."""
    return f"{'carried' if how == OWN else 'told_about:carried'}:{part}"


__all__ = ["OWN", "all_parts_sql", "cite_of", "how_words", "own_words_sql"]
