"""A name somebody told Orion, looked for in ordinary text.

Whoever tells it picks it, and it can be an ordinary word. So it counts only whole, and only written as a name: with the capitals it was
told with, or with a capital on every word when it was told without any. No first word alone, and no fold to lower case. What this can not
tell apart is an ordinary word that begins a sentence.
"""
from __future__ import annotations

import re
import unicodedata

_CURLY = {0x2018: "'", 0x2019: "'"}


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).translate(_CURLY)


def told_name_re(name: str) -> re.Pattern[str]:
    words = _plain(name).split()
    if not words:
        raise ValueError("a name has a word in it")
    any_capital = any(w[0].isupper() for w in words)
    parts = [re.escape(w[0].upper()) + (f"(?i:{re.escape(w[1:])})" if w[1:] else "") if w[0].isupper() or not any_capital else re.escape(w) for w in words]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)")


def told_name_in(text: str, name: str) -> bool:
    return bool(str(name or "").strip()) and told_name_re(name).search(_plain(text)) is not None


__all__ = ["told_name_in", "told_name_re"]
