"""Does a memory put the words of somebody Juniper quoted into her mouth?

She writes "What do you make of this thread?" and brings a part "Pears rot from the inside out". A memory "Juniper told me that
pears rot" can cite her own line, and that line is really hers. So the quote proves nothing here. The words of the statement do.
Two questions, both on content words (function words out, endings cut), and both answered from her own messages of the episode:

* Is it hers? A third of the statement's words must stand in what she wrote. This also stops a paraphrase of the part.
* Is it theirs? Two words that share one sentence of a part, and that she did not write, are too many. In a short statement one is.

The numbers come from 876 real memories in her voices (2026-12-31, read only, counts only). With the thread made of unrelated
messages of hers, 6 in 100 true "Juniper told me" memories fail, and 8 in 100 "worked out together". With the thread made of the
memory's own source and another message as hers, more than 99 in 100 false ones fail. A thread that shares many
words with what she writes about was not measured. All of this is asked only in an episode where she brought words.

What still passes: a paraphrase in a sentence that is at least a third her own words, and one borrowed word in a longer
statement ("... and that her trees will rot"). Orion's own paraphrase of a part, in a reply, can support "worked out together" when
her line shares a word with the statement."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from orion.reference_library.lexical import tokenize

MIN_HERS = 1 / 3
SHORT_STATEMENT_WORDS = 4
# The frame every statement has ("Juniper told me", "Juniper and I worked out"). It says nothing about whose claim it is.
_FRAME = frozenset("juniper orion told tell tells said say says asked ask asks worked together think thinks".split())
_SENTENCE_END = re.compile(r"[.!?\n]+")
# "I told Juniper ..." is what Orion did. Any other "Juniper" in a thought can make her the one who said it.
_TOLD_HER = re.compile(r"\b(?:i|we) (?:\w+ )?(?:told|asked|showed|answered|reminded|warned|promised) juniper\b")
_SHE_SAID = re.compile(r"\bjuniper (?:\w+ )?(?:told|said|says|tells|mentioned)\b")


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            if ending in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2]:
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in tokenize(text) if w not in _FRAME}


def _borrowed(words: set[str], parts: Iterable[str], enough: int) -> bool:
    return any(len(words & content_words(sentence)) >= enough for part in parts for sentence in _SENTENCE_END.split(part))


def puts_their_words_in_her_mouth(
    statement: str, *, voice: str, her_prompts: Sequence[str], parts: Sequence[str], reply_quotes: Sequence[str] = (),
    replies: Sequence[str] = (), cites_the_message: bool,
) -> bool:
    """``her_prompts`` and ``parts``: all of the episode's. ``reply_quotes`` / ``replies``: what the memory quotes of Orion's replies,
    and those replies whole. ``cites_the_message``: the memory cites a message that brought words."""
    if not parts:
        return False
    hers = content_words("\n".join(her_prompts))
    words = content_words(statement)
    not_hers = words - hers
    borrowed = _borrowed(not_hers, parts, 1 if len(words) <= SHORT_STATEMENT_WORDS else 2)
    if voice not in ("juniper_said", "worked_out_together"):
        plain = " ".join(statement.lower().split())
        if re.search(r"\bjuniper\b", _TOLD_HER.sub("", plain)) is None:
            return False
        return borrowed or bool(cites_the_message and _SHE_SAID.search(plain) and len(words & hers) < MIN_HERS * len(words))
    if borrowed or any(_borrowed(content_words(q) - hers, parts, 2) for q in reply_quotes):
        return True
    if not cites_the_message:
        return False
    support = set(hers)
    if voice == "worked_out_together":
        if not words & hers:
            return True
        support |= content_words("\n".join(replies)) - set().union(*map(content_words, parts))
    return len(words & support) < MIN_HERS * len(words)


__all__ = ["MIN_HERS", "SHORT_STATEMENT_WORDS", "content_words", "puts_their_words_in_her_mouth"]
