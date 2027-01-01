"""Does a memory put the words of somebody Juniper quoted into her mouth?

She writes "What do you make of this thread?" and brings a part "Pears rot from the inside out". A memory "Juniper told me that
pears rot" can cite her own line, or any other line of hers, and that line is really hers. So the quote proves nothing here. The
words of the statement do. Two questions, both on content words (function words out, endings cut), and both answered from her own
messages of the episode:

* Is it hers? A third of the statement's words must stand in what she wrote. This also stops a paraphrase of the part.
* Is it theirs? Two words that share one sentence of a part, and that she did not write, are too many. In a short statement in her
  voice one is.

All of this is asked only in an episode where she brought words. There it is asked of every memory in her voices, and of what any
other memory or question says that she said.

Measured on 1,249 real memories in her voices (2026-12-31, read only, counts only). With up to three unrelated messages as the
thread, 2 in 100 true "Juniper told me" memories fail, and 6 in 100 "worked out together". With the messages of a dozen other
conversations as the thread it is 6 and 18. With Orion's own replies as the thread, so on her own subject, it is 7 and 23, and that
overstates it for the second. Of false ones, with the memory's own source as the thread, more than 99 in 100 fail.

What still passes: a paraphrase in a sentence that is at least a third her own words, and one borrowed word in a longer
statement ("... and that her trees will rot"). Orion's own paraphrase of a part, in a reply, can support "worked out together" when
her line shares a word with the statement. A thought that says what she believes, in other words than the part's, passes too."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

from orion.reference_library.lexical import _STOPWORDS
from orion.schemas.carried import PLATFORMS

HER_VOICES = ("juniper_said", "worked_out_together")
QUESTION = "question"
MIN_HERS = 1 / 3
SHORT_STATEMENT_WORDS = 4
# The frame every statement has ("Juniper told me", "Juniper and I worked out"). It says nothing about whose claim it is.
_FRAME = frozenset("juniper orion told tell tells said say says asked ask asks worked together think thinks".split())
_SENTENCE_END = re.compile("[.!?\n" + "".join(map(chr, (0x3002, 0xFF01, 0xFF1F, 0x0964, 0x061F))) + "]+")
# Scripts written without spaces, first and last character: Thai to Myanmar, Khmer, and Chinese, Japanese and Korean.
_UNSPACED = ((0x0E00, 0x109F), (0x1780, 0x17FF), (0x2E80, 0x9FFF), (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
# "I told Juniper ..." is what Orion did. Any other "Juniper" in a thought can make her the one who said it.
_TOLD_HER = re.compile(r"\b(?:i|we) (?:\w+ )?(?:told|asked|showed|answered|reminded|warned|promised) (?:juniper|her)\b")
_SHE_SAID = re.compile(r"\b(?:juniper|she) (?:\w+ )?(?:told|tell|tells|said|say|says|mentioned|mention|mentions)\b")
_WHY_SHE_THINKS = re.compile(r"\bwhy (?:does|did) (?:juniper|she) (?:\w+ )?(?:think|believe|feel)\b")
_SOMEBODY = re.compile(r"\b(?:someone|somebody)\b")


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            if ending in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2]:
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _unspaced(char: str) -> bool:
    return any(first <= ord(char) <= last for first, last in _UNSPACED)


def _words(text: str) -> Iterable[str]:
    """The words of a text in any script. A run without spaces gives its pairs of characters."""
    folded = unicodedata.normalize("NFKC", text or "").casefold().replace(chr(0x2019), "'")
    folded = re.sub(r"'s\b", "", folded).replace("'", "")
    spaced, last = [], False
    for char in folded:
        now = _unspaced(char)
        if now != last:
            spaced.append(" ")
        spaced.append(char if unicodedata.category(char)[0] in "LMN" else " ")
        last = now
    for run in "".join(spaced).split():
        if _unspaced(run[0]):
            yield from (run[i:i + 2] for i in range(max(1, len(run) - 1)))
        elif len(run) > 1 and run not in _STOPWORDS:
            yield run


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _words(text) if w not in _FRAME}


def _borrowed(words: set[str], parts: Iterable[str], enough: int) -> bool:
    return any(len(words & content_words(sentence)) >= enough for part in parts for sentence in _SENTENCE_END.split(part))


def _enough_of(words: set[str], support: set[str]) -> bool:
    return bool(words) and len(words & support) >= MIN_HERS * len(words)


def _names_somebody(plain: str, speakers: Iterable[str]) -> bool:
    handles = [s.partition(":")[2].lower() for s in speakers]
    return bool(_SOMEBODY.search(plain)) or any(
        content_words(h) and re.search(rf"(?<!\w){re.escape(h)}(?!\w)", plain) for h in handles)


def _plain(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().replace(chr(0x2019), "'").replace("\\", "")
    return " ".join(folded.split())


def _name(form: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(_plain(form))}(?![\w-])")


def credits_another_name(statement: str, *, rests_on: Iterable[str], speakers: Iterable[str]) -> bool:
    """A memory of one person's brought words names another person of the same episode, and not that one. ``rests_on``: whose words it
    quotes. ``speakers``: whom the episode's parts are from. Both as ``<platform>:<handle>``; a part she did not name has no such id, and
    a memory of it is not judged.

    Another person counts only by the id she gave (or u/handle), because a bare name can be a word of the text. So "Mia said" over
    Bob's words passes. A true memory that names only the other one, or shortens its own speaker's name beside them, is refused."""
    own = {s for s in rests_on if s.partition(":")[0] in PLATFORMS}
    everyone = own | {s for s in speakers if s.partition(":")[0] in PLATFORMS}
    forms = [(form, s) for s in everyone for form in (s, *([f"u/{s[7:]}"] if s.startswith("reddit:") else []))]
    plain, found = _plain(statement), set()
    # The longest first, and each taken out: "in_person:Mia" does not stand in "in_person:Mia Smith".
    for form, speaker in sorted(forms, key=lambda f: -len(f[0])):
        plain, times = _name(form).subn(" ", plain)
        if times:
            found.add(speaker)
    return bool(own and found) and not found & own and not any(_name(s.partition(":")[2]).search(plain) for s in own)


def puts_their_words_in_her_mouth(
    statement: str, *, voice: str, her_prompts: Sequence[str], parts: Sequence[str], reply_quotes: Sequence[str] = (),
    replies: Sequence[str] = (), speakers: Iterable[str] = (),
) -> bool:
    """``her_prompts`` and ``parts``: all of the episode's. ``reply_quotes`` / ``replies``: what the memory quotes of Orion's replies,
    and those replies whole. ``speakers``: whom the parts are from. ``voice``: the memory's, or QUESTION."""
    if not parts:
        return False
    hers = content_words("\n".join(her_prompts))
    words = content_words(statement)
    not_hers = words - hers
    if voice not in HER_VOICES:
        plain = _TOLD_HER.sub("", " ".join(statement.lower().split()))
        said = _SHE_SAID.search(plain) is not None
        if voice == "someone_said":
            # "Juniper told me that reddit:name says ..." is right. Without anybody else in it, the claim reads as hers.
            named = said and not _names_somebody(plain, speakers)
            said = named
        elif voice == QUESTION:
            named = said or _WHY_SHE_THINKS.search(plain) is not None
        else:
            named = said or re.search(r"\bjuniper\b", plain) is not None
        return (named and _borrowed(not_hers, parts, 2)) or (said and not _enough_of(words, hers))
    if _borrowed(not_hers, parts, 1 if len(words) <= SHORT_STATEMENT_WORDS else 2) or any(
            _borrowed(content_words(q) - hers, parts, 2) for q in reply_quotes):
        return True
    support = set(hers)
    if voice == "worked_out_together":
        if not words & hers:
            return True
        support |= content_words("\n".join(replies)) - set().union(*map(content_words, parts))
    return not _enough_of(words, support)


__all__ = ["HER_VOICES", "MIN_HERS", "QUESTION", "SHORT_STATEMENT_WORDS", "content_words", "credits_another_name", "puts_their_words_in_her_mouth"]
