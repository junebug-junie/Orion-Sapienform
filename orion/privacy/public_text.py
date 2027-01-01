"""Private names in text that is about to be public (GitHub comments, issues, pull requests, pushes).

The repo is public. Two sources say which names are private:

- the hashed list in the repo, ``config/privacy/personal_terms.sha256`` (names, the home place, contact details),
  matched in any case;
- the people Orion knows, from the ``person`` table (``MeshEdgeGuard.names``), matched only when written with a
  capital, so a person called Will does not hide the word "will". Juniper names people on camera cards all the
  time and nobody adds them to the hashed list by hand, so the list alone misses most of them.

A public handle on record ("reddit:Quillon", a ``person_link`` of kind ``handle``) is read as a handle and not as a name, also when it holds
the name Orion was told: it is the address that person made public. Only the whole handle, with its platform in front, and only on
a platform that anybody can read (``PUBLIC_PLATFORMS``). "Quillon" alone beside
it is still the name, a handle nobody has on record is not known to be one, and the hashed list is over all of it.

What this does not see: a private fact written in new words with no name in it. The mesh-edge guard
(``orion/memory/mesh_edge.py``) sees one copied from memory; nothing sees one that is reworded. A person whose
card label is not written as a name ("quillon", "Mail carrier") is not covered either.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Collection, Iterable, List

from orion.privacy.personal_terms import (DENYLIST_REL, LINE_WITHHELD, REPLACEMENT, _TOKEN, _ascii_fold, _h, line_hits,
                                          load_denylist, redact_terms)

# What a public copy shows in place of withheld words. It does not say why they are missing: a
# stranger must not learn that private memory or a private name stood there (Orion, PR #5354).
LEFT_OUT = "[not copied here]"
REPO_ROOT = Path(__file__).resolve().parents[2]
# "Quillon (neighbor)", "Quillon from next door", "Quillon's mom": the name is what comes before.
_LABEL_NOTE = re.compile(r"\s*(?:[(,]|\s[-–—]\s|['’]s\s+[a-z]|\s(?:from|at|with|the)\s).*$")
_WHOSE = re.compile(r"^(?:Juniper|Orion)['’]s\s+(?:[a-z]\w*\s+)*")   # "Juniper's friend Quillon"
# Words of a label that say nothing about whether it is a name: "Ana de Quillon", "Mia and Zoe", "Quillon #2".
_JOINERS = re.compile(r"(?:and|y|e|de|da|do|dos|du|di|del|della|der|den|la|le|van|von|bin|al|ter|#?\d+|[^\w]+)$")
# The public names of this project: the only people a public text may name (the query of the person table relies on this).
PUBLIC_NAMES = frozenset({"juniper", "orion"})
# A card's "The Mailman", "Dr Quillon" or "Person 3" must not hide every "The", "Dr" and "Person".
_NOT_NAMES = PUBLIC_NAMES | frozenset({"person", "visitor", "stranger", "guest", "neighbor", "unknown", "kid", "child",
                        "boy", "girl", "man", "woman", "worker", "the",
                        "mrs", "mr", "ms", "dr", "st", "de", "la", "le", "it", "my", "mom", "dad"})
# The doors where a handle is public by itself. One that is not here keeps a name in its handles held back, which is the safe side.
PUBLIC_PLATFORMS = frozenset({"reddit", "github", "bluesky", "mastodon", "twitter", "x", "youtube", "hackernews"})
# <platform>:<handle> in running text; the marks after it may be the sentence's.
_HANDLE = re.compile(r"(?<![\w:/.@-])[a-z][a-z0-9_]{0,31}:[^\s\\'\"]{1,200}")
_HANDLE_MARK = "handle:"    # before the hash of a handle, in the same set as the names. A name's hash never has it
_JSON_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|([nrt]))")


def load_terms(root: Path | None = None) -> tuple[set[str], list[tuple[str, str]]]:
    """(hashes, allow) of the repo's list. Raises when it is missing or empty: a check with no list checks nothing."""
    hashes, allow = load_denylist((root or REPO_ROOT) / DENYLIST_REL)
    if not hashes:
        raise ValueError("the personal-terms list is empty")
    return hashes, allow


def load_hashes(root: Path | None = None) -> set[str]:
    return load_terms(root)[0]


def name_hashes(display_names: Iterable[str]) -> frozenset[str]:
    """Hashes of the words of each personal name, cut into words the way the matcher cuts text. Only a label whose
    every word starts with a capital, joining words aside, is a name: "Mail carrier" or "UPS delivery" is a
    description."""
    out: set[str] = set()
    for label in display_names:
        name = _ascii_fold(_LABEL_NOTE.sub("", _WHOSE.sub("", str(label or "").strip())))
        words = [w for w in name.split() if not _JOINERS.match(w)]
        if words and all(w[0].isupper() for w in words):
            out |= {_h(t.lower()) for t in _TOKEN.findall(name)
                    if len(t) > 1 and t[0].isupper() and t.lower() not in _NOT_NAMES}
    return frozenset(out)


def public_handles(handles: Iterable[str]) -> List[str]:
    """The ones that may stand in public text: a name on a platform that anybody can read. A phone, mail or chat address is a contact detail,
    also when it was filed as a handle, and so is anything with an @."""
    return [h for h in (str(x or "").strip() for x in handles) if "@" not in h and h.partition(":")[0] in PUBLIC_PLATFORMS and h.partition(":")[2]]


def handle_marks(handles: Iterable[str]) -> frozenset[str]:
    """What to put beside ``name_hashes`` so that these handles are read as handles. Capitals do not matter."""
    return frozenset(_HANDLE_MARK + _h(_ascii_fold(h).lower()) for h in public_handles(handles))


def _without_handles(folded: str, people: Collection[str]) -> str:
    """The line with every handle on record blanked out, each letter in its place."""
    def blank(m: re.Match[str]) -> str:
        whole = m.group(0)
        for end in range(len(whole), whole.index(":") + 1, -1):
            if _HANDLE_MARK + _h(whole[:end].lower()) in people:
                return " " * end + whole[end:]
            if whole[end - 1].isalnum():    # only marks may be cut off: "reddit:Quillon2" is not "reddit:Quillon"
                break
        return whole

    return _HANDLE.sub(blank, folded)


def wholly_known(label: str, people: Collection[str]) -> bool:
    """Would a public text that uses any word of this label be held? ``people``: name_hashes of the person table. False for
    "Quillon (Zelda)" or "Quillon's sister Zelda", where the check knows only the first name, and for a name in small letters."""
    words = [t for t in _TOKEN.findall(_ascii_fold(str(label or ""))) if len(t) > 1 and not _JOINERS.match(t) and t.lower() not in _NOT_NAMES]
    return bool(words) and all(_is_person(t, people) for t in words)


def unescaped(text: str) -> str:
    """``text`` with JSON escapes (line ends, tabs, accented letters) undone, so a name in a JSON body is a whole
    word. Used to look, never to post. An escaped line end becomes a space: line numbers stay those of the file."""
    return _JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)) if m.group(1) else " ", text)


def _is_person(token: str, people: Collection[str], any_case: bool = False) -> bool:
    return (any_case or token[0].isupper()) and _h(token.lower()) in people


def holds_name(line: str, hashes: set[str], people: Collection[str] = (), *, any_case: bool = False) -> bool:
    """any_case: people count without a capital too, for branch and file names, which are written in lower case and hold no handle."""
    if line_hits(line, hashes):
        return True
    if not people:
        return False
    folded = _ascii_fold(line)
    return any(_is_person(t, people, any_case) for t in _TOKEN.findall(folded if any_case else _without_handles(folded, people)))


def leave_names_out(text: str, hashes: set[str], people: Collection[str] = ()) -> tuple[str, int]:
    """(text with every private name replaced by ``LEFT_OUT``, how many lines held one)."""
    out, held = [], 0
    for line in text.split("\n"):
        if holds_name(line, hashes, people):
            held += 1
            folded = _ascii_fold(line)
            seen = _without_handles(folded, people)     # the same length: a word that is blank here is part of a handle
            line = redact_terms(_TOKEN.sub(lambda m: REPLACEMENT if seen[m.start():m.end()] == m.group(0) and _is_person(m.group(0), people)
                                           else m.group(0), folded), hashes)
            for mark in (LINE_WITHHELD, REPLACEMENT):
                line = line.replace(mark, LEFT_OUT)
        out.append(line)
    return "\n".join(out), held


def lines_with_names(text: str, hashes: set[str], people: Collection[str] = ()) -> List[int]:
    return [n for n, line in enumerate(text.split("\n"), 1) if holds_name(line, hashes, people)]


__all__ = ["LEFT_OUT", "PUBLIC_NAMES", "handle_marks", "holds_name", "leave_names_out", "lines_with_names", "load_hashes", "load_terms", "name_hashes", "public_handles",
           "unescaped", "wholly_known"]
