"""Who a person is to the person model: a node id, a name, stated pronouns.

Every public function in ``orion.person_model`` takes a ``PersonRefV1`` (or a
node id). Nobody is special in code: the interlocutor is whoever
``config/person_model/people.yaml`` marks ``role: interlocutor``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml

from orion.schemas.person_model import PersonRefV1, PronounEvidenceV1

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PEOPLE_PATH = REPO_ROOT / "config" / "person_model" / "people.yaml"
DEFAULT_ANSWERS_PATH = REPO_ROOT / "config" / "person_model" / "stated_answers.example.yaml"


def local_first(example: Path) -> Path:
    """The gitignored ``<name>.local.<ext>`` beside a committed ``<name>.example.<ext>``
    when it exists, else the example (same pattern as the root ``.env``/``.env_example``).
    Real personal values live only in the local file; the example is redacted."""
    name = example.name
    if ".example." not in name:
        return example
    local = example.with_name(name.replace(".example.", ".local.", 1))
    return local if local.exists() else example


@dataclass(frozen=True)
class PronounForms:
    subject: str  # she / they / he
    object: str  # her / them / him
    possessive: str  # her / their / his
    reflexive: str  # herself / themselves / himself


# Grammar of the common stated sets. A stated set outside this table still
# renders by name (forms() returns None): no guessing at an unknown neopronoun.
_FORMS: Dict[str, PronounForms] = {
    "she/her": PronounForms("she", "her", "her", "herself"),
    "he/him": PronounForms("he", "him", "his", "himself"),
    "they/them": PronounForms("they", "them", "their", "themselves"),
}


def normalize_pronouns(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    parts = [p.strip().lower() for p in str(value).replace(" ", "").split("/") if p.strip()]
    return "/".join(parts[:2]) if parts else None


def pronoun_forms(person: PersonRefV1) -> Optional[PronounForms]:
    """Forms for a person's stated pronouns, or None (caller uses the name)."""
    return _FORMS.get(normalize_pronouns(person.pronouns) or "")


def possessive(person: PersonRefV1) -> str:
    """'her' / 'their' / ... for stated pronouns; "<Name>'s" when none are stated."""
    forms = pronoun_forms(person)
    return forms.possessive if forms else f"{person.display_name}'s"


def load_people(path: Path | str = DEFAULT_PEOPLE_PATH) -> List[PersonRefV1]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rows = data.get("people") or []
    people = [PersonRefV1.model_validate(row) for row in rows]
    ids = [p.node_id for p in people]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate node_id in {path}")
    for p in people:
        if p.pronouns and not p.pronouns_evidence:
            raise ValueError(f"{p.node_id}: pronouns are stated-only and need pronouns_evidence")
    for role in ("interlocutor", "self"):
        if sum(1 for p in people if p.role == role) > 1:
            raise ValueError(f"{path}: more than one {role}")
    kept = {p.node_id: p for p in people if p.merged_into is None}
    for p in people:
        if p.merged_into is not None and (p.merged_into not in kept or kept[p.merged_into].role != p.role
                                          or p.role in ("interlocutor", "self")):
            raise ValueError(f"{p.node_id}: merged_into must name a kept row of the same role")
    return people


def interlocutor(people: Iterable[PersonRefV1]) -> Optional[PersonRefV1]:
    for p in people:
        if p.role == "interlocutor":
            return p
    return None


# The self row's own side of a chat turn. The other side ("chat_prompt") and documents are somebody else's words.
OWN_WORDS_KIND = "chat_response"


def own_words_evidence(people: Iterable[PersonRefV1]) -> List[PronounEvidenceV1]:
    """The self row's dated records of choosing the pronouns the row states now, newest first.

    A record whose quote does not hold those pronouns is about an earlier choice, so it is left out. The
    match is on whole words in any case ("she/her" does not hold "he/him"). It cannot read a negation
    ("not they/them any more"): whoever adds a record to the file reads the quote."""
    return sorted(
        (ev for p in people if p.role == "self" and p.pronouns for ev in p.pronouns_evidence
         if ev.source_kind == OWN_WORDS_KIND and ev.source_ref.startswith(f"{OWN_WORDS_KIND}:")
         and ev.stated_on is not None
         and re.search(rf"(?<![\w/]){re.escape(p.pronouns)}(?!\w)", ev.quote, re.IGNORECASE)),
        key=lambda ev: ev.stated_on, reverse=True)


def chosen_pronouns_line(people: Iterable[PersonRefV1]) -> Optional[str]:
    """"I chose they/them for myself on 2026-11-05.", from the ``role: self`` row, or None.

    Only a dated record of the self row's own words supports "I chose": a document or the other
    person's message renders nothing (issues #4211, #4212). With several records, the newest is used."""
    people = list(people)
    evidence = own_words_evidence(people)
    if not evidence:
        return None
    pronouns = next(p.pronouns for p in people if p.role == "self" and p.pronouns)
    return f"I chose {pronouns} for myself on {evidence[0].stated_on.isoformat()}."


@lru_cache(maxsize=1)
def _read_own_line() -> str:
    """Raises when there is no line, so only a success is cached and the next turn tries again."""
    line = chosen_pronouns_line(load_people(DEFAULT_PEOPLE_PATH))
    if line is None:
        raise ValueError(f"no dated {OWN_WORDS_KIND} evidence of the stated pronouns on the self row")
    return line


def own_pronouns_line() -> Optional[str]:
    """``chosen_pronouns_line`` for the people file in this image, kept once it has been read.

    A missing or broken file never breaks a turn: the line is left out and every such turn logs an error.
    The two images that build the prompt check this at build time, so it should not happen live."""
    try:
        return _read_own_line()
    except Exception as exc:  # noqa: BLE001
        logger.error("own_pronouns_line_missing path=%s error=%s: %s", DEFAULT_PEOPLE_PATH, type(exc).__name__, exc)
        return None


_OWN_LINE_IN_PROMPT = re.compile(r"- (I chose \S+ for myself on \d{4}-\d{2}-\d{2}\.)")
# The headings that can follow WHO YOU ARE (orion/harness/prefix.py). Matched whole: a line of Orion's own
# origin page may also start with the word "RELATIONSHIPS".
_AFTER_IDENTITY = re.compile(r"RELATIONSHIP(?: \(who .*)?|DURABLE MEMORY / CONTINUITY|RESPONSE POLICY")


def own_pronouns_report(prompt: str, expected: Optional[str]) -> Dict[str, Optional[str]]:
    """Whether a compiled prompt holds ``expected``, the line code built (None when it built none).

    ``own_pronouns`` is "in_prompt", "missing", "no_identity_block", or "another_line": the block holds a
    sentence of that shape with other words. Orion's self-definition is model-written and sits in the same
    block, so a sentence of the right shape is not proof. ``own_pronouns_line`` is the line that was found.

    The governor stores both on its run record (``harness_turn_trace.run_artifact.lived_block``), because
    Hub's stored copy of the prompt is built by Hub and proves nothing about the governor's."""
    lines = (prompt or "").splitlines()
    if "WHO YOU ARE" not in lines:
        return {"own_pronouns": "no_identity_block", "own_pronouns_line": None}
    found: List[str] = []
    for line in lines[lines.index("WHO YOU ARE") + 1:]:
        if _AFTER_IDENTITY.fullmatch(line):
            break
        match = _OWN_LINE_IN_PROMPT.fullmatch(line)
        if match:
            found.append(match.group(1))
    if expected is not None and expected in found:
        return {"own_pronouns": "in_prompt", "own_pronouns_line": expected}
    if found:
        return {"own_pronouns": "another_line", "own_pronouns_line": found[-1]}
    return {"own_pronouns": "missing", "own_pronouns_line": None}


def by_node_id(people: Iterable[PersonRefV1]) -> Dict[str, PersonRefV1]:
    return {p.node_id: p for p in people}
