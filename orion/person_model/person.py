"""Who a person is to the person model: a node id, a name, stated pronouns.

Every public function in ``orion.person_model`` takes a ``PersonRefV1`` (or a
node id). Nobody is special in code: the interlocutor is whoever
``config/person_model/people.yaml`` marks ``role: interlocutor``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml

from orion.schemas.person_model import PersonRefV1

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
    if sum(1 for p in people if p.role == "interlocutor") > 1:
        raise ValueError(f"{path}: more than one interlocutor")
    return people


def interlocutor(people: Iterable[PersonRefV1]) -> Optional[PersonRefV1]:
    for p in people:
        if p.role == "interlocutor":
            return p
    return None


# The self row's own side of a chat turn. The other side ("chat_prompt") and documents are somebody else's words.
OWN_WORDS_KIND = "chat_response"


def chosen_pronouns_line(people: Iterable[PersonRefV1]) -> Optional[str]:
    """"I chose they/them for myself on 2026-11-06.", from the ``role: self`` row, or None.

    Only a dated record of the self row's own words supports "I chose": a document or the other
    person's message renders nothing (issues #4211, #4212)."""
    for p in people:
        if p.role != "self" or not p.pronouns:
            continue
        for ev in p.pronouns_evidence:
            own_words = ev.source_kind == OWN_WORDS_KIND and ev.source_ref.startswith(f"{OWN_WORDS_KIND}:")
            if own_words and ev.stated_on is not None:
                return f"I chose {p.pronouns} for myself on {ev.stated_on.isoformat()}."
    return None


@lru_cache(maxsize=1)
def own_pronouns_line() -> Optional[str]:
    """``chosen_pronouns_line`` for the people file in this image, read once per process.

    A missing or broken file never breaks a turn: the line is left out and an error is logged."""
    try:
        line = chosen_pronouns_line(load_people(DEFAULT_PEOPLE_PATH))
    except Exception as exc:  # noqa: BLE001
        logger.error("own_pronouns_line_missing path=%s error=%s: %s", DEFAULT_PEOPLE_PATH, type(exc).__name__, exc)
        return None
    if line is None:
        logger.error("own_pronouns_line_missing path=%s error=no dated %s evidence on the self row",
                     DEFAULT_PEOPLE_PATH, OWN_WORDS_KIND)
    return line


def by_node_id(people: Iterable[PersonRefV1]) -> Dict[str, PersonRefV1]:
    return {p.node_id: p for p in people}
