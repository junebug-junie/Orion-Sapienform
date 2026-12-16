import re
from pathlib import Path

import pytest

from orion.person_model import person as person_mod
from orion.person_model.person import (
    chosen_pronouns_line,
    interlocutor,
    load_people,
    own_pronouns_line,
    possessive,
    pronoun_forms,
)
from orion.schemas.person_model import PersonRefV1

ROOT = Path(__file__).resolve().parents[3]


def test_interlocutor_pronouns_come_from_config():
    people = load_people()
    me = interlocutor(people)
    assert me is not None and me.display_name == "Juniper"
    assert me.pronouns == "she/her"
    assert possessive(me) == "her"
    assert pronoun_forms(me).subject == "she"


def test_self_is_they_them():
    self_row = next(p for p in load_people() if p.role == "self")
    assert possessive(self_row) == "their"


def test_self_pronouns_cite_only_the_selfs_own_words():
    """Issue #4212: the row once cited a document Juniper wrote, two months before Orion chose."""
    self_row = next(p for p in load_people() if p.role == "self")
    assert self_row.pronouns_evidence
    for ev in self_row.pronouns_evidence:
        assert ev.source_kind == "chat_response", f"not Orion's own words: {ev.source_ref}"
        assert ev.source_ref.startswith("chat_response:")
        assert self_row.pronouns in ev.quote
        assert ev.stated_on is not None
    assert self_row.pronouns_evidence[0].source_ref == "chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120"


def test_own_pronouns_line_comes_from_the_real_file():
    own_pronouns_line.cache_clear()
    assert own_pronouns_line() == "I chose they/them for myself on 2026-11-06."


def _self_row(kind, ref, stated_on):
    return PersonRefV1(node_id="n1", display_name="X", role="self", pronouns="they/them", pronouns_evidence=[
        {"source_kind": kind, "source_ref": ref, "quote": "q", "stated_on": stated_on}])


def test_i_chose_line_from_a_dated_record_of_own_words():
    """The control for the refusals below: the same row with every part right does render."""
    row = _self_row("chat_response", "chat_response:c1", "2026-11-06")
    assert chosen_pronouns_line([row]) == "I chose they/them for myself on 2026-11-06."


@pytest.mark.parametrize("kind,ref,stated_on", [
    ("authored_profile", "AGENTS.md#orion-mission", "2026-11-06"),
    ("chat_prompt", "chat_prompt:c1", "2026-11-06"),
    ("chat_response", "chat_response:c1", None),
    # The label says own words, but the citation points at somebody else's.
    ("chat_response", "AGENTS.md#orion-mission", "2026-11-06"),
    ("chat_response", "chat_prompt:c1", "2026-11-06"),
    # The citation is right, but the label is not.
    ("chat_prompt", "chat_response:c1", "2026-11-06"),
])
def test_no_i_chose_line_without_a_dated_record_of_own_words(kind, ref, stated_on):
    assert chosen_pronouns_line([_self_row(kind, ref, stated_on)]) is None


def test_missing_people_file_leaves_the_line_out_and_logs(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(person_mod, "DEFAULT_PEOPLE_PATH", tmp_path / "gone.yaml")
    own_pronouns_line.cache_clear()
    try:
        assert own_pronouns_line() is None
        assert "own_pronouns_line_missing" in caplog.text
    finally:
        own_pronouns_line.cache_clear()


@pytest.mark.parametrize("service", ["orion-harness-governor", "orion-hub"])
def test_images_that_build_the_motor_prompt_carry_the_people_file(service):
    """The governor builds the prompt Orion runs on; Hub builds the same one for the motor_boot record.
    The governor image had no config/ folder, so the line would have been missing live."""
    dockerfile = (ROOT / "services" / service / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^WORKDIR /app$", dockerfile, re.MULTILINE)
    assert re.search(r"^COPY config/person_model/people\.yaml (/app|\.)/config/person_model/people\.yaml$",
                     dockerfile, re.MULTILINE)


def test_unstated_pronouns_render_the_name_not_a_guess():
    p = PersonRefV1(node_id="referent-x", display_name="Brenda")
    assert pronoun_forms(p) is None
    assert possessive(p) == "Brenda's"


def test_pronouns_without_evidence_are_refused(tmp_path):
    f = tmp_path / "people.yaml"
    f.write_text("people:\n  - node_id: n1\n    display_name: X\n    pronouns: he/him\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stated-only"):
        load_people(f)


def test_pronoun_evidence_quotes_exist_in_their_repo_sources():
    """Repo-resident sources are checked verbatim; chat sources are checked by the eval."""
    for p in load_people():
        for ev in p.pronouns_evidence:
            path, _, _ = ev.source_ref.partition("#")
            if ev.source_kind == "authored_profile":
                assert ev.quote in (ROOT / path).read_text(encoding="utf-8"), (p.node_id, ev.source_ref)
