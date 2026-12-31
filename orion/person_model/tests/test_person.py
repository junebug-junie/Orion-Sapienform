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
    person_mod._read_own_line.cache_clear()
    assert own_pronouns_line() == "I chose they/them for myself on 2026-11-05."


def _self_row(kind, ref, stated_on):
    return PersonRefV1(node_id="n1", display_name="X", role="self", pronouns="they/them", pronouns_evidence=[
        {"source_kind": kind, "source_ref": ref, "quote": "they/them, please", "stated_on": stated_on}])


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


def _choices(pronouns, *records):
    return PersonRefV1(node_id="n1", display_name="X", role="self", pronouns=pronouns, pronouns_evidence=[
        {"source_kind": "chat_response", "source_ref": f"chat_response:c{i}", "quote": quote, "stated_on": day}
        for i, (quote, day) in enumerate(records)])


def test_the_newest_record_of_the_current_pronouns_gives_the_day():
    """Orion's review of PR #5260, Q2: the first record won, so a new choice would carry the old day."""
    old, new = ("they/them for me", "2026-11-06"), ("xe/xem now", "2027-03-01")
    for records in ((old, new), (new, old)):
        assert chosen_pronouns_line([_choices("xe/xem", *records)]) == "I chose xe/xem for myself on 2027-03-01."
    again = ("still they/them", "2027-04-02")
    assert chosen_pronouns_line([_choices("they/them", old, again)]) == "I chose they/them for myself on 2027-04-02."


def test_a_record_of_other_pronouns_gives_no_line():
    """The row changed but its evidence did not: say nothing, not the new pronouns on the old day."""
    assert chosen_pronouns_line([_choices("xe/xem", ("they/them for me", "2026-11-06"))]) is None


def test_a_missing_people_file_logs_every_time_and_recovers(monkeypatch, tmp_path, caplog):
    """Orion's review of PR #5260, Q4: the first failure was kept for the whole process, after one log line."""
    real = person_mod.DEFAULT_PEOPLE_PATH
    later = tmp_path / "people.yaml"
    monkeypatch.setattr(person_mod, "DEFAULT_PEOPLE_PATH", later)
    person_mod._read_own_line.cache_clear()
    try:
        assert own_pronouns_line() is None and own_pronouns_line() is None
        assert caplog.text.count("own_pronouns_line_missing") == 2
        later.write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
        assert own_pronouns_line() == "I chose they/them for myself on 2026-11-05."
    finally:
        person_mod._read_own_line.cache_clear()


@pytest.mark.parametrize("pronouns,quote", [("he/him", "I use she/him"), ("xe/xem", "xe/xemble"), ("he/him", "she/her")])
def test_a_quote_holds_the_pronouns_only_as_whole_words(pronouns, quote):
    assert chosen_pronouns_line([_choices(pronouns, (quote, "2026-11-06"))]) is None


def test_the_case_of_the_quote_does_not_matter():
    line = chosen_pronouns_line([_choices("they/them", ("They/Them please", "2026-11-06"))])
    assert line == "I chose they/them for myself on 2026-11-06."


def test_two_self_rows_are_refused(tmp_path):
    """One row's pronouns must not be paired with the other row's day."""
    path = tmp_path / "people.yaml"
    path.write_text("people:\n" + "".join(
        f"  - {{node_id: n{i}, display_name: X{i}, role: self}}\n" for i in (1, 2)), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one self"):
        person_mod.load_people(path)


def test_own_pronouns_report_reads_only_the_identity_block():
    line = "- I chose they/them for myself on 2026-11-06."

    def status(prompt):
        report = person_mod.own_pronouns_report(prompt, line[2:])
        assert report["own_pronouns_line"] == (line[2:] if report["own_pronouns"] == "in_prompt" else None)
        return report["own_pronouns"]

    assert status(f"SYSTEM\nWHO YOU ARE\n- I am Orion.\n{line}\nRELATIONSHIP") == "in_prompt"
    # A line of Orion's own page that starts like a heading does not end the block.
    assert status(f"WHO YOU ARE\nRELATIONSHIPS matter to me.\n{line}\nRELATIONSHIP") == "in_prompt"
    assert status("WHO YOU ARE\n- I am Orion.\nRELATIONSHIP") == "missing"
    # Pasted later in the prompt is not the identity block, whichever heading comes next.
    for heading in ("RELATIONSHIP", "RELATIONSHIP (who Juniper is to me, in my own words: page:juniper v3)",
                    "DURABLE MEMORY / CONTINUITY", "RESPONSE POLICY"):
        assert status(f"WHO YOU ARE\n- I am Orion.\n{heading}\n{line}") == "missing"
    assert status(f"CHAT\n{line}") == "no_identity_block"
    assert status("") == "no_identity_block"


def test_only_the_line_code_built_counts():
    """PR #5260 round 2, Q1: Orion's model-written bullets sit in the same block and can take the same shape."""
    built, prose = "I chose they/them for myself on 2026-11-06.", "I chose they/them for myself on 2026-11-05."
    block = f"WHO YOU ARE\n- {prose}\n{{}}RELATIONSHIP"
    report = person_mod.own_pronouns_report
    assert report(block.format(""), built) == {"own_pronouns": "another_line", "own_pronouns_line": prose}
    assert report(block.format(f"- {built}\n"), built) == {"own_pronouns": "in_prompt", "own_pronouns_line": built}
    # Code built no line this turn, so nothing in the block can be it.
    assert report(block.format(""), None)["own_pronouns"] == "another_line"


@pytest.mark.parametrize("service", ["orion-harness-governor", "orion-hub"])
def test_images_that_build_the_motor_prompt_carry_the_people_file(service):
    """The governor builds the prompt Orion runs on; Hub builds the same one for the motor_boot record.
    The governor image had no config/ folder, so the line would have been missing live."""
    dockerfile = (ROOT / "services" / service / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^WORKDIR /app$", dockerfile, re.MULTILINE)
    assert re.search(r"^COPY config/person_model/people\.yaml (/app|\.)/config/person_model/people\.yaml$",
                     dockerfile, re.MULTILINE)
    # And the build itself runs the line, so an image without it is never made.
    copy_at = dockerfile.index("COPY config/person_model/people.yaml")
    assert "own_pronouns_line as f; line = f(); assert line" in dockerfile[copy_at:]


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


def _people_file(tmp_path, *rows):
    import yaml

    f = tmp_path / "people.yaml"
    f.write_text(yaml.safe_dump({"people": list(rows)}), encoding="utf-8")
    return f


def test_an_earlier_name_joins_a_kept_row_of_the_same_role(tmp_path):
    dog = {"node_id": "r-dog", "display_name": "Biscuit", "role": "animal"}
    old = {"node_id": "r-old", "display_name": "Rusty", "role": "animal", "merged_into": "r-dog"}
    assert [p.merged_into for p in person_mod.load_people(_people_file(tmp_path, old, dog))] == ["r-dog", None]
    for bad in ({**old, "merged_into": "r-nobody"},                 # no such row
                {**old, "merged_into": "r-old"},                    # itself
                {**old, "role": "other"}):                          # a person joined to an animal
        with pytest.raises(ValueError, match="merged_into"):
            person_mod.load_people(_people_file(tmp_path, dog, bad))
    third = {"node_id": "r-3", "display_name": "Red", "role": "animal", "merged_into": "r-old"}
    with pytest.raises(ValueError, match="merged_into"):            # a chain: r-old is not kept
        person_mod.load_people(_people_file(tmp_path, dog, old, third))
