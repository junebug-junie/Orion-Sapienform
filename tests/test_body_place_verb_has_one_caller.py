"""WHO MAY NAME THE VERB THAT FORGETS A PLACE. Pinned like tests/test_body_roam_verb_has_one_caller.py.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8. The one path:

  Orion's turn -> `dig body place` -> Hub POST /api/body/place (checks the turn runs now) -> the Cortex verb.

A second caller is a second way to delete Orion's memory of a place, with no undo. A new file that names the verb needs
its own review: add it here with what it does.
"""

from __future__ import annotations

from tests.test_body_roam_verb_has_one_caller import ROOT, _files_naming

VERB = "skills.body.place"
HUB_ROUTE = "services/orion-hub/scripts/body_roam_routes.py"
VERB_YAML = "orion/cognition/verbs/skills.body.place.v1.yaml"
VERB_FILES = {
    "orion/cognition/skill_markers.py": "classifies it: it changes state, never a read-only probe",
    VERB_YAML: "the verb's own definition",
    "orion/embodiment/body_place_verb.py": "the verb's logic",
    "orion/schemas/physical_body_roam.py": "the request schema's docstring names its producer verb",
    "orion/bus/channels.yaml": "the channel catalog names its producer verb",
    "orion/dig/README.md": "doc row for body place",
    "services/orion-cortex-exec/app/verb_adapters.py": "the adapter that runs the verb",
    HUB_ROUTE: "THE CALLER: sends the verb for a turn running now",
    "services/orion-hub/README.md": "doc section for POST /api/body/place",
}
# The planner answers the verb; its docs may name it.
MAY_NAME = {"services/orion-body-roam/README.md"}


def test_only_the_pinned_files_name_the_verb():
    found = _files_naming(VERB)
    extra, gone = found - set(VERB_FILES) - MAY_NAME, set(VERB_FILES) - found
    assert not extra, f"{sorted(extra)} now name {VERB}. Only {HUB_ROUTE} may send it: review the new file, then pin it"
    assert not gone, f"{sorted(gone)} no longer name {VERB}: drop them from the pin"


def test_the_verb_names_its_one_caller():
    text = (ROOT / VERB_YAML).read_text(encoding="utf-8")
    assert "dig body place" in text and "No other" in text and "/api/body/place" in text
