"""Body skills: the read stays a read, the move is an opt-in actuation in its own family
(body car Phase 6 spec 6.2 "Manifest marker", acceptance check 6).

Both registries (orion/cognition/skills_manifest.py for the daily selector and self-experiments,
services/orion-cortex-exec/app/actions_skill_registry.py for the capability bridge) read ONE marker
module. This test pins that they agree for every skills.*.yaml verb.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from orion.cognition import skill_markers, skills_manifest

REPO = Path(__file__).resolve().parents[3]
VERBS_DIR = REPO / "orion" / "cognition" / "verbs"
INSPECT = "skills.body.inspect.v1"
TRAVERSE = "skills.body.traverse.v1"
ROAM = "skills.body.roam.v1"
PLACE = "skills.body.place.v1"


def _exec_registry_module():
    path = REPO / "services" / "orion-cortex-exec" / "app" / "actions_skill_registry.py"
    name = "phase6_actions_skill_registry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module  # pydantic resolves the model's string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _manifest():
    return {e.skill_id: e for e in skills_manifest.load_skill_manifest(verbs_dir=VERBS_DIR)}


def _exec_entries():
    reg = _exec_registry_module().ActionsSkillRegistry(verbs_dir=VERBS_DIR)
    return {e.skill_id: e for e in reg.list()}


def test_the_marker_is_not_a_substring_of_the_read():
    assert skill_markers.BODY_MOVE_SKILL_MARKER in TRAVERSE
    assert skill_markers.BODY_MOVE_SKILL_MARKER not in INSPECT
    assert skill_markers.BODY_MOVE_SKILL_MARKER in skill_markers.ACTUATING_SKILL_MARKERS


def test_inspect_is_read_only_and_idempotent():
    entry = _manifest()[INSPECT]
    assert (entry.risk_class, entry.read_only, entry.idempotent) == ("read_only", True, True)
    assert entry.family == "physical_body" and entry.requires_execute_opt_in is False


def test_traverse_is_an_opt_in_actuation_in_its_own_family():
    entry = _manifest()[TRAVERSE]
    assert (entry.risk_class, entry.read_only, entry.idempotent) == ("benign_actuation", False, False)
    assert entry.family == "physical_body_move" and entry.requires_execute_opt_in is True


def test_roam_is_an_opt_in_actuation_in_its_own_family_in_both_registries():
    assert skill_markers.BODY_ROAM_SKILL_MARKER in ROAM
    assert skill_markers.BODY_ROAM_SKILL_MARKER not in INSPECT and skill_markers.BODY_ROAM_SKILL_MARKER not in TRAVERSE
    assert skill_markers.BODY_ROAM_SKILL_MARKER in skill_markers.ACTUATING_SKILL_MARKERS
    entry = _manifest()[ROAM]
    assert (entry.risk_class, entry.read_only, entry.idempotent) == ("benign_actuation", False, False)
    assert entry.family == "physical_body_roam" and entry.requires_execute_opt_in is True
    reg = _exec_registry_module().ActionsSkillRegistry(verbs_dir=VERBS_DIR)
    assert [e.skill_id for e in reg.by_family("physical_body_roam")] == [ROAM]
    roam = _exec_entries()[ROAM]
    assert (roam.risk_class, roam.observational, roam.requires_execute_opt_in) == ("benign_actuation", False, True)


def test_forgetting_a_place_is_a_state_change_in_its_own_family_in_both_registries():
    for entry in (_manifest()[PLACE], _exec_entries()[PLACE]):
        assert (entry.risk_class, entry.read_only, entry.idempotent, entry.family) == ("state_change", False, False, "physical_body_place")


def test_the_capability_bridge_family_physical_body_can_only_resolve_to_the_read():
    reg = _exec_registry_module().ActionsSkillRegistry(verbs_dir=VERBS_DIR)
    assert [e.skill_id for e in reg.by_family("physical_body")] == [INSPECT]
    assert [e.skill_id for e in reg.by_family("physical_body_move")] == [TRAVERSE]
    move = _exec_entries()[TRAVERSE]
    assert (move.risk_class, move.observational, move.idempotent) == ("benign_actuation", False, False)
    assert move.requires_execute_opt_in is True


def test_a_pursuit_is_a_state_change_in_its_own_family():
    entry = _manifest()["skills.pursuit.v1"]
    assert (entry.risk_class, entry.read_only, entry.idempotent, entry.family) == ("state_change", False, False, "pursuit")


def test_both_registries_agree_on_class_family_and_opt_in_for_every_skill():
    manifest, exec_entries = _manifest(), _exec_entries()
    assert set(manifest) == set(exec_entries) and TRAVERSE in manifest and len(manifest) > 10
    for skill_id, m in manifest.items():
        e = exec_entries[skill_id]
        assert (m.risk_class, m.family, m.idempotent, m.read_only, m.requires_execute_opt_in) == (
            e.risk_class, e.family, e.idempotent, e.observational, e.requires_execute_opt_in), skill_id
