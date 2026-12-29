"""World-changing skills are never labelled read-only, in either skill classifier."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXEC_ROOT = ROOT / "services" / "orion-cortex-exec"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(EXEC_ROOT) not in sys.path:
    sys.path.append(str(EXEC_ROOT))

from app.actions_skill_registry import ActionsSkillRegistry  # noqa: E402
from orion.cognition.skills_manifest import load_skill_manifest  # noqa: E402


def test_world_changing_skills_are_not_labelled_read_only() -> None:
    by_id = {m.skill_id: m for m in load_skill_manifest()}
    compose = by_id["skills.docker.compose_service_bringup.v1"]
    assert (compose.read_only, compose.idempotent, compose.risk_class) == (False, False, "state_change")
    render = by_id["skills.imagination.render_scene.v1"]
    assert (render.read_only, render.idempotent, render.risk_class) == (False, False, "benign_actuation")


def test_shared_manifest_and_cortex_exec_registry_classify_every_skill_identically() -> None:
    """The two classifier copies must not drift (builder_prune was fixed in one only)."""
    verbs_dir = ROOT / "orion" / "cognition" / "verbs"
    fields = ("family", "read_only", "idempotent", "risk_class", "requires_confirmation", "requires_execute_opt_in")
    shared = {m.skill_id: tuple(getattr(m, f) for f in fields) for m in load_skill_manifest(verbs_dir=verbs_dir)}
    exec_side = {m.skill_id: tuple(getattr(m, f) for f in fields) for m in ActionsSkillRegistry(verbs_dir=verbs_dir).list()}
    assert shared == exec_side
