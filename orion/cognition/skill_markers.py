"""Skill risk markers: ONE copy, read by both skill registries.

``orion/cognition/skills_manifest.py`` (orion-actions daily selector,
orion-self-experiments) and
``services/orion-cortex-exec/app/actions_skill_registry.py`` (the capability
bridge) both classify a ``skills.*`` verb by substring match on these tuples.
Until 2026-12-09 each file carried its own copy, so a skill added to one list
could be missed in the other. Both files import from here now (body car
Phase 6 spec 6.2 "Manifest marker"). A new marker goes in exactly one place.
``orion/cognition/tests/test_body_skill_classification.py`` pins that the two
registries give the same class and family for every ``skills.*.yaml`` verb.

History of the lists:

2026-08-13, HOST_MUTATING: before this, each of ``_family_for_skill``,
``_risk_for_skill`` and the ``requires_execute_opt_in`` expression carried its
own hand-written substring check. builder_prune was added to none of them and
advertised itself as read_only + idempotent + observational with
requires_confirmation=False: the one skill in this repo that deletes host
data. That was found and patched three separate times on 2026-08-12.

2026-10-01, STATE_CHANGING and ACTUATING: skills that change the world but are
not host-mutating fell through to the ``read_only`` default, so the daily
selector could offer them as "read-only skill probes" (daily pulse picked
compose_service_bringup as one on 2026-08-30).
"""

from __future__ import annotations

HOST_MUTATING_SKILL_MARKERS = (
    "docker_prune_stopped_containers",
    "builder_prune",
    "image_prune",
    "up_all_services",
    "refresh_service_envs",
)

# STATE_CHANGING: changes host/runtime state. compose_service_bringup runs
# `docker compose build` + `up -d`. Deliberately NOT in
# HOST_MUTATING_SKILL_MARKERS: that would also move its family to
# runtime_housekeeping and change which skill cortex-exec's capability bridge
# resolves for the system_inspection family (assess_runtime_state). The real
# runtime gate stays SKILLS_ALLOW_DOCKER_COMPOSE_BRINGUP in cortex-exec.
# skills.mesh.rest.v1 writes the record that holds alarms for a resting host.
MESH_REST_SKILL_MARKER = "skills.mesh.rest."
# skills.exploration.commission_look.v1 puts a look on Prime's agenda (issue #5158). Only a thought of Prime may use it.
COMMISSION_LOOK_SKILL_MARKER = "skills.exploration.commission_look"
# skills.exploration.commission_work.v1 starts an investigation or a review for Prime (issue #5159, step 7b). The same rule.
COMMISSION_WORK_SKILL_MARKER = "skills.exploration.commission_work"
# skills.integration.measure.v1 starts about a CPU-hour of work (issue #3296): it must never be offered as a read-only probe.
INTEGRATION_MEASURE_SKILL_MARKER = "skills.integration.measure"
# skills.perception.prime_look.v1 spends a model call and leaves an experience. Only a thought of Prime may use it.
PRIME_LOOK_SKILL_MARKER = "skills.perception.prime_look"
# skills.pursuit.v1 stores a choice of Orion's about a pursuit (spec 2026-12-25-orion-pursuit-design.md). Only a running turn or Juniper's button.
PURSUIT_SKILL_MARKER = "skills.pursuit"
# skills.body.place.v1 deletes what is stored about a place of Orion's car (spec 2026-12-29-body-house-map-design.md, part 8).
# No undo. Only Orion's own running turn.
BODY_PLACE_SKILL_MARKER = "skills.body.place"
STATE_CHANGING_SKILL_MARKERS = (
    "compose_service_bringup",
    MESH_REST_SKILL_MARKER,
    COMMISSION_LOOK_SKILL_MARKER,
    PRIME_LOOK_SKILL_MARKER,
    COMMISSION_WORK_SKILL_MARKER,
    INTEGRATION_MEASURE_SKILL_MARKER,
    PURSUIT_SKILL_MARKER,
    BODY_PLACE_SKILL_MARKER,
)

# Body car Phase 6: the one skill that moves Orion's car
# (skills.body.traverse.v1). The literal is not a substring of
# skills.body.inspect.v1, so the read stays read-only. An unlisted skill
# defaults to read_only, and the daily selector offers read-only skills as
# probes: without this marker the move would be offered as a probe.
BODY_MOVE_SKILL_MARKER = "skills.body.traverse"
# Free roam (spec 2026-12-25): skills.body.roam.v1 starts, stops or re-aims a roam of the car. Like the
# single move it turns real wheels, so it is never offered as a read-only probe. Not a substring of the read.
BODY_ROAM_SKILL_MARKER = "skills.body.roam"

# ACTUATING: acts outward without mutating the host. render_scene spends GPU
# watts on circe and persists a new image through orion-thought's chain; it is
# not an observation, so it is neither read-only nor idempotent. The body move
# turns real wheels.
ACTUATING_SKILL_MARKERS = (
    "notify",
    "render_scene",
    BODY_MOVE_SKILL_MARKER,
    BODY_ROAM_SKILL_MARKER,
)


def is_body_move_skill(skill_id: str) -> bool:
    """True for a verb that drives the car: the single move and the roam. Used for the opt-in flag."""

    sid = str(skill_id or "").lower()
    return BODY_MOVE_SKILL_MARKER in sid or BODY_ROAM_SKILL_MARKER in sid
