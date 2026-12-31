"""WHO MAY NAME THE BODY ROAM VERB. This test pins the list, and fails the day a new file joins it.

Free roam spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md.

The one path from Orion to the verb:

  Orion's turn (a chat turn with Juniper, or their own run) -> `dig body roam` (orion/dig/body_roam.py)
  -> Hub POST /api/body/roam (services/orion-hub/scripts/body_roam_routes.py; checks the turn id against
  orion/hub/live_turns.py) -> Cortex request for the verb with utterance_origin and skill_args.

A second caller is a second way to start the car roaming, so the set of files that name the verb is
pinned here, in the manner of tests/test_body_move_verb_has_one_caller.py. A new file that names it
needs its own review: add it to the pin with what it does.

The request channel is not pinned to one publisher. By contract it has three: this verb (chooser
orion), the Hub panel (chooser juniper) and the planner (steer only). orion/bus/channels.yaml and the
schema's chooser/source_controller rule hold that line.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("orion", "services", "config", "scripts")
SUFFIXES = {".py", ".js", ".html", ".j2", ".jinja", ".yaml", ".yml", ".json", ".sh", ".md", ".txt"}
SKIP_PARTS = {"tests", "evals", "node_modules", "__pycache__", "graphify-out", ".venv", "fixtures"}

VERB = "skills.body.roam"
VERB_YAML = "orion/cognition/verbs/skills.body.roam.v1.yaml"
# THE ONE FILE ALLOWED TO SEND THE VERB. It may be absent: the Hub route is built in its own change.
HUB_ROUTE = "services/orion-hub/scripts/body_roam_routes.py"

# Every non-test file that may name the verb. Only HUB_ROUTE calls it.
VERB_FILES = {
    "orion/cognition/skill_markers.py":                 "classifies it: an opt-in actuation, never a read-only probe",
    VERB_YAML:                                          "the verb's own definition",
    "orion/embodiment/body_roam_verb.py":               "the verb's logic",
    "orion/schemas/physical_body_roam.py":              "the request schema's docstring names its producer verb",
    "orion/bus/channels.yaml":                          "the channel catalog names its producer verb",
    "orion/dig/body_roam.py":                           "THE CALLER, turn side: docstring only, it posts to the Hub",
    "orion/dig/README.md":                              "doc row for body roam",
    "services/orion-cortex-exec/app/verb_adapters.py":  "the adapter that runs the verb once something calls it",
    HUB_ROUTE:                                          "THE CALLER, Hub side: sends the verb for a turn running now",
    "services/orion-hub/README.md":                     "doc section for POST /api/body/roam",
    "config/integration/organs.yaml":                   "the unproven_acts reason for actor body.roam names the verb",
    "services/orion-body-roam/README.md":               "doc: the planner never starts a roam, the verb does",
}
# Pinned ahead of time: these belong to the Hub change (PR #5939). They may be absent only while the route file is:
# once it exists, both must name the verb.
MAY_BE_ABSENT = {HUB_ROUTE, "services/orion-hub/README.md"}


def _files_naming(word: str) -> set[str]:
    found = set()
    for top in SCAN_DIRS:
        for path in (ROOT / top).rglob("*"):
            if path.suffix not in SUFFIXES or not path.is_file() or SKIP_PARTS & set(path.parts):
                continue
            if path.name.startswith("test_") or path.stat().st_size > 2_000_000 and path.suffix != ".json":
                continue
            try:
                if word in path.read_text(encoding="utf-8", errors="ignore"):
                    found.add(path.relative_to(ROOT).as_posix())
            except OSError:
                continue
    return found


def test_no_new_file_names_the_roam_verb():
    extra = _files_naming(VERB) - set(VERB_FILES)
    assert not extra, (
        f"{sorted(extra)} now name {VERB}. If this is a second caller, it is a second way for the car to start "
        f"roaming: give it its own review (origin, live-turn check), then add it to this pin. Only {HUB_ROUTE} "
        "may send the verb.")


def test_only_the_hub_route_is_pinned_as_the_sender():
    senders = [path for path, what in VERB_FILES.items() if "sends the verb" in what]
    assert senders == [HUB_ROUTE]


def test_the_verb_itself_names_its_one_caller():
    """The verb is in the catalog every planner reads. Its description names the one lane that passes the
    words, so a planner in another lane is not told it can start a roam."""
    text = (ROOT / VERB_YAML).read_text(encoding="utf-8")
    assert "dig body roam" in text and "No other" in text and "/api/body/roam" in text


def test_the_pins_name_only_files_that_exist_and_still_match():
    allowed = set() if (ROOT / HUB_ROUTE).is_file() else MAY_BE_ABSENT
    gone = set(VERB_FILES) - _files_naming(VERB) - allowed
    assert not gone, f"{sorted(gone)} no longer name {VERB}: drop them from the pin so it stays exact"
