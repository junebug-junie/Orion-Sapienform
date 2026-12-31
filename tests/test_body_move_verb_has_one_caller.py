"""ONE CALLER REACHES THE BODY MOVE VERB: `dig body move` through the Hub. This test pins that, and fails
the day a second path appears.

Body car Phase 6 built skills.body.traverse.v1 (orion-cortex-exec) and the request channel
orion:physical_body:action_request. Issue #4932 built the one caller (spec
docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md):

  Orion's chat turn -> `dig body move` (orion/dig/body_move.py) -> Hub POST /api/body/move
  (services/orion-hub/scripts/body_move_routes.py; checks the turn id against orion/hub/live_turns.py)
  -> Cortex request for the verb with utterance_origin="juniper" and skill_args.

Orion's review of PR #4941 (question 2): a path that nothing calls gets cited as a capability, and a second
caller is a second way to move the car. So the set of files that name the verb or the request channel is
pinned here. A new file that names either needs its own review: add it to the pin with what it does.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("orion", "services", "config", "scripts")
SUFFIXES = {".py", ".js", ".html", ".j2", ".jinja", ".yaml", ".yml", ".json", ".sh", ".md", ".txt"}
SKIP_PARTS = {"tests", "evals", "node_modules", "__pycache__", "graphify-out", ".venv", "fixtures"}

VERB = "skills.body.traverse"
CHANNEL = "orion:physical_body:action_request"

# Every non-test file that may name the verb. None of them calls it from a turn.
VERB_FILES = {
    "orion/cognition/skill_markers.py":                    "classifies it: never scheduled, never autonomous",
    "orion/cognition/verbs/skills.body.traverse.v1.yaml":  "the verb's own definition",
    "orion/embodiment/body_inspect.py":                    "guidance text only",
    "orion/embodiment/body_traverse.py":                   "the verb's logic",
    "orion/bus/channels.yaml":                             "the channel catalog names its producer verb",
    "orion/dig/body_move.py":                              "THE CALLER, turn side: docstring only, it posts to the Hub",
    "orion/dig/README.md":                                 "doc row for body move",
    "services/orion-hub/scripts/body_move_routes.py":      "THE CALLER, Hub side: sends the verb for a live Juniper turn",
    "services/orion-hub/README.md":                        "doc section for POST /api/body/move",
    "services/orion-cortex-exec/app/executor.py":          "docstring of the turn-origin block",
    "services/orion-cortex-exec/app/verb_adapters.py":     "the adapter that runs the verb once something calls it",
}
# Every non-test file that may name the request channel. One publisher (the verb), one consumer (the Pi).
CHANNEL_FILES = {
    "config/integration/organs.yaml":                 "registers the channel",
    "config/metrics/metric_definitions.lock.json":    "metric lock entry for the channel",
    "orion/bus/channels.yaml":                        "the channel catalog",
    "orion/cognition/verbs/skills.body.traverse.v1.yaml": "the verb's own definition",
    "orion/embodiment/body_traverse.py":              "THE ONLY PUBLISHER",
    "orion/schemas/registry.py":                      "schema registry entry",
    "services/orion-body-runtime/README.md":          "doc",
    "services/orion-body-runtime/app/bus.py":         "the only consumer (subscribes)",
    "services/orion-body-runtime/app/runtime.py":     "the consumer's handler",
}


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


def test_no_new_file_names_the_move_verb():
    extra = _files_naming(VERB) - set(VERB_FILES)
    assert not extra, (
        f"{sorted(extra)} now name {VERB}. If this is a second caller, it is a second way for Orion to move the "
        "car: give it its own review (origin, live-turn check), then add it to this pin.")


def test_no_new_file_names_the_request_channel():
    extra = _files_naming(CHANNEL) - set(CHANNEL_FILES)
    assert not extra, (
        f"{sorted(extra)} now name {CHANNEL}. The verb is its only publisher and the Pi its only consumer; a "
        "second publisher is a second way to move the car and needs its own review.")


def test_the_verb_itself_names_its_one_caller():
    """The verb is in the catalog every planner reads. Its description names the one lane that passes the words,
    so a planner in another lane is not told it can move the car."""
    text = (ROOT / "orion/cognition/verbs/skills.body.traverse.v1.yaml").read_text(encoding="utf-8")
    assert "STATUS: not reachable yet" not in text
    assert "dig body move" in text and "No other" in text and "issue #4932" in text


def test_the_pins_name_only_files_that_exist_and_still_match():
    for word, pins in ((VERB, VERB_FILES), (CHANNEL, CHANNEL_FILES)):
        gone = set(pins) - _files_naming(word)
        assert not gone, f"{sorted(gone)} no longer name {word}: drop them from the pin so it stays exact"
