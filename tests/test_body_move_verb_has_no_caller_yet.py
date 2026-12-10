"""NO CALLER REACHES THE BODY MOVE VERB YET. This test says so out loud, and fails the day that changes.

Body car Phase 6 built skills.body.traverse.v1 (orion-cortex-exec) and the request channel
orion:physical_body:action_request. On 2026-12-10 nothing can make Orion's chat turn call the verb with its
four words (issue #4932): the unified turn has no skill-verb tool, the harness is refused by the origin gate,
and the supervisor passes tool input where the adapter does not read it. Zero Orion moves are stored.

Orion's review of PR #4941 (question 2): a merged path that nothing calls later gets cited as a capability.
So the set of files that name the verb or the request channel is pinned here. When a real caller lands (the
fix for issue #4932), this test fails. Then: add the caller to the pin, replace this docstring with where the
caller is, and record the live proof (acceptance check 10 of the Phase 6 spec) on the issue.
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
        f"{sorted(extra)} now name {VERB}. If this is a caller, the ask path is no longer dark: update this pin, "
        "say in the docstring where Orion's turn reaches the verb, and post the live proof on issue #4932.")


def test_no_new_file_names_the_request_channel():
    extra = _files_naming(CHANNEL) - set(CHANNEL_FILES)
    assert not extra, (
        f"{sorted(extra)} now name {CHANNEL}. The verb is its only publisher and the Pi its only consumer; a "
        "second publisher is a second way to move the car and needs its own review.")


def test_the_verb_itself_says_it_is_not_reachable_yet():
    """The verb is in the catalog every planner reads. While nothing can call it, its own description says so.
    The caller that fixes issue #4932 removes the STATUS lines and this test together."""
    text = (ROOT / "orion/cognition/verbs/skills.body.traverse.v1.yaml").read_text(encoding="utf-8")
    assert "STATUS: not reachable yet" in text and "issue #4932" in text


def test_the_pins_name_only_files_that_exist_and_still_match():
    for word, pins in ((VERB, VERB_FILES), (CHANNEL, CHANNEL_FILES)):
        gone = set(pins) - _files_naming(word)
        assert not gone, f"{sorted(gone)} no longer name {word}: drop them from the pin so it stays exact"
