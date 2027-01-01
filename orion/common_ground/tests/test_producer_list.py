"""The build fails while something that puts words into a turn is on neither list (design: "Common ground", acceptance check 2).

The names are read from the code that carries them: the fields of the two requests and of the thought, the arguments of the prompt and
motor functions, the variables of the five templates, and the keys written into the prompt contexts."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import jinja2
import jinja2.meta
import pytest

from orion.common_ground.producers import EVERYONE, MECHANICS, PRODUCER_OF_SLOT, PRODUCERS
from orion.harness import finalize
from orion.harness.prompt_build import build_harness_prompt
from orion.harness.runner import default_fcc_runner
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.listener import LISTENERS_BUT_JUNIPER
from orion.schemas.thought import StanceReactRequestV1, ThoughtEventV1

ROOT = Path(__file__).resolve().parents[3]
PROMPTS = ROOT / "orion/cognition/prompts"
LISTED = MECHANICS | set(PRODUCER_OF_SLOT)


def _function(path: str, name: str) -> ast.AST:
    tree = ast.parse((ROOT / path).read_text())
    return next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def _arguments(path: str, name: str) -> set[str]:
    a = _function(path, name).args
    return {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)}


def _keys_written(node: ast.AST, *variables: str, returned: bool = False) -> set[str]:
    """Literal keys of ``variable = {...}`` and ``variable["key"] = ...``, and of a returned dict."""
    found: set[str] = set()

    def of(d: ast.AST) -> None:
        for sub in ast.walk(d) if isinstance(d, ast.IfExp) else [d]:
            if isinstance(sub, ast.Dict):
                for key, value in zip(sub.keys, sub.values):
                    if key is None:
                        of(value)
                    elif isinstance(key, ast.Constant):
                        found.add(key.value)

    for n in ast.walk(node):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id in variables and n.value is not None:
                of(n.value)
            for part in (t.elts if isinstance(t, ast.Tuple) else [t]):
                if isinstance(part, ast.Subscript) and isinstance(part.value, ast.Name) and part.value.id in variables:
                    found.add(part.slice.value if isinstance(part.slice, ast.Constant) else ast.unparse(part.slice))
        if returned and isinstance(n, ast.Return) and n.value is not None:
            of(n.value)
    return found


def _template(name: str) -> set[str]:
    return set(jinja2.meta.find_undeclared_variables(jinja2.Environment().parse((PROMPTS / f"{name}.j2").read_text())))


# A key written through a constant: its name in the code, and what it is.
CONSTANTS = {"STANCE_PREPARE_REQUESTED_CTX_KEY": "stance_prepare_requested", "OPERATIONAL_SELF_CTX_KEY": "orion_operational_self"}
HUB, STANCE = "orion/hub/turn_orchestrator.py", "services/orion-thought/app/bus_listener.py"


def found() -> dict[str, set[str]]:
    stance_keys = _keys_written(_function(STANCE, "build_stance_react_context"), "context")
    return {
        "hub": _arguments(HUB, "_execute_unified_turn_body"),
        "stance_request": set(StanceReactRequestV1.model_fields),
        "stance_inputs": (_keys_written(_function(HUB, "_execute_unified_turn_body"), "stance_inputs")
                          | _keys_written(_function(HUB, "build_stance_inputs"), "inputs")
                          | _keys_written(_function(HUB, "add_recent_conversation"), "stance_inputs")),
        "stance": {CONSTANTS.get(k, k) for k in stance_keys} | _template("stance_react"),
        "thought": set(ThoughtEventV1.model_fields),
        "run_request": set(HarnessRunRequestV1.model_fields),
        "prompt": set(inspect.signature(build_harness_prompt).parameters),
        "motor": set(inspect.signature(default_fcc_runner).parameters),
        "finalize": (_keys_written(ast.parse(inspect.getsource(finalize.build_finalize_reflect_context)), returned=True)
                     | _keys_written(ast.parse(inspect.getsource(finalize.build_response_repair_context)), returned=True)
                     | _template("harness_finalize_reflect") | _template("orion_response_repair")),
        "quick": _template("quick_ack") | _template("quick_mutter"),
    }


@pytest.mark.parametrize("space", sorted(found()))
def test_everything_that_reaches_a_turn_is_on_a_list(space):
    missing = sorted(n for n in found()[space] if f"{space}:{n}" not in LISTED)
    assert not missing, (f"orion/common_ground/producers.py does not name {space}:{missing}. Say who each is for: a producer with its "
                         "listeners, or MECHANICS when it carries nothing about anybody.")


def test_the_readers_above_see_what_is_there():
    """So that an empty reader cannot make the test above pass."""
    seen = found()
    assert "background_metacog" in seen["stance_request"] and "thought_event" in seen["finalize"] and "reflection" in seen["finalize"]
    assert {"mind_coloring", "association", "stance_prepare_requested", "chat_attention_frame"} <= seen["stance"]
    assert {"user_message", "turn_origin", "harness_user_message", "recent_conversation"} <= seen["stance_inputs"]
    assert "gpu_lease" in seen["finalize"] and "doing" in seen["quick"] and "retrieval_query" in seen["hub"]


def test_a_new_field_would_fail_the_build():
    assert "run_request:something_new" not in LISTED


def test_no_slot_is_listed_twice_or_left_behind():
    slots = [s for p in PRODUCERS for s in p.slots]
    assert len(slots) == len(set(slots)) and not set(slots) & MECHANICS
    assert len({p.name for p in PRODUCERS}) == len(PRODUCERS)
    seen = {f"{space}:{n}" for space, names in found().items() for n in names}
    # Places with no field, argument or key of their own: something Hub, the governor or cortex-exec would do for the turn.
    acts = {s for s in slots if s.startswith("governor:")} | {
        "hub:situation", "hub:outreach_provenance", "hub:game_sitting", "hub:held_wants", "hub:prime", "hub:pre_turn_appraisal", "hub:role_teach",
        "hub:promise_view", "hub:earlier_lines", "stance:grounding_capsule", "stance:listener", "stance_inputs:surface_context"}
    left = sorted((set(slots) | MECHANICS) - seen - acts)
    assert not left, "listed, and no longer in the code"


def test_every_listener_is_one_we_know_and_public_gets_nothing_private():
    assert EVERYONE == LISTENERS_BUT_JUNIPER
    assert {p.name for p in PRODUCERS if "public" in p.listeners} == {"time_and_cabinet"}
    assert {p.name for p in PRODUCERS if p.listeners} == {"time_and_cabinet", "their_exchanges", "first_reply", "at_the_door"}
