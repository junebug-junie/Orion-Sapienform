"""Every real service name is refused as an HTTP caller name (issue #4641, PR #5968).

Runs in orion-static-gates on every pull request: a new service can land without touching the gateway.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "gateway_caller_names", ROOT / "services/orion-llm-gateway/app/caller_names.py")
names = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(names)


def _service_folders() -> set[str]:
    return {p.name for p in (ROOT / "services").iterdir() if p.is_dir() and p.name.startswith("orion-")
            and any(c.is_file() for c in p.iterdir())}


def _env_names() -> set[str]:
    out = set()
    for path in (ROOT / "services").glob("*/.env_example"):
        out |= set(re.findall(r"^SERVICE_NAME(?:_LLM_GATEWAY)?=([\w.-]+)", path.read_text(), re.M))
    return out


def _channel_names() -> set[str]:
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("producer_services", "consumer_services") and isinstance(value, list):
                    out.update(str(v) for v in value if v != "*")
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(yaml.safe_load((ROOT / "orion/bus/channels.yaml").read_text()))
    return out


@pytest.mark.parametrize("source", [_service_folders, _env_names, _channel_names])
def test_every_service_is_refused_in_both_spellings(source):
    found = source()
    assert len(found) > 50, f"{source.__name__} found {len(found)} names: the scan is broken, not the repo small"
    missed = []
    for name in sorted(found):
        stem = names.service_stem(name)
        for spelling in (stem, f"orion-{stem}", f"orion-{stem}.part"):
            if spelling not in names.DOOR_CALLERS and not names.caller_name_collides(spelling):
                missed.append(spelling)
    assert not missed, f"add the service to SERVICE_STEMS in {_spec.origin}: {missed}"


def test_no_stem_outlives_its_folder():
    gone = {s for s in names.SERVICE_STEMS if not (ROOT / "services" / f"orion-{s}").is_dir()}
    assert not gone, f"retired services still refused: {sorted(gone)}"


def test_only_the_two_door_programs_keep_a_service_name():
    assert names.DOOR_CALLERS == {"ai-town", "fcc"}
    assert not names.caller_name_collides("fcc") and not names.caller_name_collides("ai-town")
    assert names.caller_name_collides("orion-fcc") and names.caller_name_collides("orion-ai-town")
