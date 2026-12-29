"""The order a deploy starts services in, for the life of a want (PR #5908)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


class _NoRepeats(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    keys = [loader.construct_object(k) for k, _ in node.value]
    assert len(set(keys)) == len(keys), f"a key is there twice, and the later one silently wins: {keys}"
    return yaml.SafeLoader.construct_mapping(loader, node, deep=True)


_NoRepeats.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def test_the_writer_starts_before_the_turns_that_hold_wants():
    order = yaml.load((ROOT / "scripts/service_rebuild_paths.yaml").read_text(), _NoRepeats)["start_before"]
    assert "orion-harness-governor" in order["orion-sql-writer"]


def test_whatever_reads_or_saves_a_look_back_starts_before_the_service_that_asks():
    order = yaml.load((ROOT / "scripts/service_rebuild_paths.yaml").read_text(), _NoRepeats)["start_before"]
    for first in ("orion-sql-writer", "orion-cortex-orch", "orion-actions", "orion-harness-governor", "orion-explorer"):
        assert "orion-durable-runs" in order[first], first


def test_the_governor_is_held_until_the_migration_is_in():
    head = (ROOT / "services/orion-sql-db/manual_migration_orion_want_life_v1.sql").read_text().split("\n", 1)[0]
    assert "orion-harness-governor" in head and "orion-sql-writer" in head
