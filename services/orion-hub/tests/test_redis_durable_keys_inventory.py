"""Checked-in inventory of Hub no-TTL Redis keys (issue #4467)."""

from __future__ import annotations

from pathlib import Path

import yaml

from orion.chores.board import JUNIPER_KEY, ORION_KEY, PROGRESS_KEY
from orion.chores.letter_chore import PROGRESS_KEY as LETTER_PROGRESS_KEY
from scripts.topic_foundry_aitown_ledger import LAST_TRAIN_DECISION_KEY, LAST_TRAIN_OK_KEY

INVENTORY = Path(__file__).resolve().parents[1] / "redis_durable_keys.yaml"


def test_aitown_ledger_keys_are_inventoried() -> None:
    doc = yaml.safe_load(INVENTORY.read_text())
    keys = {row["key"] for row in doc["keys"]}
    assert LAST_TRAIN_DECISION_KEY in keys
    assert LAST_TRAIN_OK_KEY in keys
    assert JUNIPER_KEY in keys
    assert ORION_KEY in keys
    assert PROGRESS_KEY in keys
    assert LETTER_PROGRESS_KEY in keys
    for row in doc["keys"]:
        assert row["ttl"] == "none"
        assert row["owner_module"]
        assert row["purpose"]


def test_cutover_runbook_mentions_hub_no_ttl_keys() -> None:
    # tests/ -> orion-hub/ -> services/
    runbook = (
        Path(__file__).resolve().parents[2]
        / "orion-bus"
        / "docs"
        / "2026-07-16-bus-core-standby-cutover-runbook.md"
    )
    body = runbook.read_text()
    assert "Hub no-TTL keys" in body
    assert LAST_TRAIN_DECISION_KEY in body
