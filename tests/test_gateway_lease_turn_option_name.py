"""One option name across the gateway and its callers (issue #4740).

The gateway reads options["gateway_lease_turn_id"] and stamps it on the GPU lease; cortex-exec forwards
it; topic foundry and Hub's leisure planner send it. Each service holds its own copy of the name (they
do not import each other), so a rename in one place would silently stop the act ledger's join.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "gateway_lease_turn_id"
SITES = {
    "services/orion-llm-gateway/app/pool_placement.py": r'LEASE_TURN_OPTION = "([^"]+)"',
    "services/orion-topic-foundry/app/services/llm_client.py": r'LEASE_TURN_OPTION = "([^"]+)"',
    "services/orion-hub/scripts/retro_planner.py": r"LEASE_TURN_OPTION = '([^']+)'",
    "services/orion-cortex-exec/app/executor.py": r'^\s+"(gateway_lease_turn_id)",$',
}


def test_every_site_uses_the_same_option_name():
    for rel, pattern in SITES.items():
        found = re.findall(pattern, (ROOT / rel).read_text(), flags=re.M)
        assert found == [NAME], f"{rel}: {found}"
