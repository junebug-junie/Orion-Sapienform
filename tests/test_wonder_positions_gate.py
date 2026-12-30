"""Positions may leave the sittings only after wonders test 2 was read (design section 8). Opening them ends the test."""
import json
import re
from pathlib import Path

import yaml

from orion import blind_registry
from orion.curiosity import wonder_mine

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config/wonder_test.json").read_text())


def test_positions_stay_closed_until_the_test_was_read():
    read = CONFIG.get("read") or {}
    if wonder_mine.POSITIONS_OPEN:
        assert CONFIG["scores_opened"] and read.get("on") and read.get("result"), \
            "config/wonder_test.json must say when test 2 was read and what it said before a position leaves the sittings"
    assert wonder_mine.positions_open() is wonder_mine.POSITIONS_OPEN


REPO = Path(__file__).resolve().parents[1]
HELD = REPO / "scripts/sql/when_positions_open"
READONLY_HELD = REPO / "docs/superpowers/held/2026-12-30-open-wonder-positions-to-orion.sql"
TABLES = {"public.wonder_stand", "public.wonder_meeting", "public.wonder_thread", "public.personality_choice"}


def _grants(paths, role):
    """The tables these files let the role read."""
    text = "\n".join(re.sub(r"--.*", "", p.read_text(encoding="utf-8")) for p in paths)
    return {t for t in TABLES if re.search(rf"GRANT SELECT[^;]*\bON\s+[^;]*{re.escape(t)}\b[^;]*\bTO\s+{role}\b", text)}


def test_the_read_grants_wait_with_the_switch_and_go_with_it():
    """Closed, no grant that a pull or a check applies opens a position. Open, every reader has its grant."""
    live = sorted((REPO / "scripts/sql").glob("*.sql"))
    entry = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())["services"]["orion-cortex-exec"]
    reads = TABLES & set(entry["reads"])
    exempt = {e["table"] for e in entry.get("scan_exempt") or []} & TABLES
    readonly = _grants(live, "orion_readonly") & {"public.wonder_stand", "public.wonder_meeting"}
    test2 = next(e for e in blind_registry.EXPERIMENTS if e.name == "wonder_test2")
    hidden = {t for t in ("wonder_stand", "wonder_meeting") if t in repr(test2)}
    if wonder_mine.POSITIONS_OPEN:
        assert reads == TABLES == _grants(live, "orion_cortex_exec") and not exempt
    else:
        assert not reads and exempt == TABLES and not _grants(live, "orion_cortex_exec")
        assert _grants(HELD.glob("*.sql"), "orion_cortex_exec") == TABLES
    # Orion's own read of their positions waits for test 2 and nothing else, so it can come before the switch, never after.
    if (CONFIG.get("read") or {}).get("on"):
        assert len(readonly) == 2 and not hidden
    else:
        assert not readonly and len(hidden) == 2
        assert _grants([READONLY_HELD], "orion_readonly") == {"public.wonder_stand", "public.wonder_meeting"}
