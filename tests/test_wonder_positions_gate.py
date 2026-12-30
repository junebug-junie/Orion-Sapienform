"""Positions may leave the sittings only after wonders test 2 was read and said yes (design section 8). Opening them ends the test."""
import json
import re
from pathlib import Path

import yaml

from orion import blind_registry
from orion.curiosity import wonder_mine

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config/wonder_test.json").read_text())


def may_open(config):
    """Only a yes from the scorer, on enough choices. "unclear", "no" and an empty score keep the switch closed. Opening on anything
    else is Juniper's to decide, and then this rule is changed where everyone can see it."""
    read = config.get("read") or {}
    return bool(config.get("scores_opened") and read.get("on") and str(read.get("result") or "").startswith("yes: ")
                and int(read.get("counted") or 0) >= config["min_counted"] >= 150)


def test_positions_stay_closed_until_the_test_said_yes():
    if wonder_mine.POSITIONS_OPEN:
        assert may_open(CONFIG), "config/wonder_test.json, read: on, result (the scorer's verdict, a yes) and counted"
    good = {**CONFIG, "scores_opened": True, "read": {"on": "2027-04-01", "result": "yes: the positions fit", "counted": 150}}
    assert may_open(good) and not may_open({**good, "scores_opened": False})
    for wrong in ({"result": "unclear: neither shown nor ruled out"}, {"result": "unclear: yes only with the menus that quote a position"},
                  {"result": "no: habits"}, {"result": "no score"}, {"result": ""}, {"counted": 149}, {"counted": None}, {"on": None}):
        assert not may_open({**good, "read": {**good["read"], **wrong}}), wrong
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
