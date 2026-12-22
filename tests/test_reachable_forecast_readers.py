"""Who reads the "will Juniper write soon?" forecast is a short, explained list (issue #3944).

If Orion timed outreach on the served ``p``, her replies to that outreach would teach ``p`` it was right. So
outreach timing may read only ``p_no_outreach``, and only when ``fit.outreach_arm`` is ``excluded_train``
(``app/reachable.py: outreach_timing_p``). Nobody will remember that in six months, so this test does: any
new file that names the forecast fails here until someone writes down why it reads it.

It finds readers by the table name, the module name and the HTTP path. It cannot see a reader that builds
those names at run time, or one that takes the number from a file listed below.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = "docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md"
NAMES = re.compile(r"prediction_reachable_forecast|reachable_activity_logit|[\"'/}\d]/reachable\b|[\"']/reachable\b"
                   r"|\bapp\.reachable\b|\bp_no_outreach\b")
CODE = (".py", ".js", ".ts", ".tsx", ".html", ".sql", ".sh", ".yaml", ".yml")
OWNER = "services/orion-prediction/"
# file -> why it may name the forecast. None of these times outreach.
READERS = {
    "orion/self_monitor/collect.py": "grades Orion's stated bets: reads settled p against what happened",
    "orion/self_monitor/adapters.py": "turns those settled rows into graded bets",
    "orion/inner_state_registry.py": "describes that grading in a registry entry; reads no row",
    "scripts/check_orion_readonly_blind_live.py": "allow-list entry for two keys of the fit column",
    "config/integration/postgres_table_writers.yaml": "names orion-prediction as the table's writer",
    "scripts/sql/2026-11-25_grant_orion_readonly_reachable_tables.sql": "lets Orion read the rows",
    "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql": "database role grants",
    "scripts/sql/2026-12-11_create_role_orion_prediction.sql": "database role grants",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v1.sql": "creates the table",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v2.sql": "adds p_no_hub and fit",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql": "adds p_no_outreach",
}


def _is_test(path: str) -> bool:
    return "/tests/" in f"/{path}" or Path(path).name.startswith("test_")


def find_readers(root: Path, files: list[str]) -> set[str]:
    out = set()
    for f in files:
        if not f.endswith(CODE) or f.startswith(OWNER) or _is_test(f):
            continue
        p = root / f
        if p.is_file() and NAMES.search(p.read_text(encoding="utf-8", errors="ignore")):
            out.add(f)
    return out


def _tracked() -> list[str]:
    return subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.split("\0")


def test_every_reader_of_the_reachable_forecast_is_explained():
    found = find_readers(ROOT, _tracked())
    new, gone = sorted(found - set(READERS)), sorted(set(READERS) - found)
    assert not new, (
        f"New reader of the Juniper-reachable forecast: {new}. If it times outreach, it must use p_no_outreach "
        f"and only when fit.outreach_arm is 'excluded_train' (outreach_timing_p), never p: otherwise Orion's "
        f"outreach trains its own trigger. Read {SPEC} and issue #3944, then add the file to READERS with a reason.")
    assert not gone, f"No longer reads the forecast; remove from READERS: {gone}"


def test_the_scan_catches_the_ways_outreach_could_reach_for_it(tmp_path):
    bad = {
        "services/orion-hub/scripts/a.py": 'sql = "SELECT p FROM prediction_reachable_forecast"',
        "services/orion-hub/scripts/b.py": 'requests.get(f"{base}/reachable")',
        "services/orion-hub/scripts/c.py": 'URL = "http://localhost:8132/reachable"',
        "orion/x/d.py": 'get(base + "/reachable")',
    }
    fine = {
        "services/orion-hub/scripts/e.py": "# the host is unreachable; not reachable at all",
        "services/orion-hub/tests/test_f.py": 'x = "prediction_reachable_forecast"',
        "services/orion-prediction/app/g.py": 'x = "prediction_reachable_forecast"',
    }
    for name, text in {**bad, **fine}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert find_readers(tmp_path, [*bad, *fine]) == set(bad)
