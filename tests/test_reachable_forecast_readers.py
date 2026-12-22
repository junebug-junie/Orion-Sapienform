"""Who reads the "will Juniper write soon?" forecast is a short, explained list (issue #3944).

If Orion timed outreach on the served ``p``, her replies to that outreach would teach ``p`` it was right. So
outreach timing may read only ``p_no_outreach``, which is NULL unless it came from a real fit
(``orion/prediction/outreach_timing.py``). Nobody will remember that in six months, so this test does: any
new file that names the forecast fails here until someone writes down why it reads it.

It finds readers by the table name, the model name, the column, the shared helper and the HTTP path, in code and
in env templates; inside orion-prediction also by an import of app/reachable.py. It cannot see a reader that
builds those names at run time, a relative path handed to an HTTP client ("reachable" with no slash, outside
urljoin), or one that takes the number from a file listed below.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = "docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md"
NAMES = re.compile(
    r"prediction_reachable_forecast|reachable_activity_logit|\bp_no_outreach\b|\boutreach_timing(?:_p)?\b"
    # the HTTP path after a quote, a brace, a host, a port, a shell variable or other path parts. Not
    # "available/reachable", "/reachable-nodes", "/reachable/x" or "/reachable.py".
    r"|(?:(?<!\w)/|\$\w+/|:\d+/|%[sdr]/|prediction/)(?:[\w.:{}$-]{1,80}/){0,6}reachable(?![\w-]|/\w|\.\w)"
    r"|urljoin\([^)]{0,200}[\"']reachable[\"']")
# A service that serves its own /reachable is not reading this one.
ROUTE = re.compile(r"@[\w.]+\(\s*[\"'][^\"'\n]*/reachable/?[\"']")
CODE = (".py", ".js", ".ts", ".tsx", ".html", ".sql", ".sh", ".yaml", ".yml", ".env_example")
OWNER = "services/orion-prediction/"
OWNER_IMPORT = re.compile(r"\bapp\.reachable\b|\bfrom \.reachable\b"
                          r"|\bfrom (?:app|\.) import (?:[^\n(]*|\([^)]*)\breachable\b")
# file -> why it may name the forecast. None of these times outreach.
READERS = {
    "orion/prediction/outreach_timing.py": "the helper outreach timing must use",
    "services/orion-prediction/.env_example": "a comment on the switch that turns the hourly loop on",
    "services/orion-prediction/app/main.py": "serves GET /reachable and runs the hourly loop",
    "services/orion-prediction/app/reachable.py": "makes and grades the forecast",
    "services/orion-prediction/app/store.py": "writes and reads the table for the two files above",
    "services/orion-prediction/evals/run_reachable_replay_eval.py": "replays the forecast offline",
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
        p = root / f
        if not f.endswith(CODE) or _is_test(f) or not p.is_file():
            continue
        text = ROUTE.sub("", p.read_text(encoding="utf-8", errors="ignore"))
        if NAMES.search(text) or (f.startswith(OWNER) and OWNER_IMPORT.search(text)):
            out.add(f)
    return out


def _tracked() -> list[str]:
    return subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.split("\0")


def test_every_reader_of_the_reachable_forecast_is_explained():
    found = find_readers(ROOT, _tracked())
    new, gone = sorted(found - set(READERS)), sorted(set(READERS) - found)
    assert not new, (
        f"These files look like new readers of the Juniper-reachable forecast: {new}. If one times outreach, it must "
        f"use p_no_outreach (orion.prediction.outreach_timing.outreach_timing_p, or current.outreach_timing_p on GET "
        f"/reachable) and never p: otherwise Orion's outreach trains its own trigger. Read {SPEC} and issue #3944, "
        f"then add the file to READERS with a reason. 'Names something else, not this forecast' is a fine reason.")
    assert not gone, f"No longer reads the forecast; remove from READERS: {gone}"


def test_the_scan_catches_the_ways_outreach_could_reach_for_it(tmp_path):
    bad = {
        "services/orion-hub/scripts/a.py": 'sql = "SELECT p FROM prediction_reachable_forecast"',
        "services/orion-hub/scripts/b.py": 'requests.get(f"{base}/reachable")',
        "services/orion-hub/scripts/c.py": 'URL = "http://localhost:8132/reachable"',
        "orion/x/d.py": 'get(base + "/reachable")',
        "orion/x/join.py": 'urljoin(settings.prediction_url, "reachable")',
        "orion/x/host.py": 'URL = "http://orion-prediction/reachable"',
        "orion/x/query.py": 'get(f"{base}/reachable?fresh=1")',
        "orion/x/slash.py": 'get(f"{base}/reachable/")',
        "orion/x/helper.py": "from orion.prediction.outreach_timing import outreach_timing_p",
        "scripts/shell.sh": 'curl -s "$PREDICTION_URL/reachable"',
        "scripts/brace.sh": "curl -s ${PREDICTION_URL}/reachable",
        "scripts/port.sh": "curl -s athena:8132/reachable",
        "scripts/deep.sh": "curl $BASE/api/v1/reachable",
        "scripts/deep_port.sh": "curl host:8132/v1/reachable",
        "scripts/bare_host.sh": "URL=orion-prediction/reachable",
        "orion/x/percent.py": 'get("%s/reachable" % base)',
        "orion/x/percent_port.py": 'get("http://h:%d/reachable" % port)',
        "services/orion-hub/static/js/proxy.js": 'fetch("/api/prediction/reachable")',
        "services/orion-hub/.env_example": "OUTREACH_FORECAST_URL=http://orion-prediction:8132/reachable",
        "services/orion-prediction/app/g.py": 'x = "prediction_reachable_forecast"',
        "services/orion-prediction/app/h.py": "from app.reachable import Reachable",
        "services/orion-prediction/app/i.py": "from app import live, reachable",
        "services/orion-prediction/app/j.py": "from .reachable import Reachable",
        "services/orion-prediction/app/k.py": "from . import reachable",
        "services/orion-prediction/app/l.py": "from app import (\n    live,\n    reachable,\n)",
    }
    fine = {
        "services/orion-hub/scripts/e.py": "# the host is unreachable; not reachable at all",
        "services/orion-hub/tests/test_f.py": 'x = "prediction_reachable_forecast"',
        "services/orion-x/app/route.py": '@app.get("/reachable")\ndef up(): ...',
        "services/orion-x/app/router.py": '@router.api.get(\n    "/net/reachable",\n)',
        "services/orion-x/app/nodes.py": 'get(f"{base}/reachable-nodes")',
        "services/orion-x/app/sub.py": 'get(f"{base}/reachable/nodes")',
        "services/orion-x/app/imp.py": "from app.reachable import ping",
        "config/x.yaml": 'meaning: "How available/reachable a node is. See ../app/reachable.py"',
    }
    for name, text in {**bad, **fine}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert find_readers(tmp_path, [*bad, *fine]) == set(bad)
