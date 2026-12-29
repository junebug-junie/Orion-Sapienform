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
    "services/orion-prediction/app/mind_expectations.py": "copies p beside each \"Juniper writes\" guess so the two can be compared "
                                                          "(Expecting); times no outreach, and the guess never sees it",
    "services/orion-prediction/evals/run_reachable_replay_eval.py": "replays the forecast offline",
    "orion/self_monitor/collect.py": "grades Orion's stated bets: reads settled p against what happened",
    "orion/self_monitor/adapters.py": "turns those settled rows into graded bets",
    "orion/inner_state_registry.py": "describes that grading in a registry entry; reads no row",
    "scripts/check_orion_readonly_blind_live.py": "allow-list entry for two keys of the fit column",
    "config/integration/postgres_table_writers.yaml": "names orion-prediction as the table's writer",
    "scripts/sql/2026-11-25_grant_orion_readonly_reachable_tables.sql": "lets Orion read the rows",
    "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql": "database role grants",
    "scripts/sql/2026-12-11_create_role_orion_prediction.sql": "database role grants",
    "services/orion-sql-db/manual_migration_mind_expectation_v1.sql": "the column that copy goes in; a comment names the forecast",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v1.sql": "creates the table",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v2.sql": "adds p_no_hub and fit",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql": "adds p_no_outreach",
}


# file that times outreach -> the test of its hold-out (option (c)): late replies still train the clean number, so
# only random no-outreach hours measure what is left of the loop. Never list a timer in READERS.
TIMERS: dict[str, str] = {}
CLEAN = re.compile(r"\b(?:outreach_timing_p|p_no_outreach)\b")
# The code that sends Juniper something she did not ask for. A file that names this and the forecast is a timer.
SENDS = re.compile(r"\b(?:EndogenousOutreach|tension_outreach_trigger|endogenous_outreach|unsolicited)\b")
# Describes both in prose and reads no row.
DESCRIBES = {"orion/inner_state_registry.py"}
HOLD_OUT = re.compile(r"hold_?out", re.I)
# These make, store, serve or grade the clean number. Any other file that names it is a timer.
MAKERS = {
    "orion/prediction/outreach_timing.py",
    "services/orion-prediction/app/reachable.py",
    "services/orion-prediction/app/store.py",
    "services/orion-prediction/evals/run_reachable_replay_eval.py",
    "services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql",
    "scripts/check_orion_readonly_blind_live.py",       # a comment on its allow-list
}


def _proves_hold_out(root: Path, timer: str, test: str) -> bool:
    """A test file with a test whose name says hold-out, and that names the timer. It cannot tell whether that
    test is any good, or whether the hold-out is random: the pull request's reviewers check that."""
    if not (test.endswith(".py") and _is_test(test) and (root / test).is_file()):
        return False
    text = (root / test).read_text(encoding="utf-8")
    names = re.findall(r"^\s*(?:async )?def (test_\w+)", text, re.M)
    return any(HOLD_OUT.search(n) for n in names) and re.search(rf"\b{re.escape(Path(timer).stem)}\b", text) is not None


def timer_problems(root: Path, readers: dict[str, str], timers: dict[str, str]) -> list[str]:
    out = []
    for f in readers:
        if f in MAKERS:
            continue
        text = (root / f).read_text(encoding="utf-8")
        if CLEAN.search(text):
            out.append(f"{f} names the clean number: list it in TIMERS")
        elif f not in DESCRIBES and not f.endswith(".env_example") and SENDS.search(text):  # settings send nothing
            out.append(f"{f} names the forecast and the outreach sender: list it in TIMERS")
    return out + [f"{f}: {t!r} has no hold-out test that names it" for f, t in timers.items()
                  if not _proves_hold_out(root, f, t)]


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
    new, gone = sorted(found - {*READERS, *TIMERS}), sorted({*READERS, *TIMERS} - found)
    assert not new, (
        f"These files look like new readers of the Juniper-reachable forecast: {new}. If one times outreach, it must "
        f"call orion.prediction.outreach_timing.outreach_timing_p (or read current.outreach_timing_p on GET /reachable), "
        f"never p and never the column: otherwise Orion's outreach trains its own trigger. Read {SPEC} and issue #3944, "
        f"then add it to TIMERS with its hold-out's test. Anything else goes in READERS with a reason that says it "
        f"does not time outreach. 'Names something else, not this forecast' is a fine reason.")
    assert not gone, f"No longer reads the forecast; remove from READERS or TIMERS: {gone}"


def test_a_timer_ships_with_its_hold_out():
    bad = timer_problems(ROOT, READERS, TIMERS)
    assert not bad, f"{bad}. A timer needs random no-outreach hours (option (c) in {SPEC}) and the test that proves them."


def test_the_hold_out_check_catches_a_timer_without_one(tmp_path):
    files = {"helper.py": "p = outreach_timing_p(row)", "query.sql": "SELECT p_no_outreach FROM t",
             "services/orion-prediction/app/send.py": "outreach_timing_p(row)", "grader.py": "SELECT p FROM t",
             "sender.py": "EndogenousOutreach().send(row['p'])",
             "services/hub/.env_example": "# endogenous_outreach\nURL=http://orion-prediction:8132/reachable",
             "test_hold.py": "import helper\ndef test_helper_hold_out_is_random(): ...",
             "test_empty.py": "", "test_other.py": "import other\ndef test_holdout(): ...",
             "test_talk.py": "import helper  # hold-out\ndef test_send(): ...", "README.md": ""}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    check = lambda readers, timers: [p.split()[0].rstrip(":") for p in timer_problems(tmp_path, readers, timers)]  # noqa: E731
    names = ["helper.py", "query.sql", "services/orion-prediction/app/send.py", "sender.py"]
    assert check(dict.fromkeys([*names, "grader.py", "services/hub/.env_example"], "a reason"), {}) == names
    assert check({}, {"helper.py": "test_hold.py"}) == []
    for not_proof in ("test_gone.py", "README.md", "helper.py", "test_empty.py", "test_other.py", "test_talk.py"):
        assert check({}, {"helper.py": not_proof}) == ["helper.py"], not_proof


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
