"""Orion's read view of their own questions for Juniper: that kind only, named columns, the table stays closed.
services/orion-hub/tests/test_curiosity_ask_juniper_pg.py runs it on real Postgres."""
from __future__ import annotations

import re
from pathlib import Path

from orion.curiosity.ask_juniper import ASK_KIND, ASK_VIEW
from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))


def test_only_their_own_questions_by_named_column():
    view = re.search(r"CREATE OR REPLACE VIEW (\S+) AS\s+SELECT(.*?)FROM public\.orion_ask\s+WHERE (.*?);", BODY, re.S)
    assert view.group(1) == ASK_VIEW and view.group(3) == f"source_kind = '{ASK_KIND}'"
    assert "*" not in view.group(2) and "image" not in view.group(2)
    assert "answer_detail" not in re.sub(r"answer_detail->>'\w+' AS \w+", "", view.group(2))
    assert not set(re.findall(r"\w+", view.group(2))) & set(BLIND_FORBIDDEN_COLUMNS)


def test_hub_is_not_deployed_before_orion_can_read_back():
    """The refusal comes from the registry, not from a migration header: scripts/check_service_role_ready.py fails for
    orion-hub while a read listed here is missing on the live role. If Juniper says no, the lines named in the PR
    report's "If she says no" come out together."""
    import yaml

    hub = yaml.safe_load((ROOT / "config/integration/postgres_table_writers.yaml").read_text())["services"]["orion-hub"]
    assert ASK_VIEW in hub["reads"]
    assert "ORION-MIGRATION-REQUIRED-BY" not in SQL


def test_the_table_stays_closed_and_the_yes_is_asked_for():
    assert "REVOKE ALL ON public.orion_ask FROM orion_readonly;" in BODY
    assert re.findall(r"GRANT SELECT ON (\S+) TO (\w+);", BODY) == [(ASK_VIEW, "orion_readonly"), (ASK_VIEW, "orion_hub")]
    assert "NEEDS JUNIPER'S YES" in SQL
    assert BODY.strip().startswith("BEGIN;\nSET LOCAL lock_timeout = '10s';") and BODY.strip().endswith("COMMIT;")
