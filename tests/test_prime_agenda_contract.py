"""The work agenda's contract outside its rules (issue #5158): registry, channels, table, grants."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from orion.schemas import agenda
from orion.schemas.registry import resolve
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

REPO = Path(__file__).resolve().parents[1]
MIGRATION = (REPO / "services/orion-sql-db/manual_migration_prime_agenda_v1.sql").read_text()
SHAPES = [c for c in vars(agenda).values() if isinstance(c, type) and issubclass(c, BaseModel) and c.__module__ == agenda.__name__
          and not c.__name__.startswith("_")]


def _code(name: str) -> str:
    return "\n".join(x for x in (REPO / "scripts/sql" / name).read_text().splitlines() if not x.startswith("--"))


@pytest.mark.parametrize("shape", SHAPES, ids=lambda c: c.__name__)
def test_every_shape_is_registered_and_ignores_a_field_it_does_not_know(shape):
    assert resolve(shape.__name__) is shape and shape.model_config["extra"] == "ignore"


def test_the_two_channels_are_in_the_catalog_as_the_schema_names_them():
    by_name = {c["name"]: c for c in yaml.safe_load((REPO / "orion/bus/channels.yaml").read_text())["channels"]}
    for name, kind, shape, makes, reads in (
            (agenda.EXPLORATION_FINDING_CHANNEL, agenda.EXPLORATION_FINDING_KIND, "ExplorationFindingStoredV1", "orion-explorer", {"orion-mind"}),
            (agenda.PRIME_AGENDA_CHANNEL, agenda.PRIME_AGENDA_KIND, "PrimeAgendaChangedV1", "orion-mind", {"orion-durable-runs", "orion-explorer"})):
        row = by_name[name]
        assert (row["schema_id"], row["message_kind"], row["producer_services"]) == (shape, kind, [makes])
        assert set(row["consumer_services"]) == reads


def test_the_migration_is_one_the_post_pull_step_may_apply_by_itself():
    assert auto_apply_refusals(MIGRATION, set()) == []
    assert all(s in str(parse_required_by(MIGRATION)) for s in ("orion-durable-runs", "orion-mind"))


def test_the_table_holds_every_field_of_an_item_but_the_refs_only_the_rules_use():
    body = re.search(r"CREATE TABLE IF NOT EXISTS prime_agenda_item \((.*?)\n\);", MIGRATION, re.S).group(1)
    cols = {m.group(1): m.group(2) for m in re.finditer(r"^    (\w+) (.+?),?$", body, re.M)}
    assert set(cols) == set(agenda.AgendaItemV1.model_fields) - {"linked_refs"} | {"stored_at"}
    for name, f in agenda.AgendaItemV1.model_fields.items():
        if name in cols and name != "item_id":
            assert ("NOT NULL" in cols[name]) == (type(None) not in getattr(f.annotation, "__args__", ())), name


def test_the_grants_are_the_registrys_and_orion_reads_only():
    service = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())["services"]["orion-durable-runs"]
    want = next(set(t["privileges"]) for t in service["tables"] if t["name"] == "public.prime_agenda_item")
    behind = ["public.exploration_finding", "public.scout_look"]      # what the chronicle reads behind a finding on the agenda
    assert set(behind) <= set(service["reads"])
    got = re.findall(r"^GRANT ([A-Z, ]+) ON (public\.\w+) TO (\w+);$", _code("2026-12-16_grant_orion_durable_runs_prime_agenda.sql"), re.M)
    assert [(set(p.split(", ")), t, r) for p, t, r in got] == [
        ({"SELECT"}, behind[0], "orion_durable_runs"), (want, "public.prime_agenda_item", "orion_durable_runs"),
        ({"SELECT"}, behind[1], "orion_durable_runs")]
    read = re.findall(r"^GRANT (.+);$", _code("2026-12-16_grant_orion_readonly_prime_agenda.sql"), re.M)
    assert read == ["SELECT ON public.prime_agenda_item TO orion_readonly"]


def test_the_table_orion_may_read_has_no_column_that_is_hidden_from_them():
    """The names come from the live blind check itself, so a name added there is checked here."""
    hidden = set()
    for node in ast.walk(ast.parse((REPO / "scripts/check_orion_readonly_blind_live.py").read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "c.column_name IN (" in node.value:
            hidden |= {x for group in re.findall(r"c\.column_name IN \(([^)]*)\)", node.value) for x in re.findall(r"'(\w+)'", group)}
    assert "arm" in hidden
    from scripts.check_orion_readonly_blind_live import BLIND_WINDOWS, MODE_WINDOWS
    hidden |= {w[2] for w in MODE_WINDOWS} | {w[0].rsplit(".", 1)[1] for w in BLIND_WINDOWS}
    assert {"mode", "picked_by", "reach", "shuffled"} <= hidden
    assert not hidden & {c for c in re.findall(r"^    (\w+) ", MIGRATION, re.M)}
