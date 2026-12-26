"""Unit tests for orion.experience_graph.refs (Layer A2 / R21)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from orion import refs as base_refs
from orion.experience_graph.refs import (
    ExperienceRef,
    KIND_SPECS,
    RefResolverRegistry,
    canonicalize_ref,
    format_ref,
    kind_spec,
    known_kinds,
    parse_ref,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _extract_repo_table_columns() -> dict[str, set[str]]:
    """Collect real table -> column sets from SQL migrations and SQLAlchemy models in this repo."""
    tables: dict[str, set[str]] = {}

    sql_dirs = [
        REPO_ROOT / "services" / "orion-sql-db",
        REPO_ROOT / "orion" / "core" / "storage" / "sql",
    ]
    create_re = re.compile(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:public\.)?([a-z_][a-z0-9_]*)\s*\((.*?)\)\s*;",
        re.IGNORECASE | re.DOTALL,
    )
    alter_add_re = re.compile(
        r"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:public\.)?([a-z_][a-z0-9_]*)\s+ADD\s+COLUMN\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-z_][a-z0-9_]*)",
        re.IGNORECASE,
    )
    skip_starts = {"primary", "foreign", "unique", "check", "constraint", "exclude"}

    for d in sql_dirs:
        if not d.exists():
            continue
        for path in sorted(d.glob("*.sql")):
            raw = "\n".join(
                line.split("--", 1)[0] for line in path.read_text(encoding="utf-8").splitlines()
            )
            for tbl, body in create_re.findall(raw):
                cols = tables.setdefault(tbl.lower(), set())
                for line in body.splitlines():
                    cleaned = line.strip().lstrip(",")
                    if not cleaned:
                        continue
                    first = cleaned.split()[0].strip('"').lower()
                    if first and first not in skip_starts and re.fullmatch(r"[a-z_][a-z0-9_]*", first):
                        cols.add(first)
            for tbl, col in alter_add_re.findall(raw):
                tables.setdefault(tbl.lower(), set()).add(col.lower())

    models_dir = REPO_ROOT / "services" / "orion-sql-writer" / "app" / "models"
    if models_dir.exists():
        for path in sorted(models_dir.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                tablename: str | None = None
                cols_found: set[str] = set()
                for item in node.body:
                    if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                        target = item.targets[0].id
                        if target == "__tablename__" and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                            tablename = item.value.value.lower()
                        elif isinstance(item.value, ast.Call):
                            fn_name = getattr(item.value.func, "id", None) or getattr(item.value.func, "attr", None)
                            if fn_name in {"Column", "mapped_column"}:
                                cols_found.add(target.lower())
                if tablename:
                    tables.setdefault(tablename, set()).update(cols_found)

    return tables


def test_known_kinds_covers_temporal_sources_and_honest_non_experience_nodes():
    kinds = known_kinds()
    for expected in (
        "memory_episode",
        "chat_turn",
        "reading_turn",
        "dream_day",
        "curiosity_run",
        "reading_concept",
        "referent",
        "concept",
        "prior",
        "act",
        "arc",
        "person",
        "prime_concern",
        "memory_crystallization",
        "body_state",
        "pursuit",
    ):
        assert expected in kinds

    # Unbuilt Layer C4 kind stays out of KIND_SPECS until a real store exists
    assert "thought_episode" not in kinds

    assert kind_spec("memory_episode").is_experience is True
    assert kind_spec("reading_concept").is_experience is False
    assert kind_spec("act").store == "grammar_acts"
    assert kind_spec("act").id_column == "act_id"
    assert kind_spec("arc").store == "temporal_self_arc"
    assert kind_spec("arc").id_column == "arc_id"
    assert kind_spec("body_state").store == "physiology_state"
    assert kind_spec("body_state").id_column == "tick_id"
    assert kind_spec("reading_concept").store == "world_pulse_read_seed"
    assert kind_spec("reading_concept").id_column is None
    assert kind_spec("reading_concept").storage_kind == "postgres_jsonb"
    assert kind_spec("prior").store == "curiosity_run_outcomes"
    assert kind_spec("prior").id_column is None
    assert kind_spec("prior").storage_kind == "postgres_jsonb"
    assert kind_spec("concept").store is None
    assert kind_spec("concept").id_column is None
    assert kind_spec("concept").storage_kind == "graph_node"
    assert kind_spec("prime_concern").store is None
    assert kind_spec("prime_concern").id_column is None
    assert kind_spec("prime_concern").storage_kind == "redis"


def test_every_declared_postgres_store_and_column_exists_in_repo_schema():
    """Guard against Q4 drift: zero nonexistent (table, id_column) pairs in KIND_SPECS."""
    schema = _extract_repo_table_columns()
    for kind, spec in sorted(KIND_SPECS.items()):
        if spec.storage_kind == "postgres":
            assert spec.store is not None and spec.id_column is not None, f"{kind}: postgres kind missing store/id_column"
            assert spec.store in schema, f"{kind}: declared Postgres table {spec.store!r} not found in repo migrations/models"
            assert spec.id_column in schema[spec.store], (
                f"{kind}: declared column {spec.store}.{spec.id_column} not found in repo schema "
                f"(known columns: {sorted(schema[spec.store])})"
            )
        elif spec.storage_kind == "postgres_jsonb":
            assert spec.store is not None, f"{kind}: postgres_jsonb kind must name its host table"
            assert spec.store in schema, f"{kind}: host table {spec.store!r} not found in repo migrations/models"
            assert spec.id_column is None, f"{kind}: postgres_jsonb kind must not claim a fake SQL id_column"
        else:
            assert spec.storage_kind in {"redis", "graph_node"}
            assert spec.store is None and spec.id_column is None, (
                f"{kind}: non-SQL kind ({spec.storage_kind}) must declare store=None and id_column=None"
            )


def test_canonicalize_and_parse_ref_handles_aliases_and_r21_legacy_ids():
    # Standard kind:id
    assert canonicalize_ref("memory_episode:mem-1") == "memory_episode:mem-1"
    assert canonicalize_ref("experience:chat_turn:turn-42") == "chat_turn:turn-42"
    # Base aliases from orion.refs.REF_KIND_ALIASES
    assert canonicalize_ref("episode_memory:mem-1") == "memory_episode:mem-1"
    assert canonicalize_ref("chat_prompt:turn-42") == "chat_turn:turn-42"
    assert canonicalize_ref("chat_response:turn-43") == "chat_turn:turn-43"
    # Extra aliases in experience_graph
    assert canonicalize_ref("episode_memory_referent:n-7") == "referent:n-7"
    assert canonicalize_ref("curiosity_prior:p-3") == "prior:p-3"
    assert canonicalize_ref("entity:e-9") == "referent:e-9"

    # R21 legacy substrate ids stay valid as aliases
    assert canonicalize_ref("fenced|entity|referent-abc123") == "referent:abc123"
    assert canonicalize_ref("concept|orion|world_pulse|label:Active Inference!") == "reading_concept:active-inference"
    assert canonicalize_ref("concept|world||label:Bayesian Surprise") == "concept:bayesian-surprise"

    parsed = parse_ref("fenced|entity|referent-abc123", require_known_kind=True)
    assert parsed == ExperienceRef(kind="referent", id="abc123")
    assert str(parsed) == "referent:abc123"

    # RefV1 from orion.refs composes cleanly
    act_id = "act_0123456789abcdef01234567"
    assert canonicalize_ref(base_refs.RefV1(kind="act", id=act_id)) == f"act:{act_id}"


def test_parse_and_format_ref_rejects_malformed_or_unknown():
    assert canonicalize_ref("") is None
    assert canonicalize_ref("no-colon") is None
    assert canonicalize_ref("memory_episode:") is None
    assert canonicalize_ref(":only-id") is None
    assert canonicalize_ref("memory_episode:has space") is None
    assert canonicalize_ref("concept|orion|world_pulse|label:!!!") is None

    # Unknown kind allowed when require_known_kind=False, rejected when True
    assert parse_ref("mystery_kind:x1", require_known_kind=False) == ExperienceRef("mystery_kind", "x1")
    assert parse_ref("mystery_kind:x1", require_known_kind=True) is None
    assert parse_ref("thought_episode:ep-1", require_known_kind=True) is None

    assert format_ref("act", "act-1", require_known_kind=True) == "act:act-1"
    with pytest.raises(ValueError):
        format_ref("", "act-1")
    with pytest.raises(ValueError):
        format_ref("mystery_kind", "x1", require_known_kind=True)


def test_resolver_registry_resolves_any_two_refs_and_delegates_to_base_refs():
    experiences = {
        "memory_episode:mem-1": {"event_id": "memory_episode:mem-1", "summary": "remembered owls"},
        "reading_turn:r-9": {"event_id": "reading_turn:r-9", "summary": "read about owls"},
    }
    referents = {"owl-node": {"node_id": "owl-node", "name": "owl"}}
    act_id = "act_0123456789abcdef01234567"
    arc_id = "0123456789abcdef"

    def fake_get_json(url: str):
        if f"/acts/{act_id}" in url:
            return {"act_id": act_id, "verb": "make", "actor": "curiosity"}
        if f"/temporal-self/arcs/{arc_id}" in url:
            return {"arc_id": arc_id, "title": "owls"}
        raise KeyError(url)

    reg = RefResolverRegistry(
        resolvers={"referent": lambda ident: referents.get(ident)},
        experience_resolver=lambda ref_str: experiences.get(ref_str),
        durable_runs_base_url="http://durable-runs.test",
        durable_runs_get_json=fake_get_json,
    )

    assert reg.has_resolver("memory_episode") is True
    assert reg.has_resolver("referent") is True
    assert reg.has_resolver("act") is True
    assert reg.has_resolver("arc") is True
    assert reg.has_resolver("person") is False

    # Any two refs resolve through one resolver (A2 check), including base & R21 legacy aliases
    r1, r2 = reg.resolve_pair("episode_memory:mem-1", "fenced|entity|referent-owl-node")
    assert r1.ok and r1.ref == ExperienceRef("memory_episode", "mem-1")
    assert r1.alias_from == "episode_memory:mem-1"
    assert r1.store == "temporal_self_event"
    assert r2.ok and r2.ref == ExperienceRef("referent", "owl-node")
    assert r2.alias_from == "fenced|entity|referent-owl-node"
    assert r2.data["name"] == "owl"

    # Base arc/act delegation through orion.refs.resolve
    act_res, arc_res = reg.resolve_pair(f"act:{act_id}", f"arc:{arc_id}")
    assert act_res.ok and act_res.data["act_id"] == act_id
    assert arc_res.ok and arc_res.data["arc_id"] == arc_id

    # Non-SQL kind reports honest storage_kind when unregistered
    redis_res = reg.resolve("prime_concern:c-1")
    assert not redis_res.ok and redis_res.store == "redis"

    # Unregistered, missing, invalid, and raising resolvers never return ok=True
    missing = reg.resolve("referent:not-there")
    assert not missing.ok and "not found" in (missing.error or "")

    unreg = reg.resolve("person:juniper")
    assert not unreg.ok and "no resolver" in (unreg.error or "")

    bad = reg.resolve("not a ref")
    assert not bad.ok and bad.ref is None

    def exploding(_ident: str):
        raise RuntimeError("db down")

    reg.register("person", exploding)
    err = reg.resolve("person:juniper")
    assert not err.ok and "RuntimeError" in (err.error or "")

    with pytest.raises(ValueError):
        reg.register("not_a_known_kind", lambda _i: None)
