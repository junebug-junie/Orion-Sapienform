from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "scripts" / "rebuild_affected_services.py"


def _resolve(paths: list[str], repo_root: Path, host: str | None = None) -> dict:
    cmd = [
        sys.executable,
        str(MODULE),
        "--paths",
        *paths,
        "--json",
        "--repo-root",
        str(repo_root),
    ]
    if host:
        cmd.extend(["--host", host])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture
def mini_repo(tmp_path: Path) -> Path:
    """Minimal repo skeleton for path-rule unit tests (no full import index)."""
    root = tmp_path / "repo"
    (root / "services" / "orion-actions").mkdir(parents=True)
    (root / "services" / "orion-actions" / "docker-compose.yml").write_text("services: {}\n")
    (root / "scripts").mkdir()
    (root / "scripts" / "rebuild_affected_services.py").write_text("# stub\n")
    shutil_copy_mapping(root)
    return root


def shutil_copy_mapping(root: Path) -> None:
    mapping_src = ROOT / "scripts" / "service_rebuild_paths.yaml"
    (root / "scripts" / "service_rebuild_paths.yaml").write_text(
        mapping_src.read_text(encoding="utf-8"), encoding="utf-8"
    )


def test_direct_service_path(mini_repo: Path) -> None:
    payload = _resolve(["services/orion-actions/app/main.py"], mini_repo)
    assert payload["services"] == ["orion-actions"]


def test_orion_curiosity_import_closure() -> None:
    payload = _resolve(["orion/curiosity/worldview.py"], ROOT)
    assert "orion-hub" in payload["services"]
    assert "orion-harness-governor" in payload["services"]


def test_channel_catalog_rebuilds_only_the_graph_writer() -> None:
    """2026-12-24: the bus mirror ran an 8-day-old catalog, so a new reply channel was never folded."""
    payload = _resolve(["orion/bus/channels.yaml"], ROOT, host="athena")
    assert payload["services"] == ["orion-bus-mirror"], payload["reasons"]
    assert "orion/bus/channels.yaml" not in payload["skipped"]
    # The mirror runs only on athena.
    other = _resolve(["orion/bus/channels.yaml"], ROOT, host="circe")
    assert other["services"] == []
    assert other["host_filtered_out"] == ["orion-bus-mirror"]


def test_any_orion_package_fans_out_through_the_import_graph() -> None:
    """The old orion_import_packages allowlist (curiosity only) is gone."""
    payload = _resolve(["orion/graph/analytics.py"], ROOT, host="athena")
    assert "orion/graph/analytics.py" not in payload["skipped"]
    assert payload["reasons"]["orion/graph/analytics.py"].startswith("orion.graph.analytics (module)")


def test_pr2684_shared_code_rebuilds_its_importers() -> None:
    """#2684 changed only orion/situational + orion/schemas and rebuilt nothing."""
    paths = [
        "orion/situational/perception_reader.py",
        "orion/schemas/situation.py",
        "orion/situational/tests/test_street_summary.py",
        "docs/superpowers/pr-reports/2026-10-15-walkway-street-into-mind-pr.md",
    ]
    payload = _resolve(paths, ROOT, host="athena")
    assert "orion-cortex-exec" in payload["services"], payload["reasons"]
    assert "orion-hub" in payload["services"], payload["reasons"]
    # Importers only -- not the 60+ COPY-orion fleet.
    assert len(payload["services"]) < 10, payload["services"]
    assert "orion/schemas/situation.py" not in payload["skipped"]


def test_a_service_whose_only_change_is_a_test_is_not_rebuilt() -> None:
    """2026-12-24: one cortex-exec test file (PR #5865) restarted cortex-exec and cortex-orch."""
    paths = [
        "services/orion-cortex-exec/tests/test_lived_relevance_evals.py",
        "services/orion-hub/tests/fixtures/prime_agenda_state.json",
        "services/orion-hub/evals/conftest.py",
    ]
    payload = _resolve(paths, ROOT, host="athena")
    assert payload["services"] == []
    for path in paths:
        assert payload["reasons"][path] == "service tests (no auto rebuild)"
    # Real code next to it still rebuilds.
    assert "orion-cortex-exec" in _resolve([*paths, "services/orion-cortex-exec/app/main.py"], ROOT, host="athena")["services"]


def test_the_plan_names_services_whose_tests_alone_changed(tmp_path: Path, monkeypatch, capsys) -> None:
    note = tmp_path / "note"
    monkeypatch.setenv("ORION_PLAN_TESTS_ONLY_FILE", str(note))
    paths = ["services/orion-recall/tests/test_x.py", "services/orion-mind/tests/test_x.py", "services/orion-mind/app/main.py"]
    assert _module().main(["--plan", "--repo-root", str(ROOT), "--host", "athena", "--paths", *paths]) == 0
    planned = [ln.split("\t")[0] for ln in capsys.readouterr().out.splitlines()]
    assert "orion-mind" in planned and "orion-recall" not in planned
    assert note.read_text() == "orion-recall"


def test_the_tests_only_note_leaves_out_other_hosts_and_never_stops_the_plan(monkeypatch, tmp_path: Path, capsys) -> None:
    mod, note = _module(), tmp_path / "note"
    excluded = sorted(s for s in mod._load_excludes(ROOT) if (ROOT / "services" / s / "tests").is_dir())
    assert excluded
    plan = ["--plan", "--repo-root", str(ROOT), "--host", "athena", "--paths"]
    monkeypatch.setenv("ORION_PLAN_TESTS_ONLY_FILE", str(note))
    assert mod.main([*plan, *(f"services/{s}/tests/test_x.py" for s in excluded)]) == 0
    assert note.read_text() == ""
    capsys.readouterr()
    monkeypatch.setenv("ORION_PLAN_TESTS_ONLY_FILE", str(tmp_path))   # a folder: the write fails
    assert mod.main([*plan, "services/orion-recall/tests/test_x.py", "services/orion-mind/app/main.py"]) == 0
    out = capsys.readouterr()
    assert "orion-mind\t" in out.out and "no tests-only note" in out.err


def test_another_services_folder_copy_does_not_count_its_tests(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    for name, copy in (("a", "services/a"), ("b", "services/a"), ("c", "services/c/tests")):
        folder = root / "services" / name
        folder.mkdir(parents=True)
        (folder / "docker-compose.yml").write_text(
            f"services:\n  {name}:\n    build:\n      context: ../..\n      dockerfile: services/{name}/Dockerfile\n"
        )
        (folder / "Dockerfile").write_text(f"FROM x\nCOPY {copy} /app\n")
    assert _resolve(["services/a/app/main.py"], root)["services"] == ["a", "b"]
    assert _resolve(["services/a/tests/test_x.py"], root)["services"] == []
    # An image that copies the tests by name gets them.
    assert _resolve(["services/c/tests/test_x.py"], root)["services"] == ["c"]


def _tests_paths(source: str) -> set[str]:
    """Every tests path the code names in a string or a `/` chain, or imports. Docstrings and comments do not count.

    A path it cannot follow to a file comes back as its last known folder, so that folder has to be listed."""
    tree = ast.parse(source)
    done = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    found = set()

    def add(text: str) -> None:
        parts = [p for p in text.split("/") if p]
        if "tests" in parts:
            parts = parts[parts.index("tests"):]
            found.add("/".join(parts[:parts.index("?")] if "?" in parts else parts))

    for node in ast.walk(tree):   # outermost first, so a chain is read whole before its parts
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and id(node) not in done:
            parts, left = [], node
            while isinstance(left, ast.BinOp) and isinstance(left.op, ast.Div):
                done |= {id(left), id(left.right)}
                parts.append(left.right.value if isinstance(left.right, ast.Constant) else "?")
                left = left.left
            add("/".join(map(str, reversed(parts))))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in done:
            add(node.value)
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for name in names:
            add(name.replace(".", "/"))
    return found


def _config_tests_paths(text: str) -> set[str]:
    """The tests paths a settings, compose or shell file names. Comments do not count."""
    lines = [re.sub(r"(?:^|\s)#.*", "", line) for line in text.splitlines()]
    found = re.findall(r"(?:(?<![^\s\"'=:/])(?=tests/)|(?<=[=/])(?=tests(?:[:\s\"']|$)))(tests[^\s\"':,;$]*)", "\n".join(lines))
    return {p.rstrip("/") for p in found}


def test_the_tests_reader_check_sees_a_reader() -> None:
    assert _config_tests_paths("FIXTURES=tests/fixtures/x.json") == {"tests/fixtures/x.json"}
    assert _config_tests_paths('  path: "app/tests/x.json"') == {"tests/x.json"}
    assert _config_tests_paths("  - ./tests:/app/x") == _config_tests_paths("DIR=tests") == {"tests"}
    assert not _config_tests_paths('test-paths: ["tests"]\n  tests: [not_null]')
    assert not _config_tests_paths("# tests/x\ngpu: 1  # see tests/test_x.py\nn: contests/x")
    assert _tests_paths('p = root / "tests" / "x.json"') == {"tests/x.json"}
    assert _tests_paths('p = Path(f).parents[2] / "tests" / name') == {"tests"}
    assert _tests_paths('p = open("tests/fixtures/x.json")') == {"tests/fixtures/x.json"}
    assert _tests_paths('p = Path(root, "tests", "x.json")') == {"tests"}
    assert _tests_paths("from tests.pool import x") == {"tests/pool"}
    assert not _tests_paths('"""See tests/test_x.py."""\n# tests/x\nn = "contests"')


def test_every_service_that_reads_its_tests_live_is_listed() -> None:
    """The planner skips service tests because no running service reads them. This keeps that true."""
    listed = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text())["service_tests_read_live"]
    readers = set()
    config = {".yaml", ".yml", ".toml", ".sh", ".env_example"}
    for path in (ROOT / "services").glob("*/**/*"):
        rel = path.relative_to(ROOT)
        kind = path.suffix or path.name
        if kind != ".py" and kind not in config or {"tests", "evals", "node_modules", ".venv"} & set(rel.parts):
            continue
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        named = _tests_paths(text) if kind == ".py" else _config_tests_paths(text)
        readers |= {f"services/{rel.parts[1]}/{p}" for p in named}
    assert readers == set(listed)
    assert all((ROOT / p).exists() for p in listed)
    assert _resolve(listed, ROOT, host="athena")["services"] == ["orion-world-pulse"]
    other = "services/orion-world-pulse/tests/fixtures/sample_rss.xml"
    assert _resolve([other], ROOT, host="athena")["services"] == []


@pytest.mark.parametrize("line", ["FIXTURES=tests/data/x.json", "DIR=tests/data", "DIR=/app/tests"])
def test_listing_what_the_config_scan_finds_makes_the_planner_rebuild(tmp_path: Path, monkeypatch, line: str) -> None:
    mod, root = _module(), tmp_path / "repo"
    (root / "services" / "a").mkdir(parents=True)
    (root / "services" / "a" / "docker-compose.yml").write_text("services:\n  a:\n    image: x\n")
    changed = ["services/a/tests/data/x.json"]
    mapping = tmp_path / "paths.yaml"
    monkeypatch.setattr(mod, "_MAPPING_PATH", mapping)
    mapping.write_text("service_tests_read_live: []\n")
    assert mod.resolve_affected_services(changed, root).services == []
    [found] = _config_tests_paths(line)
    mapping.write_text(f"service_tests_read_live: [services/a/{found}]\n")
    assert mod.resolve_affected_services(changed, root).services == ["a"]


def test_orion_tests_select_nothing() -> None:
    paths = [
        "orion/situational/tests/test_street_summary.py",
        "orion/core/bus/tests/test_anything.py",
        "orion/curiosity/test_loose_file.py",
        "orion/curiosity/conftest.py",
    ]
    payload = _resolve(paths, ROOT, host="athena")
    assert payload["services"] == []
    for path in paths:
        assert payload["reasons"][path] == "orion package tests (no auto rebuild)"


def test_orion_markdown_selects_nothing() -> None:
    payload = _resolve(["orion/curiosity/README.md"], ROOT, host="athena")
    assert payload["services"] == []


def _orion_graph_repo(root: Path) -> None:
    """orion.schemas.alpha <- orion.hubmod <- orion.farmod; one service per edge.

    NOTE: the classifier always reads the REAL scripts/service_rebuild_paths.yaml
    (not one under --repo-root). These synthetic tests rely on its
    contract_paths (orion/bus/, orion/schemas/), orion_import_hops: 1 and the
    orion.schemas.registry barrier; changing those keys changes their meaning.
    """
    files = {
        "orion/__init__.py": "",
        "orion/schemas/__init__.py": "",
        "orion/schemas/alpha.py": "X = 1\n",
        "orion/schemas/beta.py": "Y = 1\n",
        "orion/schemas/gamma.json": "{}\n",
        "orion/hubmod/__init__.py": "",
        "orion/hubmod/core.py": "from orion.schemas.alpha import X\n",
        "orion/hubmod/rel.py": "from ..schemas import beta\n",
        "orion/farmod/__init__.py": "from orion.hubmod.core import X\n",
        "orion/datapkg/__init__.py": "",
        "orion/datapkg/loader.py": "LOADER = 1\n",
        "orion/datapkg/prompts/thing.j2": "hi\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    imports = {
        "svc-direct": "from orion.schemas.alpha import X\n",
        "svc-one-hop": "import orion.hubmod.core\n",
        "svc-two-hops": "from orion.farmod import X\n",
        "svc-other-schema": "from orion.schemas import beta\n",
        "svc-rel-hop": "from orion.hubmod import rel\n",
        "svc-loader": "from orion.datapkg.loader import LOADER\n",
        "svc-evals-only": None,
    }
    for name, text in imports.items():
        svc = root / "services" / name
        (svc / "app").mkdir(parents=True)
        (svc / "docker-compose.yml").write_text("services: {}\n")
        (svc / "Dockerfile").write_text("FROM python:3.12\nCOPY orion /app/orion\n")
        if text is not None:
            (svc / "app" / "main.py").write_text(text)
    evals = root / "services" / "svc-evals-only"
    (evals / "evals").mkdir()
    (evals / "evals" / "run_eval.py").write_text("from orion.schemas.alpha import X\n")
    (evals / "tests").mkdir()
    (evals / "tests" / "test_x.py").write_text("from orion.schemas.alpha import X\n")


def test_schema_module_selects_only_its_importers(mini_repo: Path) -> None:
    _orion_graph_repo(mini_repo)
    payload = _resolve(["orion/schemas/alpha.py"], mini_repo, host="athena")
    # Direct importer + importer of a module that imports it (one hop).
    # Not two hops, not a sibling schema's importer, not evals/tests-only.
    assert payload["services"] == ["svc-direct", "svc-one-hop"], payload["reasons"]


def test_own_package_closure_then_one_hop_and_registry_barrier(mini_repo: Path) -> None:
    """A package is one unit (deep intra-package chains count); the schema
    registry is a consumer but never walked through (it reaches every bus
    service via orion.core.bus)."""
    _orion_graph_repo(mini_repo)
    extra = {
        "orion/schemas/delta.py": "from orion.schemas.alpha import X\n",
        "orion/schemas/eps.py": "from orion.schemas.delta import X\n",
        "orion/otherpkg/__init__.py": "",
        "orion/otherpkg/deep.py": "from orion.schemas.eps import X\n",
        "orion/schemas/registry.py": "from orion.schemas.alpha import X\n",
        "orion/core/__init__.py": "",
        "orion/core/bus.py": "import orion.schemas.registry\n",
    }
    for rel, text in extra.items():
        (mini_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (mini_repo / rel).write_text(text)
    for name, text in {
        "svc-deep": "from orion.otherpkg.deep import X\n",
        "svc-registry": "from orion.schemas.registry import X\n",
        "svc-bus": "import orion.core.bus\n",
    }.items():
        svc = mini_repo / "services" / name
        (svc / "app").mkdir(parents=True)
        (svc / "docker-compose.yml").write_text("services: {}\n")
        (svc / "app" / "main.py").write_text(text)
    payload = _resolve(["orion/schemas/alpha.py"], mini_repo, host="athena")
    assert payload["services"] == ["svc-deep", "svc-direct", "svc-one-hop", "svc-registry"], payload["reasons"]


def test_hop_is_closed_inside_the_package_it_lands_in(mini_repo: Path) -> None:
    """pkgb.x imports alpha (the hop); pkgb.y reaches it through pkgb.x. A
    service importing only pkgb.y runs alpha and must rebuild (review finding:
    orion.core.activation_decay <- substrate.activation <- falkor_store)."""
    _orion_graph_repo(mini_repo)
    for rel, text in {
        "orion/pkgb/__init__.py": "",
        "orion/pkgb/x.py": "from orion.schemas.alpha import X\n",
        "orion/pkgb/y.py": "from orion.pkgb.x import X\n",
    }.items():
        (mini_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (mini_repo / rel).write_text(text)
    svc = mini_repo / "services" / "svc-sibling"
    (svc / "app").mkdir(parents=True)
    (svc / "docker-compose.yml").write_text("services: {}\n")
    (svc / "app" / "main.py").write_text("from orion.pkgb.y import X\n")
    payload = _resolve(["orion/schemas/alpha.py"], mini_repo, host="athena")
    assert "svc-sibling" in payload["services"], payload["reasons"]
    assert "svc-two-hops" not in payload["services"]


def test_real_repo_hop_closure_reaches_cortex_exec() -> None:
    payload = _resolve(["orion/core/activation_decay.py"], ROOT, host="athena")
    assert "orion-cortex-exec" in payload["services"], payload["reasons"]


def test_core_data_file_without_reader_entry_does_not_storm() -> None:
    payload = _resolve(["orion/core/storage/sql/some_new_table.sql"], ROOT, host="athena")
    assert payload["services"] == []
    assert "bus core" in payload["reasons"]["orion/core/storage/sql/some_new_table.sql"]


def test_data_reader_entries_can_name_services() -> None:
    payload = _resolve(["orion/core/storage/sql/graphiti_projection.sql"], ROOT, host="athena")
    assert payload["services"] == ["orion-graphiti-adapter"], payload["reasons"]


@pytest.mark.parametrize("path", [
    "orion/person_model/person.py", "orion/schemas/person_model.py", "config/person_model/people.yaml",
])
def test_orions_pronouns_line_rebuilds_both_prompt_builders(path: str) -> None:
    """The governor builds the prompt Orion runs on and Hub records the same one (issue #4211). The import
    graph alone missed Hub for person.py and the governor for the schema."""
    payload = _resolve([path], ROOT, host="athena")
    assert {"orion-harness-governor", "orion-hub"} <= set(payload["services"]), payload["reasons"]


def test_orion_eval_fixtures_and_makefiles_select_nothing() -> None:
    paths = [
        "orion/substrate/evals/fixtures/repair_pressure/grounding_negative.json",
        "orion/autonomy/evals/fixtures/agency_episode_metadata.json",
        "orion/cognition/Makefile",
    ]
    payload = _resolve(paths, ROOT, host="athena")
    assert payload["services"] == []


def test_missing_pyyaml_exits_2_instead_of_dropping_skip_rules() -> None:
    code = (
        "import sys, runpy; sys.modules['yaml'] = None; "
        f"sys.argv = ['x', '--paths', 'orion/bus/channels.yaml', '--list-only']; "
        f"runpy.run_path({str(MODULE)!r}, run_name='__main__')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "PyYAML is required" in proc.stderr
    assert proc.stdout == ""


def test_relative_import_counts_as_an_edge(mini_repo: Path) -> None:
    _orion_graph_repo(mini_repo)
    payload = _resolve(["orion/schemas/beta.py"], mini_repo, host="athena")
    assert payload["services"] == ["svc-other-schema", "svc-rel-hop"], payload["reasons"]


def test_package_init_change_reaches_every_submodule_importer(mini_repo: Path) -> None:
    _orion_graph_repo(mini_repo)
    payload = _resolve(["orion/hubmod/__init__.py"], mini_repo, host="athena")
    # farmod imports orion.hubmod.core, which runs orion/hubmod/__init__.py: one hop.
    assert payload["services"] == ["svc-one-hop", "svc-rel-hop", "svc-two-hops"], payload["reasons"]


def test_data_file_maps_to_its_top_level_package(mini_repo: Path) -> None:
    _orion_graph_repo(mini_repo)
    payload = _resolve(["orion/datapkg/prompts/thing.j2"], mini_repo, host="athena")
    assert payload["services"] == ["svc-loader"], payload["reasons"]


def test_unresolvable_contract_data_file_falls_back_to_copy_orion_fleet(mini_repo: Path) -> None:
    _orion_graph_repo(mini_repo)
    proc = subprocess.run(
        [sys.executable, str(MODULE), "--paths", "orion/schemas/gamma.json", "--json",
         "--repo-root", str(mini_repo), "--host", "athena"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert len(payload["services"]) == 7
    assert "readers unresolvable" in proc.stderr


def test_recall_profiles_rebuild_their_cross_package_readers() -> None:
    payload = _resolve(["orion/recall/profiles/chat.general.v1.yaml"], ROOT, host="athena")
    assert "orion-cortex-exec" in payload["services"], payload["reasons"]


def test_dot_prefixed_paths_are_not_mangled() -> None:
    payload = _resolve([".github/workflows/x.yml", "./.env"], ROOT, host="athena")
    assert payload["services"] == []
    assert payload["reasons"][".github/workflows/x.yml"] == "under .github (no auto rebuild)"
    assert ".env" in payload["reasons"]


def test_exclude_services_respected(mini_repo: Path) -> None:
    excludes = ROOT / "mesh-utilities" / "common" / "exclude_services.txt"
    (mini_repo / "mesh-utilities" / "common").mkdir(parents=True)
    (mini_repo / "mesh-utilities" / "common" / "exclude_services.txt").write_text(
        "orion-actions\n", encoding="utf-8"
    )
    payload = _resolve(["services/orion-actions/app/main.py"], mini_repo)
    assert payload["services"] == []


def test_actual_pull_scope() -> None:
    """Atlas graph pull: direct touches plus the catalog's one reader (no bus blast, no graph fan-out)."""
    paths = [
        "orion/bus/channels.yaml",
        "orion/graph/analytics.py",
        "services/orion-embodiment/app/worker.py",
        "services/orion-hub/scripts/concept_atlas_routes.py",
        "services/orion-social-memory/app/main.py",
        "services/orion-ai-town/scripts/generate_descriptions.py",
    ]
    payload = _resolve(paths, ROOT)
    assert payload["services"] == ["orion-bus-mirror", "orion-embodiment", "orion-hub", "orion-social-memory"]


def test_circe_host_allowlist_rebuilds_ai_town() -> None:
    payload = _resolve(["services/orion-ai-town/scripts/generate_descriptions.py"], ROOT, host="circe")
    assert payload["services"] == ["orion-ai-town"]
    assert payload["mesh_host"] == "circe"


def test_circe_host_allowlist_skips_athena_services() -> None:
    paths = [
        "services/orion-embodiment/app/worker.py",
        "services/orion-hub/scripts/concept_atlas_routes.py",
        "services/orion-ai-town/scripts/generate_descriptions.py",
    ]
    payload = _resolve(paths, ROOT, host="circe")
    assert payload["services"] == ["orion-ai-town"]
    assert "orion-hub" in payload["host_filtered_out"]
    assert "orion-embodiment" in payload["host_filtered_out"]


def test_athena_has_no_host_allowlist_by_default() -> None:
    payload = _resolve(["services/orion-ai-town/scripts/generate_descriptions.py"], ROOT, host="athena")
    assert payload["services"] == []
    assert payload["host_allowlist"] == []


def test_root_tests_skipped() -> None:
    payload = _resolve(["tests/test_curiosity_worldview.py"], ROOT)
    assert payload["services"] == []
    assert "tests/test_curiosity_worldview.py" in payload["skipped"]


def test_sample_pull_diff(mini_repo: Path) -> None:
    """Keep exact fan-out assertions on an explicit import graph, not growing ROOT."""
    (mini_repo / "orion/curiosity").mkdir(parents=True)
    (mini_repo / "orion/curiosity/worldview.py").write_text("# changed package\n")
    for name in ("orion-cortex-exec", "orion-hub", "orion-harness-governor"):
        service = mini_repo / "services" / name
        service.mkdir()
        (service / "docker-compose.yml").write_text("services: {}\n")
        (service / "consumer.py").write_text("import orion.curiosity.worldview\n")
    payload = _resolve(
        [
            "orion/curiosity/worldview.py",
            "services/orion-actions/app/main.py",
            "tests/test_curiosity_worldview.py",
        ],
        mini_repo,
    )
    services = set(payload["services"])
    assert services == {"orion-actions", "orion-cortex-exec", "orion-hub", "orion-harness-governor"}


def test_unmapped_script_skipped(mini_repo: Path) -> None:
    payload = _resolve(["scripts/agent_board.py"], mini_repo)
    assert payload["services"] == []
    assert "scripts/agent_board.py" in payload["skipped"]
    assert "no script_services mapping" in payload["reasons"]["scripts/agent_board.py"]


def test_script_mapping(mini_repo: Path) -> None:
    payload = _resolve(["scripts/smoke_llm_gateway_routes.py"], mini_repo)
    # mini_repo only has orion-actions; unknown mapped services are ignored.
    assert payload["services"] == []


def test_script_mapping_real_repo() -> None:
    payload = _resolve(["scripts/smoke_llm_gateway_routes.py"], ROOT)
    assert "orion-llm-gateway" in payload["services"]
    assert "orion-hub" in payload["services"]


@pytest.mark.parametrize("path", ["orion/dig/__main__.py", "orion/body_atlas/names.py", "orion/self_inventory.py", "orion/wonder/mcp_server.py"])
def test_cli_packages_orion_runs_in_the_harness_rebuild_it(path: str) -> None:
    # No service imports these; Orion runs them through Bash in the harness. PR #2951 rebuilt nothing.
    # Wonder hands are the same shape: `python3 -P -m orion.wonder.mcp_server`.
    assert "orion-harness-governor" in _resolve([path], ROOT)["services"]


def test_resolve_base_ref_prefers_orig_head(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "a.txt").write_text("1", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "one"], cwd=repo, check=True)
    first = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a.txt").write_text("2", encoding="utf-8")
    subprocess.run(["git", "commit", "-aq", "-m", "two"], cwd=repo, check=True)
    subprocess.run(["git", "update-ref", "ORIG_HEAD", first], cwd=repo, check=True)

    proc = subprocess.run(
        [sys.executable, str(MODULE), "--base", "ORIG_HEAD", "--repo-root", str(repo), "--list-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_athena_pull_never_rebuilds_hecate_vllm_worker() -> None:
    payload = _resolve([
        "services/orion-vllm-host/app/main.py",
        "services/orion-vllm-host/Dockerfile.sm70",
        "services/orion-vllm-host/docker-compose.yml",
        "config/llm_profiles.yaml",
    ], ROOT, host="athena")
    assert "orion-vllm-host" not in payload["services"]


def test_athena_pull_never_rebuilds_body_runtime() -> None:
    """Hermes-only car body service must stay off athena post-pull rebuilds."""
    payload = _resolve(
        [
            "services/orion-body-runtime/app/serial_protocol.py",
            "services/orion-body-runtime/docker-compose.yml",
            "services/orion-body-runtime/Dockerfile",
        ],
        ROOT,
        host="athena",
    )
    assert "orion-body-runtime" not in payload["services"]


def test_circe_pull_never_rebuilds_body_runtime() -> None:
    """Circe allowlist omits orion-body-runtime; keep it that way."""
    payload = _resolve(
        [
            "services/orion-body-runtime/app/serial_protocol.py",
            "services/orion-ai-town/scripts/generate_descriptions.py",
        ],
        ROOT,
        host="circe",
    )
    assert "orion-body-runtime" not in payload["services"]
    assert "orion-body-runtime" in payload["host_filtered_out"]
    assert "orion-ai-town" in payload["services"]


def test_vllm_worker_requires_explicit_compose_profile() -> None:
    import yaml
    compose = yaml.safe_load((ROOT / "services/orion-vllm-host/docker-compose.yml").read_text())
    assert compose["services"]["vllm-host"]["profiles"] == ["vllm-worker"]


# --- Baked / bind-mounted repo paths (PR #2677 regression) -----------------


def test_pr2677_baked_config_rebuilds_every_image_that_copies_it() -> None:
    """config/vision_zones.yaml is COPY'd into three images; the old classifier
    skipped it as `under config` and rebuilt none of them."""
    payload = _resolve(["config/vision_zones.yaml"], ROOT, host="athena")
    for svc in ("orion-vision-host", "orion-sql-writer", "orion-vision-council"):
        assert svc in payload["services"], payload["reasons"]
    assert "config/vision_zones.yaml" not in payload["skipped"]
    assert "orion-vision-host" not in payload["recreate"]


def test_mounted_repo_config_marks_service_for_recreate() -> None:
    payload = _resolve(["config/vision_frame_router.yaml"], ROOT, host="athena")
    assert "orion-vision-frame-router" in payload["services"]
    assert "orion-vision-frame-router" in payload["recreate"]


def _service(root: Path, name: str, compose: str, dockerfile: str | None = None) -> None:
    svc = root / "services" / name
    svc.mkdir(parents=True, exist_ok=True)
    (svc / "docker-compose.yml").write_text(compose)
    if dockerfile is not None:
        (svc / "Dockerfile").write_text(dockerfile)


def test_dependency_sources_parse_copy_add_and_mounts(mini_repo: Path) -> None:
    _service(
        mini_repo,
        "orion-baker",
        "services:\n"
        "  baker:\n"
        "    build:\n"
        "      context: ../..\n"
        "      dockerfile: services/orion-baker/Dockerfile\n",
        "FROM python:3.12 AS base\n"
        "COPY services/orion-baker/app ./app\n"
        "COPY orion ./orion\n"
        "COPY --chown=1000:1000 config/zones.yaml \\\n"
        "     config/other.yaml /app/config/\n"
        "ADD [\"config/rules/*.yaml\", \"/app/rules/\"]\n"
        "COPY --from=base /opt/thing /opt/thing\n"
        "COPY\tconfig/tabbed.yaml /app/\n"
        "COPY config/a.yaml \\\n"
        "# a comment inside a continuation\n"
        "     /app/a.yaml\n"
        "COPY services/${SVC}/x config/${NAME}.yaml /app/\n"
        "COPY config /app/config\n"
        "COPY . /repo\n",
    )
    _service(
        mini_repo,
        "orion-mounter",
        "services:\n"
        "  mounter:\n"
        "    image: python:3.12\n"
        "    volumes:\n"
        "      - ../../config/router.yaml:/app/config/router.yaml:ro\n"
        "      - ${ORION_HOST_REPO_ROOT:-/mnt/scripts/Orion-Sapienform}/config/corpus:/app/corpus:ro\n"
        "      - ${ORION_HOST_REPO_ROOT:-/mnt/scripts/Orion-Sapienform}/orion:/app/orion\n"
        "      - ${ORION_HOST_REPO_ROOT:-/mnt/scripts/Orion-Sapienform}:/repo:ro\n"
        "      - ${SOME_OTHER_DIR}/x:/x\n"
        "      - named_volume:/data\n"
        "      - type: bind\n"
        "        source: ../../config/long.yaml\n"
        "        target: /app/long.yaml\n",
    )

    def services_for(path: str) -> tuple[list[str], list[str]]:
        payload = _resolve([path], mini_repo, host="athena")
        return payload["services"], payload["recreate"]

    assert services_for("config/zones.yaml") == (["orion-baker"], [])
    assert services_for("config/other.yaml") == (["orion-baker"], [])
    assert services_for("config/rules/a.yaml") == (["orion-baker"], [])
    assert services_for("config/tabbed.yaml") == (["orion-baker"], [])
    assert services_for("config/a.yaml") == (["orion-baker"], [])
    assert services_for("config/router.yaml") == (["orion-mounter"], ["orion-mounter"])
    assert services_for("config/corpus/doc.md") == (["orion-mounter"], ["orion-mounter"])
    assert services_for("config/long.yaml") == (["orion-mounter"], ["orion-mounter"])
    # --from stage copies, whole-repo COPY/mounts and orion/ do not fan out here;
    # orion/ keeps its own narrow import-graph policy.
    assert services_for("config/unrelated.yaml") == ([], [])
    assert services_for("docs/readme.md") == ([], [])
    assert services_for("orion/vision/zones.py") == ([], [])


def test_dockerfile_in_other_service_dir_is_a_dependency(mini_repo: Path) -> None:
    _service(
        mini_repo,
        "orion-twin",
        "services:\n"
        "  twin:\n"
        "    build:\n"
        "      context: ../..\n"
        "      dockerfile: services/orion-actions/Dockerfile\n",
    )
    (mini_repo / "services" / "orion-actions" / "Dockerfile").write_text("FROM python:3.12\n")
    payload = _resolve(["services/orion-actions/Dockerfile"], mini_repo, host="athena")
    assert payload["services"] == ["orion-actions", "orion-twin"]


# --- Running profile-gated services -----------------------------------------


def _profile_services(repo: Path, service: str, ps_lines: list[str], tmp_path: Path, *skip: str) -> list[str]:
    ps_file = tmp_path / "docker-ps.txt"
    ps_file.write_text("\n".join(ps_lines) + "\n")
    cmd = [
        sys.executable,
        str(MODULE),
        "--repo-root",
        str(repo),
        "--running-profile-services",
        service,
        "--docker-ps-file",
        str(ps_file),
    ]
    for profile in skip:
        cmd.extend(["--skip-profile", profile])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.splitlines()


_RETINA_COMPOSE = (ROOT / "services/orion-vision-retina/docker-compose.yml").resolve().as_posix()


def test_running_walkway_profile_service_is_reported(tmp_path: Path) -> None:
    ps = [
        f"orion-vision-retina\torion-vision-retina\t{_RETINA_COMPOSE}",
        f"orion-vision-retina\torion-vision-retina-walkway\t{_RETINA_COMPOSE}",
    ]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == [
        "walkway\torion-vision-retina-walkway"
    ]


def test_stopped_profile_service_is_never_started(tmp_path: Path) -> None:
    ps = [f"orion-vision-retina\torion-vision-retina\t{_RETINA_COMPOSE}"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == []


def test_profile_match_requires_the_same_compose_file(tmp_path: Path) -> None:
    # Same compose service name, but from another stack's compose file.
    ps = ["other\torion-vision-retina-walkway\t/srv/services/orion-other/docker-compose.yml"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == []


def test_skip_profile_excludes_analytics(tmp_path: Path) -> None:
    compose = (ROOT / "services/orion-analytics/docker-compose.yml").resolve().as_posix()
    ps = [f"orion-analytics\tlightdash\t{compose}"]
    assert _profile_services(ROOT, "orion-analytics", ps, tmp_path) == ["analytics\tlightdash"]
    assert _profile_services(ROOT, "orion-analytics", ps, tmp_path, "analytics") == []


# --- GPU-pool launch targets held stopped (2026-10-16 diffusion-host incident) ---


def _pool_held(
    repo: Path, service: str, ps_lines: list[str] | None, tmp_path: Path, expect_rc: int = 0
) -> list[str]:
    cmd = [sys.executable, str(MODULE), "--repo-root", str(repo), "--pool-held-services", service]
    env = None
    if ps_lines is not None:
        ps_file = tmp_path / "docker-ps.txt"
        ps_file.write_text("\n".join(ps_lines) + "\n")
        cmd.extend(["--docker-ps-file", str(ps_file)])
    else:
        # docker unreadable: point docker at a binary that fails.
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        (fake_bin / "docker").write_text("#!/bin/sh\nexit 1\n")
        (fake_bin / "docker").chmod(0o755)
        env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
        env.pop("ORION_REBUILD_DOCKER_PS_FILE", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60, env=env)
    assert proc.returncode == expect_rc, proc.stderr
    return proc.stdout.splitlines()


_DIFFUSION_COMPOSE = (ROOT / "services/orion-diffusion-host/docker-compose.yml").resolve().as_posix()


def test_real_pool_config_names_diffusion_host_as_a_launch_target(tmp_path: Path) -> None:
    # Pins the live wiring: config/gpu_pool.yaml roles.diffusion.launch -> diffusion-host.
    assert _pool_held(ROOT, "orion-diffusion-host", [], tmp_path) == ["hold\tdiffusion-host"]


def test_running_pool_target_is_not_held(tmp_path: Path) -> None:
    ps = [f"orion-diffusion-host\tdiffusion-host\t{_DIFFUSION_COMPOSE}"]
    assert _pool_held(ROOT, "orion-diffusion-host", ps, tmp_path) == ["running\tdiffusion-host"]


def test_running_target_from_another_checkout_path_counts_as_running(tmp_path: Path) -> None:
    # circe's controller runs compose from a /repo mount; the label then carries that prefix.
    ps = ["orion-diffusion-host\tdiffusion-host\t/repo/services/orion-diffusion-host/docker-compose.yml"]
    assert _pool_held(ROOT, "orion-diffusion-host", ps, tmp_path) == ["running\tdiffusion-host"]


def test_same_name_from_another_stack_does_not_count_as_running(tmp_path: Path) -> None:
    ps = ["other\tdiffusion-host\t/srv/services/orion-other/docker-compose.yml"]
    assert _pool_held(ROOT, "orion-diffusion-host", ps, tmp_path) == ["hold\tdiffusion-host"]


def test_malformed_pool_config_exits_3(mini_repo: Path, tmp_path: Path) -> None:
    (mini_repo / "config").mkdir(exist_ok=True)
    (mini_repo / "config" / "gpu_pool.yaml").write_text("roles: [unclosed\n")
    _pool_held(mini_repo, "orion-actions", [], tmp_path, expect_rc=3)


def test_docker_unreadable_holds_every_pool_target(tmp_path: Path) -> None:
    assert _pool_held(ROOT, "orion-diffusion-host", None, tmp_path) == ["hold\tdiffusion-host"]


def test_profile_launch_target_is_left_to_the_profile_rule(tmp_path: Path) -> None:
    # atlas-agent-burst lives behind compose profile agent-burst: a plain `up` never starts it.
    assert _pool_held(ROOT, "orion-llamacpp-host", [], tmp_path) == []


def test_non_pool_service_prints_nothing(tmp_path: Path) -> None:
    assert _pool_held(ROOT, "orion-vision-retina", [], tmp_path) == []


def test_hold_lists_the_stacks_other_plain_services_to_start(mini_repo: Path, tmp_path: Path) -> None:
    (mini_repo / "config").mkdir(exist_ok=True)
    (mini_repo / "config" / "gpu_pool.yaml").write_text(
        "roles:\n  gen:\n    launch: {actuator: h, compose: services/orion-gen/docker-compose.yml, service: gen}\n"
    )
    _service(
        mini_repo,
        "orion-gen",
        "services:\n  gen:\n    image: x\n  sidecar:\n    image: y\n  extra:\n    image: z\n    profiles: [p]\n",
    )
    assert _pool_held(mini_repo, "orion-gen", [], tmp_path) == ["hold\tgen", "start\tsidecar"]


def test_plan_output_marks_recreate(mini_repo: Path) -> None:
    _service(
        mini_repo,
        "orion-mounter",
        "services:\n  m:\n    image: x\n    volumes:\n      - ../../config/r.yaml:/r.yaml:ro\n",
    )
    proc = subprocess.run(
        [
            sys.executable, str(MODULE), "--repo-root", str(mini_repo), "--host", "athena",
            "--plan", "--paths", "config/r.yaml", "services/orion-actions/app/main.py",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["orion-actions\tbuild", "orion-mounter\trecreate"]


def test_whole_config_folder_copy_does_not_fan_out() -> None:
    """mesh-guardian/llamacpp hosts `COPY config` whole; that is not evidence
    they read any given file, so an unrelated config edit must not rebuild them."""
    payload = _resolve(["config/vision_zones.yaml"], ROOT, host="athena")
    assert "orion-mesh-guardian" not in payload["services"]
    payload = _resolve(["config/some_unrelated_new_file.yaml"], ROOT, host="athena")
    assert payload["services"] == []


def test_own_directory_mount_is_not_force_recreated(mini_repo: Path) -> None:
    _service(
        mini_repo,
        "orion-selfmount",
        "services:\n"
        "  s:\n"
        "    image: x\n"
        "    volumes:\n"
        "      - ./static:/app/static:ro\n"
        "      - ./otel/cfg.yaml:/etc/cfg.yaml:ro\n",
    )
    svc = mini_repo / "services" / "orion-selfmount"
    (svc / "static").mkdir()
    (svc / "static" / "app.js").write_text("// x\n")
    (svc / "otel").mkdir()
    (svc / "otel" / "cfg.yaml").write_text("a: 1\n")
    payload = _resolve(["services/orion-selfmount/static/app.js"], mini_repo, host="athena")
    assert payload["services"] == ["orion-selfmount"]
    assert payload["recreate"] == []
    # A single-file own mount keeps the old inode after a pull: recreate it.
    payload = _resolve(["services/orion-selfmount/otel/cfg.yaml"], mini_repo, host="athena")
    assert payload["recreate"] == ["orion-selfmount"]


def test_profile_service_started_from_another_checkout_is_left_alone(tmp_path: Path) -> None:
    other = "/srv/worktrees/Orion-x/services/orion-vision-retina/docker-compose.yml"
    ps = [f"orion-vision-retina\torion-vision-retina-walkway\t{other}"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == []
    overlay = f"{_RETINA_COMPOSE},/tmp/overlay.yml"
    ps = [f"orion-vision-retina\torion-vision-retina-walkway\t{overlay}"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == []


def test_profile_service_from_a_deleted_worktree_is_adopted(tmp_path: Path) -> None:
    """2026-10-20: orion-energy-portal ran from a pruned worktree and was skipped on
    every pull; only main can ever redeploy it, so it is adopted."""
    gone = (ROOT.parent / f"{ROOT.name}-pruned-worktree").as_posix()
    ps = [f"orion-vision-retina\torion-vision-retina-walkway\t{gone}/services/orion-vision-retina/docker-compose.yml"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == ["walkway\torion-vision-retina-walkway"]
    # Another compose project would clash with main's on container_name: left alone.
    ps = [f"custom\torion-vision-retina-walkway\t{gone}/services/orion-vision-retina/docker-compose.yml"]
    assert _profile_services(ROOT, "orion-vision-retina", ps, tmp_path) == []


# --- Second compose files (2026-10-20 Qwen caption lane incident) -------------


def _extra(service: str, ps_lines: list[str], tmp_path: Path, repo: Path = ROOT) -> list[str]:
    ps_file = tmp_path / "docker-ps.txt"
    ps_file.write_text("\n".join(ps_lines) + "\n")
    proc = subprocess.run(
        [sys.executable, str(MODULE), "--repo-root", str(repo), "--running-extra-compose", service,
         "--docker-ps-file", str(ps_file)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.splitlines()


_QWEN = (ROOT / "services/orion-vision-host/docker-compose.circe-qwen.yml").resolve().as_posix()
_QWEN_PROJECT = "orion-vision-host-qwen"  # the file's own `name:`
_ATLAS = (ROOT / "services/orion-llamacpp-host/docker-compose.atlas-workers.yml").resolve().as_posix()


def test_running_qwen_lane_is_rebuilt_from_its_own_file(tmp_path: Path) -> None:
    ps = [f"{_QWEN_PROJECT}\tvision-host-circe-qwen\t{_QWEN}"]
    assert _extra("orion-vision-host", ps, tmp_path) == ["docker-compose.circe-qwen.yml\tvision-host-circe-qwen"]


def test_stopped_extra_compose_lane_is_never_started(tmp_path: Path) -> None:
    main = (ROOT / "services/orion-vision-host/docker-compose.yml").resolve().as_posix()
    assert _extra("orion-vision-host", [f"orion-vision-host\tvision-host\t{main}"], tmp_path) == []


def test_extra_compose_from_another_place_or_project_is_left_alone(tmp_path: Path) -> None:
    for project, files in (
        (_QWEN_PROJECT, "/srv/elsewhere/services/orion-vision-host/docker-compose.circe-qwen.yml"),
        (_QWEN_PROJECT, f"{_QWEN},/tmp/overlay.yml"),  # overlay
        ("orion-vision-host", _QWEN),  # a different project: main's up would clash
    ):
        assert _extra("orion-vision-host", [f"{project}\tvision-host-circe-qwen\t{files}"], tmp_path) == []


def test_extra_compose_from_a_deleted_worktree_is_adopted(tmp_path: Path) -> None:
    gone = (ROOT.parent / f"{ROOT.name}-pruned-worktree").as_posix()
    ps = [f"{_QWEN_PROJECT}\tvision-host-circe-qwen\t{gone}/services/orion-vision-host/docker-compose.circe-qwen.yml"]
    assert _extra("orion-vision-host", ps, tmp_path) == ["docker-compose.circe-qwen.yml\tvision-host-circe-qwen"]
    # No separator after the repo name: an unrelated clone, not a worktree of this repo.
    other = (ROOT.parent / f"{ROOT.name}X").as_posix()
    ps = [f"{_QWEN_PROJECT}\tvision-host-circe-qwen\t{other}/services/orion-vision-host/docker-compose.circe-qwen.yml"]
    assert _extra("orion-vision-host", ps, tmp_path) == []


def _sibling_repo(tmp_path: Path) -> tuple[Path, Path]:
    """tmp/Repo (main) + tmp/Repo-wt (a LIVE worktree), each with one two-service lane file."""
    lane = "services:\n  lane-a: {image: x}\n  lane-b: {image: x}\n"
    roots = []
    for name in ("Repo", "Repo-wt"):
        d = tmp_path / name / "services" / "orion-x"
        d.mkdir(parents=True)
        (d / "docker-compose.yml").write_text("services:\n  main: {image: x}\n  side: {image: x, profiles: [p]}\n")
        (d / "docker-compose.lane.yml").write_text(lane)
        roots.append(tmp_path / name)
    return roots[0], roots[1]


def test_live_sibling_worktree_deploys_are_never_taken_over(tmp_path: Path) -> None:
    """A path under the repo's worktree prefix that still EXISTS is a live worktree
    deploy: main's up would silently replace it."""
    repo, wt = _sibling_repo(tmp_path)
    lane = (wt / "services/orion-x/docker-compose.lane.yml").as_posix()
    assert _extra("orion-x", [f"orion-x\tlane-a\t{lane}"], tmp_path, repo) == []
    prof = (wt / "services/orion-x/docker-compose.yml").as_posix()
    assert _profile_services(repo, "orion-x", [f"orion-x\tside\t{prof}"], tmp_path) == []


def test_only_the_running_services_of_an_extra_file_are_named(tmp_path: Path) -> None:
    repo, _wt = _sibling_repo(tmp_path)
    lane = (repo / "services/orion-x/docker-compose.lane.yml").resolve().as_posix()
    assert _extra("orion-x", [f"orion-x\tlane-b\t{lane}"], tmp_path, repo) == ["docker-compose.lane.yml\tlane-b"]


def test_extra_file_that_needs_its_own_env_file_is_left_alone(tmp_path: Path) -> None:
    """orion-bus/docker-compose.atlas-standby.yml runs with .env.atlas-standby; the
    wrapper always loads services/<svc>/.env, so it must never redeploy it."""
    standby = (ROOT / "services/orion-bus/docker-compose.atlas-standby.yml").resolve().as_posix()
    import yaml

    project = (yaml.safe_load(Path(standby).read_text()) or {}).get("name") or "orion-bus"
    assert _extra("orion-bus", [f"{project}\tbus-core-standby\t{standby}"], tmp_path) == []


def test_gpu_pool_launch_files_are_left_to_the_lane_controller(tmp_path: Path) -> None:
    ps = [
        f"orion-llamacpp-host\tatlas-agent\t{_ATLAS}",
        # The controller's own container path: missing on the host, but not an orphan.
        "orion-llamacpp-host\tatlas-agent-burst\t/repo/services/orion-llamacpp-host/docker-compose.atlas-workers.yml",
    ]
    assert _extra("orion-llamacpp-host", ps, tmp_path) == []


def test_controller_path_is_not_an_orphan_even_without_the_pool_skip() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import rebuild_affected_services as rebuild

    rows = [("orion-llamacpp-host", "atlas-agent-burst", "/repo/services/orion-llamacpp-host/docker-compose.atlas-workers.yml")]
    assert rebuild.running_extra_compose_files(ROOT, "orion-llamacpp-host", rows, set()) == []


def test_docker_unavailable_starts_no_profile_services(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text("#!/bin/sh\nexit 1\n")
    docker.chmod(0o755)
    import os

    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
    env.pop("ORION_REBUILD_DOCKER_PS_FILE", None)
    proc = subprocess.run(
        [sys.executable, str(MODULE), "--running-profile-services", "orion-vision-retina"],
        capture_output=True, text=True, check=False, timeout=60, env=env,
    )
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert "docker ps unavailable" in proc.stderr


# 2026-10-15: PR #2698 only ADDED a hand-applied migration file, and the
# post-merge rebuild recreated orion-athena-sql-db (unclean Postgres shutdown,
# fleet-wide "not yet accepting connections"). A migration is applied with
# docker exec ... psql, never by a container.
_INCIDENT_MIGRATION = "services/orion-sql-db/manual_migration_vision_confirm_asks_v1.sql"


def test_migration_only_change_rebuilds_nothing() -> None:
    payload = _resolve([_INCIDENT_MIGRATION], ROOT, host="athena")
    assert payload["services"] == []
    assert payload["skipped"] == [_INCIDENT_MIGRATION]
    reason = payload["reasons"][_INCIDENT_MIGRATION]
    assert "hand-applied SQL migration" in reason
    assert "never by recreating the DB container" in reason
    assert payload["migrations"] == [_INCIDENT_MIGRATION]


@pytest.mark.parametrize(
    "path",
    [
        "services/orion-sql-db/collapse_dump.sql",
        "services/orion-sql-db/README.md",
        "services/orion-sql-db/.gitignore",
    ],
)
def test_files_the_db_container_never_reads_rebuild_nothing(path: str) -> None:
    payload = _resolve([path], ROOT, host="athena")
    assert payload["services"] == []
    assert payload["migrations"] == []
    assert "orion-sql-db only rebuilds on docker-compose.yml" in payload["reasons"][path]


def test_sql_db_env_template_does_not_recreate_postgres() -> None:
    path = "services/orion-sql-db/.env_example"
    payload = _resolve([path], ROOT, host="athena")
    assert payload["services"] == []
    assert "sync_local_env_from_example.py" in payload["reasons"][path]


def test_rollback_migration_rebuilds_nothing() -> None:
    path = "services/orion-sql-db/manual_migration_episode_memory_v1_rollback.sql"
    payload = _resolve([path], ROOT, host="athena")
    assert payload["services"] == []
    # Reported (the post-pull report labels it never-apply), never rebuilt.
    assert payload["migrations"] == [path]


def test_migration_glob_star_does_not_cross_a_directory(mini_repo: Path) -> None:
    path = "services/orion-sql-db/sub/manual_migration_x.sql"
    (mini_repo / "services" / "orion-sql-db").mkdir(parents=True)
    (mini_repo / "services" / "orion-sql-db" / "docker-compose.yml").write_text("services: {}\n")
    payload = _resolve([path], mini_repo, host="athena")
    assert payload["migrations"] == []


def test_another_services_mount_does_not_drag_postgres_along(mini_repo: Path) -> None:
    """Only the owning service's own mount/COPY makes a skipped sql-db file count as consumed."""
    db = mini_repo / "services" / "orion-sql-db"
    db.mkdir(parents=True)
    (db / "docker-compose.yml").write_text("services:\n  orion-sql-db:\n    image: postgres:15\n")
    (db / "seed.sql").write_text("SELECT 1;\n")
    other = mini_repo / "services" / "orion-seeder"
    other.mkdir(parents=True)
    (other / "docker-compose.yml").write_text(
        "services:\n"
        "  orion-seeder:\n"
        "    image: alpine\n"
        "    volumes:\n"
        "      - ../orion-sql-db/seed.sql:/seed.sql:ro\n"
    )
    payload = _resolve(["services/orion-sql-db/seed.sql"], mini_repo, host="athena")
    assert payload["services"] == ["orion-seeder"]


def test_migrations_are_not_reported_on_a_host_without_the_database() -> None:
    payload = _resolve([_INCIDENT_MIGRATION], ROOT, host="circe")
    assert payload["services"] == []
    assert payload["migrations"] == []


@pytest.mark.parametrize(
    "path",
    [
        "services/orion-sql-db/docker-compose.yml",
        "services/orion-sql-db/Dockerfile",
    ],
)
def test_sql_db_container_inputs_still_rebuild(path: str) -> None:
    payload = _resolve([path, _INCIDENT_MIGRATION], ROOT, host="athena")
    assert payload["services"] == ["orion-sql-db"]
    assert payload["migrations"] == [_INCIDENT_MIGRATION]


def test_a_bind_mounted_sql_file_still_rebuilds_despite_the_skip_glob(mini_repo: Path) -> None:
    """If orion-sql-db ever mounts init SQL, the mount wins over the glob skips."""
    svc = mini_repo / "services" / "orion-sql-db"
    (svc / "initdb").mkdir(parents=True)
    (svc / "initdb" / "01_init.sql").write_text("SELECT 1;\n")
    (svc / "docker-compose.yml").write_text(
        "services:\n"
        "  orion-sql-db:\n"
        "    image: postgres:15\n"
        "    volumes:\n"
        "      - ./initdb:/docker-entrypoint-initdb.d:ro\n"
    )
    payload = _resolve(["services/orion-sql-db/initdb/01_init.sql"], mini_repo, host="athena")
    assert payload["services"] == ["orion-sql-db"]
    assert payload["skipped"] == []


def test_a_mounted_migration_glob_path_still_rebuilds(mini_repo: Path) -> None:
    """Same guard for hand_applied_migration_globs: a mounted migration is consumed."""
    svc = mini_repo / "services" / "orion-sql-db"
    svc.mkdir(parents=True)
    (svc / "manual_migration_x.sql").write_text("SELECT 1;\n")
    (svc / "docker-compose.yml").write_text(
        "services:\n"
        "  orion-sql-db:\n"
        "    image: postgres:15\n"
        "    volumes:\n"
        "      - ./manual_migration_x.sql:/docker-entrypoint-initdb.d/x.sql:ro\n"
    )
    payload = _resolve(["services/orion-sql-db/manual_migration_x.sql"], mini_repo, host="athena")
    assert payload["services"] == ["orion-sql-db"]
    assert payload["recreate"] == ["orion-sql-db"]
    assert payload["skipped"] == []


def test_migrations_flag_prints_paths() -> None:
    proc = subprocess.run(
        [sys.executable, str(MODULE), "--paths", _INCIDENT_MIGRATION, "--migrations", "--host", "athena"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == [_INCIDENT_MIGRATION]


def test_migrations_flag_omits_a_deleted_migration(mini_repo: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE),
            "--paths",
            "services/orion-sql-db/manual_migration_gone.sql",
            "--migrations",
            "--repo-root",
            str(mini_repo),
            "--host",
            "athena",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""


def _commit_pair(tmp_path: Path, before: str, after: str, name: str = "orion/mod.py") -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / name).parent.mkdir(parents=True)
    for cmd in (["init", "-q", "-b", "main"], ["config", "user.email", "t@e.com"], ["config", "user.name", "T"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    (repo / name).write_text(before, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "one"], cwd=repo, check=True)
    first = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / name).write_text(after, encoding="utf-8")
    subprocess.run(["git", "commit", "-aq", "-m", "two"], cwd=repo, check=True)
    return repo, first


def _changed(tmp_path: Path, before: str, after: str, name: str = "orion/mod.py") -> list[str]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("rebuild_affected_services_under_test", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    repo, first = _commit_pair(tmp_path, before, after, name)
    return mod.changed_files(repo, first)


VERB = "orion/cognition/verbs/v.yaml"


def test_comment_only_yaml_change_is_not_a_change(tmp_path: Path) -> None:
    """2026-10-31: a comment in stance_react.yaml rebuilt 13 services."""
    assert _changed(tmp_path, "name: v\ntimeout: 240\n", "# why\nname: v\ntimeout: 240  # note\n", VERB) == []


def test_real_yaml_change_is_still_a_change(tmp_path: Path) -> None:
    assert _changed(tmp_path, "timeout: 240\n", "timeout: 300\n", VERB) == [VERB]
    assert _changed(tmp_path / "s", "x: '1'\n", "x: 1\n", VERB) == [VERB]  # str -> int is real
    assert _changed(tmp_path / "m", "a: 1\n", "a: 1\n---\nb: 2\n", VERB) == [VERB]  # new document


def test_yaml_type_and_order_changes_are_real(tmp_path: Path) -> None:
    """Python's == calls 1 == True == 1.0 and ignores key order; a consumer does not."""
    assert _changed(tmp_path / "b", "a: 1\n", "a: true\n", VERB) == [VERB]
    assert _changed(tmp_path / "f", "a: 1\n", "a: 1.0\n", VERB) == [VERB]
    assert _changed(tmp_path / "o", "a: 1\nb: 2\n", "b: 2\na: 1\n", VERB) == [VERB]
    assert _changed(tmp_path / "k", "1: x\n", "true: x\n", VERB) == [VERB]


def test_yml_suffix_and_duplicate_keys(tmp_path: Path) -> None:
    yml = "services/x/docker-compose.yml"
    assert _changed(tmp_path / "c", "a: 1\n", "a: 1  # c\n", yml) == []
    # compose rejects a duplicate key: adding one is a change even with the same last value
    assert _changed(tmp_path / "d", "a: 1\n", "a: 0\na: 1\n", yml) == [yml]


def test_missing_yaml_package_keeps_the_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert _changed(tmp_path, "a: 1\n", "a: 1  # c\n", VERB) == [VERB]


def test_unparseable_yaml_is_kept(tmp_path: Path) -> None:
    assert _changed(tmp_path, "a: [1\n", "a: [1  # c\n", VERB) == [VERB]


def test_comment_only_python_change_is_not_a_change(tmp_path: Path) -> None:
    assert _changed(tmp_path, "X = 1\n", "# note\nX = 1  # why\n") == []


def test_real_python_change_is_still_a_change(tmp_path: Path) -> None:
    assert _changed(tmp_path, "X = 1\n", "X = 2\n") == ["orion/mod.py"]


def test_docstring_change_still_counts(tmp_path: Path) -> None:
    assert _changed(tmp_path, '"""a"""\nX = 1\n', '"""b"""\nX = 1\n') == ["orion/mod.py"]


def test_unparseable_python_is_kept(tmp_path: Path) -> None:
    assert _changed(tmp_path, "X = (\n", "X = (  # c\n") == ["orion/mod.py"]


def test_non_utf8_python_does_not_crash_planner(tmp_path: Path) -> None:
    head = "# -*- coding: latin-1 -*-\n"
    before = (head + "X = '\xe9'\n").encode("latin-1").decode("utf-8", "surrogateescape")
    after = (head + "X = '\xe9'  # c\n").encode("latin-1").decode("utf-8", "surrogateescape")
    # comment-only edit to a latin-1 file is still skipped, and nothing raises
    assert _changed_bytes(tmp_path, before, after) == []
    assert _changed_bytes(tmp_path / "b", before, after.replace("'\udce9'", "'z'")) == ["orion/mod.py"]


def _changed_bytes(tmp_path: Path, before: str, after: str) -> list[str]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("rebuild_affected_services_under_test", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    (repo / "orion").mkdir(parents=True)
    for cmd in (["init", "-q", "-b", "main"], ["config", "user.email", "t@e.com"], ["config", "user.name", "T"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    f = repo / "orion" / "mod.py"
    f.write_bytes(before.encode("utf-8", "surrogateescape"))
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "one"], cwd=repo, check=True)
    first = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    f.write_bytes(after.encode("utf-8", "surrogateescape"))
    subprocess.run(["git", "commit", "-aq", "-m", "two"], cwd=repo, check=True)
    return mod.changed_files(repo, first)


_PR2728_PATHS = [
    "services/orion-vision-retina/app/frame_corruption.py",
    "services/orion-vision-retina/app/health.py",
    "services/orion-vision-retina/app/main.py",
    "services/orion-vision-retina/app/settings.py",
    "services/orion-vision-retina/app/sources.py",
    "services/orion-vision-retina/docker-compose.yml",
    "services/orion-vision-retina/.env_example",
]


def test_pr2728_retina_app_change_plans_a_build_that_changes_the_image() -> None:
    """PR #2728 (2026-10-16) changed retina app/*.py, bind-mounted at /app/app.

    The plan says `build`, not `recreate`. That is enough only because the
    Dockerfile also COPYs app/, so the image changes and compose recreates
    every container of the stack, including the walkway profile one.
    """
    proc = subprocess.run(
        [sys.executable, str(MODULE), "--plan", "--paths", *_PR2728_PATHS, "--repo-root", str(ROOT),
         "--host", "athena"],  # retina runs on athena; circe excludes it
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["orion-vision-retina\tbuild"]
    dockerfile = (ROOT / "services/orion-vision-retina/Dockerfile").read_text(encoding="utf-8")
    assert "COPY services/orion-vision-retina/app ./app" in dockerfile


# Own-directory bind mounts that hold .py files a long-running process does
# not import, so "live on disk" really is live. Anything else must be baked.
_OWN_MOUNT_PY_NOT_IMPORTED = {
    # dbt project dir; its one .py is an operator helper (scripts/init_local_env.py).
    "services/orion-analytics",
}


def test_own_python_code_mounts_are_also_baked_into_the_image() -> None:
    """A bind-mounted code dir changes on `git pull`, but the running process
    keeps the modules it already imported. The planner treats an own-dir
    directory mount as live and plans `build`, not `recreate`; that only
    restarts the process if the same files are COPY'd into the image. A
    mount-only Python app would keep running old code after every pull.

    Limits: checked per services/<svc> directory, not per compose service, so
    a sibling compose service that mounts the code onto a prebuilt `image:`
    would pass. A repo-root `COPY . /app` yields no own-dir build prefix and
    fails conservatively; add an allowlist entry with a reason if that occurs.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import rebuild_affected_services as planner
    finally:
        sys.path.pop(0)
    deps = planner.build_dependency_sources(str(ROOT), include_own=True)
    baked: dict[str, list[str]] = {}
    for dep in deps:
        if dep.mode == planner.MODE_BUILD:
            baked.setdefault(dep.service, []).append(dep.prefix)
    offenders = []
    for dep in deps:
        own = f"services/{dep.service}"
        if dep.mode != planner.MODE_RECREATE or not (dep.prefix == own or dep.prefix.startswith(own + "/")):
            continue
        mount = ROOT / dep.prefix
        if not mount.is_dir() or dep.prefix in _OWN_MOUNT_PY_NOT_IMPORTED:
            continue
        if not any(p.suffix == ".py" and "tests" not in p.parts for p in mount.rglob("*.py")):
            continue
        prefixes = baked.get(dep.service, [])
        if not any(dep.prefix == b or dep.prefix.startswith(b + "/") for b in prefixes):
            offenders.append(dep.prefix)
    assert offenders == [], (
        "bind-mounted Python code with no matching Dockerfile COPY; a pull would "
        f"leave the old process running: {offenders}"
    )


def _module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rebuild_affected_services_mod", MODULE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


def test_start_before_puts_the_door_before_the_governor() -> None:
    mod = _module()
    order = {"orion-docker-door": ["orion-harness-governor"]}
    # Alphabetical order would already agree; a reversed key proves the rule moves things.
    assert mod.apply_start_before(["a", "orion-harness-governor", "z"], order) == ["a", "orion-harness-governor", "z"]
    assert mod.apply_start_before(["orion-harness-governor", "orion-docker-door"], order) == [
        "orion-docker-door", "orion-harness-governor"]
    assert mod.apply_start_before(["b-svc", "a-svc"], {"a-svc": ["b-svc"]}) == ["a-svc", "b-svc"]


def test_start_before_cycle_fails_loudly() -> None:
    with pytest.raises(RuntimeError, match="cycle"):
        _module().apply_start_before(["a", "b"], {"a": ["b"], "b": ["a"]})


def test_a_failed_writer_blocks_hub_and_a_failed_pageindex_blocks_nobody() -> None:
    mod = _module()
    order = {
        "orion-sql-writer": ["orion-hub", "orion-durable-runs"],
        "orion-hub": ["orion-mind"],
    }
    assert mod.blocked_by_predecessor("orion-hub", ["orion-sql-writer"], order) == (
        "start_before predecessor orion-sql-writer failed")
    # Hub was only skipped, so mind still names the writer. Once hub is in the
    # failed set itself, mind names hub.
    assert mod.blocked_by_predecessor("orion-mind", ["orion-sql-writer"], order) == (
        "start_before predecessor orion-sql-writer failed")
    assert mod.blocked_by_predecessor("orion-mind", ["orion-sql-writer", "orion-hub"], order) == (
        "start_before predecessor orion-hub failed")
    assert mod.blocked_by_predecessor("orion-pageindex", ["orion-sql-writer"], order) == ""
    assert mod.blocked_by_predecessor("orion-hub", ["orion-pageindex"], order) == ""


def test_mapping_starts_the_writer_before_hub_and_durable_runs() -> None:
    import yaml

    mapping = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))
    planned = _module().apply_start_before(
        ["orion-durable-runs", "orion-hub", "orion-sql-writer"],
        mapping["start_before"],
    )
    assert planned.index("orion-sql-writer") < planned.index("orion-hub")
    assert planned.index("orion-sql-writer") < planned.index("orion-durable-runs")


def test_mapping_starts_the_writer_before_the_vision_window_and_a_failed_writer_holds_it() -> None:
    """An old writer refuses crop rows that carry a new vector field, and nothing replays them."""
    import yaml

    mod = _module()
    order = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))["start_before"]
    assert mod.apply_start_before(["orion-vision-window", "orion-sql-writer"], order) == [
        "orion-sql-writer", "orion-vision-window"]
    assert mod.blocked_by_predecessor("orion-vision-window", ["orion-sql-writer"], order)


def test_mapping_starts_memory_consolidation_before_the_writer_and_a_failed_one_holds_it() -> None:
    """An old memory-consolidation refuses initiated_by someone_else from a new writer."""
    import yaml

    mod = _module()
    order = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))["start_before"]
    assert mod.apply_start_before(["orion-sql-writer", "orion-memory-consolidation"], order) == [
        "orion-memory-consolidation", "orion-sql-writer"]
    assert mod.blocked_by_predecessor("orion-sql-writer", ["orion-memory-consolidation"], order)


def test_mapping_starts_the_governor_before_hub_and_a_failed_governor_holds_hub() -> None:
    """An old governor refuses the longer recent-message list a new Hub sends (PR #5715)."""
    import yaml

    order = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))["start_before"]
    mod = _module()
    assert mod.apply_start_before(["orion-hub", "orion-harness-governor"], order) == [
        "orion-harness-governor", "orion-hub"]
    assert "orion-harness-governor failed" in mod.blocked_by_predecessor("orion-hub", ["orion-harness-governor"], order)


def test_a_block_passes_on_only_through_a_service_this_run_deploys() -> None:
    """Door before governor, governor before Hub. A failed door must not hold Hub in a run that leaves
    the governor alone (PR #5715 added the second link)."""
    import yaml

    order = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))["start_before"]
    mod = _module()
    failed = ["orion-docker-door"]
    assert mod.blocked_by_predecessor("orion-hub", failed, order, ["orion-docker-door", "orion-hub"]) == ""
    assert "orion-docker-door failed" in mod.blocked_by_predecessor(
        "orion-hub", failed, order, ["orion-docker-door", "orion-harness-governor", "orion-hub"])
    # The governor itself is still held, in the plan or not asked about one.
    assert "orion-docker-door failed" in mod.blocked_by_predecessor(
        "orion-harness-governor", failed, order, ["orion-docker-door", "orion-harness-governor"])
    assert "orion-docker-door failed" in mod.blocked_by_predecessor("orion-hub", failed, order)


def test_start_order_puts_a_retried_governor_before_hub(capsys) -> None:
    """The shell appends last run's failed services after the plan and asks for the order again."""
    mod = _module()
    assert mod.main(["--start-order", "orion-hub", "orion-pageindex", "orion-harness-governor", "orion-hub"]) == 0
    names = capsys.readouterr().out.split()
    assert sorted(names) == ["orion-harness-governor", "orion-hub", "orion-pageindex"]
    assert names.index("orion-harness-governor") < names.index("orion-hub")


def test_predecessor_block_cli_reads_the_plan(capsys) -> None:
    mod = _module()
    asked = ["--predecessor-block", "orion-hub", "--failed", "orion-docker-door"]
    assert mod.main(["--planned", "orion-docker-door", "orion-hub", *asked]) == 0
    assert capsys.readouterr().out.strip() == ""
    assert mod.main(["--planned", "orion-docker-door", "orion-harness-governor", "orion-hub", *asked]) == 0
    assert "orion-docker-door failed" in capsys.readouterr().out


def test_mapping_orders_the_door_before_the_governor() -> None:
    import yaml

    mapping = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))
    assert "orion-harness-governor" in mapping["start_before"]["orion-docker-door"]


def test_mapping_starts_every_reader_of_primes_agenda_before_mind() -> None:
    import yaml

    mapping = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))
    readers = ["orion-cortex-exec", "orion-durable-runs", "orion-explorer", "orion-harness-governor", "orion-hub",
               "orion-prediction", "orion-thought"]
    planned = _module().apply_start_before(sorted([*readers, "orion-mind"]), mapping["start_before"])
    assert planned[-1] == "orion-mind" and sorted(planned[:-1]) == readers


def test_the_cars_planner_starts_after_everything_that_reads_or_copies_what_it_saw() -> None:
    """An older one of these keeps what the car saw where no "forget" reaches it, or refuses the planner's messages."""
    import yaml

    spec = importlib.util.spec_from_file_location("body_roam_ready", ROOT / "scripts" / "check_body_roam_ready.py")
    ready = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ready)
    readers = {c.replace("orion-athena-", "orion-") for c in ready.MAP_READERS} - {"orion-body-roam"} | {"orion-percept-store"}
    mapping = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))
    mod, order = _module(), mapping["start_before"]
    assert mod.apply_start_before(sorted([*readers, "orion-body-roam"]), order)[-1] == "orion-body-roam"
    for service in readers:
        assert "failed" in mod.blocked_by_predecessor("orion-body-roam", [service], order), service


def test_cite_writers_start_after_durable_runs_and_orch() -> None:
    """An old durable-runs overwrites citing_ref when a new Hub or thought posts citing_act_id (issue #5591), and an
    old orch refuses a brief with parent_act_id (issue #5590)."""
    import yaml

    mapping = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))
    mod, order = _module(), mapping["start_before"]
    planned = mod.apply_start_before(
        ["orion-thought", "orion-mind", "orion-hub", "orion-durable-runs", "orion-cortex-orch"], order)
    for first, then in (("orion-durable-runs", "orion-hub"), ("orion-durable-runs", "orion-thought"),
                        ("orion-cortex-orch", "orion-hub")):
        assert planned.index(first) < planned.index(then), (first, then)
        assert mod.blocked_by_predecessor(then, [first], order) == f"start_before predecessor {first} failed"


def test_start_order_prints_the_real_mapping_order(capsys) -> None:
    assert _module().main(["--start-order", "orion-hub", "orion-thought", "orion-durable-runs"]) == 0
    assert capsys.readouterr().out.split() == ["orion-durable-runs", "orion-hub", "orion-thought"]


def test_mapping_starts_explorer_before_durable_runs() -> None:
    """Issue #5646: an old explorer skip list does not name feeling_rollup_lane_failed."""
    import yaml

    mod = _module()
    order = yaml.safe_load((ROOT / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8"))["start_before"]
    assert mod.apply_start_before(["orion-durable-runs", "orion-explorer"], order) == [
        "orion-explorer", "orion-durable-runs"]
    assert mod.blocked_by_predecessor("orion-durable-runs", ["orion-explorer"], order) == (
        "start_before predecessor orion-explorer failed")
