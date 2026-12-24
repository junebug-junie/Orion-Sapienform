from __future__ import annotations

import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import sync_local_env_from_example as sync_mod  # noqa: E402
from sync_local_env_from_example import (  # noqa: E402
    NEVER_SYNC_KEYS,
    example_value_is_host_placeholder,
    should_sync_key,
    sync_file,
)


@pytest.fixture(autouse=True)
def _no_real_backups_or_lock(tmp_path, monkeypatch):
    """main() backs up and locks under ~/.orion by default. No test may touch the real ones."""
    monkeypatch.setattr(sync_mod, "DEFAULT_BACKUP_DIR", tmp_path / "_default_backups")
    monkeypatch.setattr(sync_mod, "DEFAULT_LOCK_FILE", tmp_path / "_default.lock")
    monkeypatch.delenv("ORION_ALLOW_STALE_ENV_OVERWRITE", raising=False)
    monkeypatch.setenv("ORION_SESSION_THREADS_HOOKS", "0")   # a waiver in a test must never post to the real Hub


def test_orion_bus_url_never_synced() -> None:
    assert "ORION_BUS_URL" in NEVER_SYNC_KEYS
    assert should_sync_key("ORION_BUS_URL", all_keys=False) is False
    assert should_sync_key("ORION_BUS_URL", all_keys=True) is False


def test_visual_memory_seed_switch_is_in_default_sync_contract() -> None:
    assert should_sync_key("REVERIE_VISUAL_MEMORY_SEED_SOURCE", all_keys=False) is True


def test_default_sync_reaches_admission_templates_and_preserves_overrides(tmp_path, monkeypatch, capsys):
    """The documented default command must populate the real admission contract."""
    prefixes = {
        "orion-durable-runs": ("DURABLE_RUNS_",),
        "orion-cortex-orch": ("CORTEX_DURABLE_",),
        "orion-hub": ("HUB_CURIOSITY_DURABLE_",),
        "orion-llm-gateway": ("GPU_POOL_", "LLM_GATEWAY_POOL_"),
    }
    branch = tmp_path / "branch"
    primary = tmp_path / "primary"
    expected = {}
    for name in sync_mod.DEFAULT_SERVICES:
        example_dir = branch / "services" / name
        env_dir = primary / "services" / name
        example_dir.mkdir(parents=True)
        env_dir.mkdir(parents=True)
        values = {}
        if name in prefixes:
            values = {key: value for key, value in sync_mod.parse_kv(
                ROOT / "services" / name / ".env_example").items()
                if key.startswith(prefixes[name])}
        (example_dir / ".env_example").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        (env_dir / ".env").write_text("ORION_BUS_URL=redis://100.92.216.81:6379/0\n")
        if name in prefixes:
            assert values
            expected[name] = values
    assert set(expected) == set(prefixes), "an admission service is missing from the default scan"
    live = primary / "services" / "orion-durable-runs" / ".env"
    live.write_text(live.read_text() + "DURABLE_RUNS_LEASE_SECONDS=180\n")
    monkeypatch.setattr(sync_mod, "ROOT", branch)
    monkeypatch.setattr(sync_mod, "main_worktree_root", lambda: primary)
    monkeypatch.setattr(sys, "argv", ["sync_local_env_from_example.py"])
    assert sync_mod.main() == 0
    first = {}
    for name, values in expected.items():
        path = primary / "services" / name / ".env"
        actual = sync_mod.parse_kv(path)
        assert actual["ORION_BUS_URL"] == "redis://100.92.216.81:6379/0"
        for key, value in values.items():
            assert actual[key] == ("180" if key == "DURABLE_RUNS_LEASE_SECONDS" else value)
        first[name] = path.read_bytes()
    assert sync_mod.main() == 0
    assert all((primary / "services" / name / ".env").read_bytes() == data for name, data in first.items())
    capsys.readouterr()


def test_orion_github_token_never_synced() -> None:
    """Live PAT for Orion's own GitHub identity: the template ships it empty, so a
    sync (even --all-keys --force) must never flatten the real token."""
    assert "ORION_GITHUB_TOKEN" in NEVER_SYNC_KEYS
    assert should_sync_key("ORION_GITHUB_TOKEN", all_keys=False) is False
    assert should_sync_key("ORION_GITHUB_TOKEN", all_keys=True) is False


def test_placeholder_bus_url_skipped_even_if_all_keys() -> None:
    assert example_value_is_host_placeholder("ORION_BUS_URL", "redis://100.x.x.x:6379/0")
    assert example_value_is_host_placeholder("ORION_BUS_URL", "redis://bus-core:6379/0")
    assert not example_value_is_host_placeholder("ORION_BUS_URL", "redis://100.92.216.81:6379/0")


def test_sync_file_does_not_clobber_local_bus_url(tmp_path: Path) -> None:
    svc = tmp_path / "orion-thought"
    svc.mkdir()
    (svc / ".env_example").write_text(
        "ORION_BUS_URL=redis://100.x.x.x:6379/0\nSTANCE_REACT_TIMEOUT_SEC=120\n",
        encoding="utf-8",
    )
    (svc / ".env").write_text(
        "ORION_BUS_URL=redis://100.92.216.81:6379/0\nSTANCE_REACT_TIMEOUT_SEC=12\n",
        encoding="utf-8",
    )
    result = sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=True)
    text = (svc / ".env").read_text(encoding="utf-8")
    # ORION_BUS_URL is in NEVER_SYNC_KEYS: excluded entirely, regardless of divergence.
    assert "ORION_BUS_URL=redis://100.92.216.81:6379/0" in text
    assert not any("ORION_BUS_URL" in c for c in result.updated + result.diverged)
    # STANCE_REACT_TIMEOUT_SEC diverges (12 vs 120) but force defaults to False, so it
    # must NOT be silently overwritten — this is the bug this module now guards against.
    assert "STANCE_REACT_TIMEOUT_SEC=12" in text
    assert "STANCE_REACT_TIMEOUT_SEC=120" not in text
    assert any("STANCE_REACT_TIMEOUT_SEC" in c for c in result.diverged)
    assert not any("STANCE_REACT_TIMEOUT_SEC" in c for c in result.updated)


def test_sync_file_default_does_not_overwrite_diverged_key(tmp_path: Path) -> None:
    """Regression test for the graphiti-adapter incident: an existing local value that
    differs from .env_example (an intentional deployment-specific override) must be
    left alone by default, and reported as diverged rather than silently reset."""
    svc = tmp_path / "orion-graphiti-adapter"
    svc.mkdir()
    (svc / ".env_example").write_text("GRAPHITI_BACKEND=orion_postgres\n", encoding="utf-8")
    (svc / ".env").write_text("GRAPHITI_BACKEND=graphiti_core\n", encoding="utf-8")

    result = sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=False)

    text = (svc / ".env").read_text(encoding="utf-8")
    assert "GRAPHITI_BACKEND=graphiti_core" in text
    assert not result.updated
    assert any("GRAPHITI_BACKEND" in c for c in result.diverged)
    assert "local='graphiti_core'" in result.diverged[0]
    assert "example='orion_postgres'" in result.diverged[0]


def test_sync_file_force_overwrites_diverged_key(tmp_path: Path) -> None:
    svc = tmp_path / "orion-graphiti-adapter"
    svc.mkdir()
    (svc / ".env_example").write_text("GRAPHITI_BACKEND=orion_postgres\n", encoding="utf-8")
    (svc / ".env").write_text("GRAPHITI_BACKEND=graphiti_core\n", encoding="utf-8")

    result = sync_file(
        svc / ".env", svc / ".env_example", dry_run=False, all_keys=False, force=True
    )

    text = (svc / ".env").read_text(encoding="utf-8")
    assert "GRAPHITI_BACKEND=orion_postgres" in text
    assert not result.diverged
    assert any("GRAPHITI_BACKEND" in c for c in result.updated)


def test_sync_file_missing_key_auto_added_default_and_force(tmp_path: Path) -> None:
    for force in (False, True):
        svc = tmp_path / f"orion-graphiti-adapter-{force}"
        svc.mkdir()
        (svc / ".env_example").write_text(
            "GRAPHITI_BACKEND=orion_postgres\nCRYSTALLIZER_NEW_KEY=example_value\n",
            encoding="utf-8",
        )
        (svc / ".env").write_text("GRAPHITI_BACKEND=orion_postgres\n", encoding="utf-8")

        result = sync_file(
            svc / ".env", svc / ".env_example", dry_run=False, all_keys=False, force=force
        )

        text = (svc / ".env").read_text(encoding="utf-8")
        assert "CRYSTALLIZER_NEW_KEY=example_value" in text
        assert any("CRYSTALLIZER_NEW_KEY" in c for c in result.updated)
        assert not result.diverged


# --- worktree resolution (2026-07-31) -------------------------------------
#
# `.env` is gitignored, so it exists only in the primary checkout. CLAUDE.md
# mandates all work happen in a linked worktree, so running this script the way
# the contract instructs made it a silent no-op: 24 services reported
# `skip <name>: no .env` and it exited 0. A real divergence
# (EQUILIBRIUM_METACOG_TRANSPORT_BUS_SYNAPTIC_ERROR_THRESHOLD left at the retired
# metric's 1.0 after PR #1542 moved the template to 0.15) went unreported, and a
# detector that could not fire shipped with the parity gate reporting clean.


def test_main_worktree_root_resolves_primary_checkout_from_a_linked_worktree(tmp_path):
    """A linked worktree must resolve `.env` back to the primary checkout."""
    import subprocess as sp

    primary = tmp_path / "primary"
    (primary / "services").mkdir(parents=True)
    sp.run(["git", "init", "-q", str(primary)], check=True)
    sp.run(["git", "-C", str(primary), "config", "user.email", "t@t"], check=True)
    sp.run(["git", "-C", str(primary), "config", "user.name", "t"], check=True)
    (primary / "README.md").write_text("x\n")
    sp.run(["git", "-C", str(primary), "add", "-A"], check=True)
    sp.run(["git", "-C", str(primary), "commit", "-qm", "init"], check=True)

    linked = tmp_path / "linked"
    sp.run(
        ["git", "-C", str(primary), "worktree", "add", "-q", "-b", "wt", str(linked)],
        check=True,
    )

    assert sync_mod.main_worktree_root(linked).resolve() == primary.resolve()
    # Idempotent from the primary checkout itself.
    assert sync_mod.main_worktree_root(primary).resolve() == primary.resolve()


def test_main_worktree_root_falls_back_outside_a_git_repo(tmp_path):
    """No git, no repo, no surprises -- behave exactly as before."""
    plain = tmp_path / "plain"
    plain.mkdir()
    assert sync_mod.main_worktree_root(plain) == plain


def test_main_worktree_root_falls_back_when_services_dir_is_absent(tmp_path):
    """Guard against resolving to something that is not this repo.

    A bare/odd git layout must not silently redirect `.env` writes somewhere
    unrelated -- the `services/` probe is what makes the redirect safe.
    """
    import subprocess as sp

    repo = tmp_path / "norepo"
    repo.mkdir()
    sp.run(["git", "init", "-q", str(repo)], check=True)
    assert sync_mod.main_worktree_root(repo) == repo


def test_camera_rtsp_urls_never_synced() -> None:
    # They carry camera credentials; a --force sync must not replace a live URL
    # with the template placeholder.
    assert {"REOLINK_URL", "WALKWAY_RTSP_URL"} <= NEVER_SYNC_KEYS


def test_gpu_pool_keys_are_reached_by_the_default_sync() -> None:
    """Every key the GPU pool cutover added must be synced by the default command: a key no
    prefix matches is skipped silently, with a "No changes needed" that looks like a pass."""
    assert "orion-gpu-pool" in sync_mod.DEFAULT_SERVICES
    for service, prefix_filter in (("orion-llm-gateway", ("GPU_POOL_", "LLM_GATEWAY_POOL_", "LLM_GATEWAY_EXECUTOR_")),
                                   ("orion-gpu-pool", ("GPU_POOL_",))):
        keys = [k for k in sync_mod.parse_kv(ROOT / "services" / service / ".env_example")
                if k.startswith(prefix_filter) and k not in NEVER_SYNC_KEYS]   # a secret is left alone on purpose
        assert keys, service
        for key in keys:
            assert should_sync_key(key, all_keys=False), key


def test_retired_ladder_services_and_their_prefixes_are_gone() -> None:
    """Ladder retirement PR 6 (2026-11-07): the proposal, policy and dispatch services are deleted.
    A default sync must not visit their directories, and their prefixes must not linger."""
    for service in ("orion-proposal-runtime", "orion-policy-runtime", "orion-execution-dispatch-runtime"):
        assert service not in sync_mod.DEFAULT_SERVICES
    for prefix in ("POLICY_RECONCILE_FULL_SWEEP_HOUR_UTC", "DISPATCH_RECONCILE_WINDOW_SEC",
                   "TRANSPORT_PROPOSAL_MODE"):
        assert not should_sync_key(prefix, all_keys=False), prefix


def test_secret_values_never_printed(tmp_path) -> None:
    """A diverged/forced/added secret must be reported by key only, never by value."""
    svc = tmp_path / "svc"
    svc.mkdir()
    live, example = "ghp_LIVEsecretVALUE123", "ghp_EXAMPLEsecretVALUE456"
    (svc / ".env_example").write_text(
        f"COCREATION_SIGNALS_GH_TOKEN={example}\nNEW_API_KEY=example-key-789\nPLAIN_LEVEL=info\n"
    )
    (svc / ".env").write_text(f"COCREATION_SIGNALS_GH_TOKEN={live}\nPLAIN_LEVEL=debug\n")

    diverged = sync_file(svc / ".env", svc / ".env_example", dry_run=True, all_keys=True)
    forced = sync_file(svc / ".env", svc / ".env_example", dry_run=True, all_keys=True, force=True)
    report = "\n".join(diverged.diverged + diverged.updated + forced.updated)

    for secret in (live, example, "example-key-789"):
        assert secret not in report
    assert "COCREATION_SIGNALS_GH_TOKEN" in report and "NEW_API_KEY" in report
    assert "'debug'" in report and "'info'" in report

    sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=True, force=True)
    assert f"COCREATION_SIGNALS_GH_TOKEN={example}" in (svc / ".env").read_text()


def test_the_gpu_debug_key_is_never_printed_or_flattened(tmp_path) -> None:
    """scripts/gpu_debug_lane.py init-key writes it to the live .env; the template keeps it empty."""
    svc, key = tmp_path / "svc", "f0" * 32
    svc.mkdir()
    (svc / ".env_example").write_text("GPU_POOL_DEBUG_KEY=\nGPU_POOL_DEBUG_IDLE_SEC=1800\n")
    (svc / ".env").write_text(f"GPU_POOL_DEBUG_KEY={key}\n")
    for force in (False, True):
        r = sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=True, force=force)
        assert key not in repr([r.updated, r.diverged, r.entry_diverged, r.live_only, r.dropped_on_force, r.skipped, r.refused])
        assert f"GPU_POOL_DEBUG_KEY={key}" in (svc / ".env").read_text()
    assert key not in sync_mod.display_value("GPU_POOL_DEBUG_KEY", key)


def test_display_value_masks_url_passwords_and_pass_keys_but_not_token_budgets() -> None:
    from sync_local_env_from_example import display_value

    shown = display_value("POSTGRES_URI", "postgresql://orion:hunter2pw@db:5432/orion")
    assert "hunter2pw" not in shown and "orion:***@db:5432" in shown
    assert "pw123" not in display_value("GRAPHDB_PASS", "pw123")
    assert "AKIA" not in display_value("LIGHTDASH_S3_ACCESS_KEY", "AKIAxyz")
    assert display_value("LLM_CHAT_GENERAL_MAX_TOKENS", "4096") == "'4096'"
    assert display_value("ORION_STATE_KEY", "orion:state") == "'orion:state'"
    assert display_value("ORION_BUS_URL", "redis://100.92.216.81:6379/0") == "'redis://100.92.216.81:6379/0'"


def test_energy_keys_are_reached_by_the_default_sync() -> None:
    """orion-energy was absent from DEFAULT_SERVICES and no prefix matched ENERGY_: the default
    run skipped all its keys while reporting other services, which read as a pass."""
    assert "orion-energy" in sync_mod.DEFAULT_SERVICES
    keys = [k for k in sync_mod.parse_kv(ROOT / "services" / "orion-energy" / ".env_example")
            if k.startswith("ENERGY_")]
    assert len(keys) >= 14, keys
    for key in keys:
        if key in NEVER_SYNC_KEYS:
            continue
        assert should_sync_key(key, all_keys=False), key


def test_energy_usage_point_id_never_synced_even_with_force(tmp_path: Path) -> None:
    """The template ships ENERGY_USAGE_POINT_ID empty; the live value identifies the house's
    meter. --force must never flatten a pasted value back to that placeholder."""
    assert "ENERGY_USAGE_POINT_ID" in NEVER_SYNC_KEYS
    assert should_sync_key("ENERGY_USAGE_POINT_ID", all_keys=True) is False
    svc = tmp_path / "orion-energy"
    svc.mkdir()
    (svc / ".env_example").write_text("ENERGY_USAGE_POINT_ID=\nENERGY_STAKES_NEAR_RATIO=0.95\n", encoding="utf-8")
    (svc / ".env").write_text("ENERGY_USAGE_POINT_ID=up-123\nENERGY_STAKES_NEAR_RATIO=0.9\n", encoding="utf-8")

    result = sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=True, force=True)

    text = (svc / ".env").read_text(encoding="utf-8")
    assert "ENERGY_USAGE_POINT_ID=up-123\n" in text
    assert "ENERGY_STAKES_NEAR_RATIO=0.95" in text
    assert not any("ENERGY_USAGE_POINT_ID" in c for c in result.updated + result.diverged)


def test_world_settlement_key_reaches_local_env_after_the_move_to_sql_writer() -> None:
    """World-action settle scoring moved from the retired feedback runtime to sql-writer (2026-11-04)."""
    assert "orion-sql-writer" in sync_mod.DEFAULT_SERVICES
    assert "orion-feedback-runtime" not in sync_mod.DEFAULT_SERVICES
    keys = sync_mod.parse_kv(ROOT / "services" / "orion-sql-writer" / ".env_example")
    assert "SQL_WRITER_WORLD_SETTLEMENT_INTERVAL_SEC" in keys
    assert should_sync_key("SQL_WRITER_WORLD_SETTLEMENT_INTERVAL_SEC", all_keys=False)


# --- env sync hardening (2026-11-29) -----------------------------------------
#
# Blanket --force flattened live values twice (2026-09-03, 2026-09-08). Now:
# named --force-keys, a stale-branch guard, a backup before every write, a lock
# and an atomic write, and a read-only --check that fails only on keys this
# branch changed. Spec: docs/superpowers/specs/2026-11-29-env-sync-hardening-proposal.md

GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_TERMINAL_PROMPT": "0"}
SCRIPT = ROOT / "scripts" / "sync_local_env_from_example.py"
SECRET = "ghp_LIVEsecretVALUE123"


def _g(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=cwd, env=GIT_ENV, check=True,
                          capture_output=True, text=True).stdout


def _repo(tmp_path: Path, templates: dict[str, str], *, remote: bool = True) -> tuple[Path, Path]:
    """An upstream repo on main holding the templates, and a clone on branch feat/x (contains origin/main).
    remote=False: a plain repo with no origin at all."""
    up = tmp_path / "upstream"
    for svc, text in templates.items():
        (up / "services" / svc).mkdir(parents=True)
        (up / "services" / svc / ".env_example").write_text(text, encoding="utf-8")
    _g(up, "init", "-q", "-b", "main")
    _g(up, "add", "-A")
    _g(up, "commit", "-qm", "base")
    if not remote:
        return up, up
    work = tmp_path / "work"
    _g(tmp_path, "clone", "-q", str(up), str(work))
    _g(work, "switch", "-qc", "feat/x")
    return up, work


def _live(tmp_path: Path, envs: dict[str, str]) -> Path:
    root = tmp_path / "live"
    for svc, text in envs.items():
        (root / "services" / svc).mkdir(parents=True, exist_ok=True)
        (root / "services" / svc / ".env").write_text(text, encoding="utf-8")
    return root


def _run(monkeypatch, capsys, root: Path, live: Path, tmp_path: Path, *argv: str) -> tuple[int, str]:
    monkeypatch.setattr(sync_mod, "ROOT", root)
    code = sync_mod.main([*argv, "--env-root", str(live), "--backup-dir", str(tmp_path / "bk"),
                          "--lock-file", str(tmp_path / "env-sync.lock")])
    out = capsys.readouterr()
    return code, out.out + out.err


def _env(live: Path, svc: str) -> Path:
    return live / "services" / svc / ".env"


def test_force_flag_exits_with_force_keys_usage(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": f"ZZ_LEVEL=info\nZZ_GH_TOKEN=ghp_EXAMPLE\n"})
    live = _live(tmp_path, {"svc": f"ZZ_LEVEL=debug\nZZ_GH_TOKEN={SECRET}\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force", "--all-keys", "svc")
    assert code == 2
    assert "--force-keys KEY" in out and "svc: ZZ_LEVEL" in out and "svc: ZZ_GH_TOKEN" in out
    assert SECRET not in out and "ghp_EXAMPLE" not in out
    assert _env(live, "svc").read_bytes() == before and not (tmp_path / "bk").exists()


def test_force_keys_overwrites_only_named_key(tmp_path, monkeypatch, capsys):
    # Keys outside every sync prefix: naming the key is the decision.
    assert not should_sync_key("ZZ_ALPHA", all_keys=False)
    _, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\nZZ_BETA=new\n"})
    live = _live(tmp_path, {"svc": "# keep me\nZZ_ALPHA=old\nZZ_BETA=old\n"})
    os.chmod(_env(live, "svc"), 0o640)
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA")
    assert code == 2 and "needs explicit service names" in out   # no services named
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 0, out
    assert _env(live, "svc").read_text() == "# keep me\nZZ_ALPHA=new\nZZ_BETA=old\n"
    assert stat.S_IMODE(_env(live, "svc").stat().st_mode) == 0o640   # mode kept across os.replace
    assert "backup: " in out and "restore: cp " in out
    assert len(list((tmp_path / "bk").glob("svc.env.*"))) == 1


def test_force_keys_refuses_never_sync_key(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ORION_BUS_URL=redis://1.2.3.4:6379/0\nZZ_ALPHA=new\n"})
    live = _live(tmp_path, {"svc": "ORION_BUS_URL=redis://100.92.216.81:6379/0\nZZ_ALPHA=old\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ORION_BUS_URL,ZZ_ALPHA", "svc")
    assert code == 1 and "ORION_BUS_URL is in NEVER_SYNC_KEYS" in out and "nothing was written" in out
    assert _env(live, "svc").read_bytes() == before and not (tmp_path / "bk").exists()


@pytest.mark.parametrize("template_value", ["", "CHANGE_ME", "'changeme'", "<your-key>", "REPLACE_ME"])
def test_force_keys_refuses_empty_or_change_me_over_live_value(tmp_path, monkeypatch, capsys, template_value):
    _, work = _repo(tmp_path, {"svc": f"ZZ_ADMIN_KEY={template_value}\nZZ_EMPTY_LIVE={template_value}\n"})
    live = _live(tmp_path, {"svc": f"ZZ_ADMIN_KEY={SECRET}\nZZ_EMPTY_LIVE=\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ADMIN_KEY", "svc")
    assert code == 1 and "ZZ_ADMIN_KEY would replace a non-empty live value" in out
    assert SECRET not in out and _env(live, "svc").read_bytes() == before
    # A placeholder over an EMPTY live value destroys nothing: allowed.
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_EMPTY_LIVE", "svc")
    assert code == 0, out
    assert sync_mod.parse_kv(_env(live, "svc"))["ZZ_ADMIN_KEY"] == SECRET


def test_overwrite_refused_when_branch_lacks_origin_main(tmp_path, monkeypatch, capsys):
    up, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\nZZ_ADD=1\n"})
    (up / "README.md").write_text("main moved on\n")
    _g(up, "add", "-A")
    _g(up, "commit", "-qm", "main moves")   # feat/x no longer contains origin/main after the fetch
    live = _live(tmp_path, {"svc": "ZZ_ALPHA=old\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 1 and "does not contain origin/main" in out and "Rebase on origin/main" in out
    assert _env(live, "svc").read_bytes() == before and not (tmp_path / "bk").exists()
    # Adding a missing key needs no guard: adding cannot destroy a value.
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 0 and "ZZ_ADD=1" in _env(live, "svc").read_text() and "ZZ_ALPHA=old" in _env(live, "svc").read_text()
    # The per-command override writes, and logs time, service and key names (no values).
    monkeypatch.setenv("ORION_ALLOW_STALE_ENV_OVERWRITE", "1")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 0, out
    assert "ZZ_ALPHA=new" in _env(live, "svc").read_text()
    lines = (tmp_path / "bk" / "overrides.log").read_text().splitlines()
    assert [ln.split("\t")[1] for ln in lines] == ["--allow-untouched", "ORION_ALLOW_STALE_ENV_OVERWRITE=1"]
    stamp, flag, svc, keys, branch = lines[1].split("\t")
    assert stamp.endswith("Z") and flag == "ORION_ALLOW_STALE_ENV_OVERWRITE=1" and (svc, keys) == ("svc", "ZZ_ALPHA")
    assert branch == "feat/x"
    assert stat.S_IMODE((tmp_path / "bk" / "overrides.log").stat().st_mode) == 0o600


def test_overwrite_uses_cached_origin_main_when_fetch_fails_and_refuses_with_no_ref(tmp_path, monkeypatch, capsys):
    up, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\n"})
    shutil.move(str(up), str(tmp_path / "gone"))   # fetch fails; the cached ref is still an ancestor
    live = _live(tmp_path, {"svc": "ZZ_ALPHA=old\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 0, out
    assert "git fetch origin main failed or timed out; using cached origin/main" in out
    # No origin at all: refuse.
    lone = tmp_path / "lone"
    lone.mkdir()
    _, plain = _repo(lone, {"svc": "ZZ_ALPHA=newer\n"}, remote=False)
    code, out = _run(monkeypatch, capsys, plain, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 1 and "no origin/main ref" in out and "ZZ_ALPHA=new\n" in _env(live, "svc").read_text()


def test_backup_written_0600_before_add_and_pruned_to_cap(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ZZ_ADD=1\n", "other": "ZZ_ADD=1\n"})
    live = _live(tmp_path, {"svc": "A=1\r\nB=2", "other": "ZZ_ADD=1\n"})   # odd bytes: CRLF, no final newline
    before = _env(live, "svc").read_bytes()
    bk = tmp_path / "bk"
    bk.mkdir()
    olds = [bk / f"svc.env.2020010{d}T000000Z" for d in range(1, 10)] + \
           [bk / f"svc.env.202002{d:02d}T000000Z" for d in range(1, 23)]
    for p in olds:   # 31 older backups
        p.write_text("old")
    (bk / "other.env.20200101T000000Z").write_text("keep")
    (bk / "svc-extra.env.20200101T000000Z").write_text("keep")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 0, out
    mine = sorted(p for p in bk.iterdir() if p.name.startswith("svc.env."))
    assert len(mine) == 30
    newest = mine[-1]
    assert newest.read_bytes() == before                     # the exact pre-write bytes
    assert stat.S_IMODE(newest.stat().st_mode) == 0o600
    assert stat.S_IMODE(bk.stat().st_mode) == 0o700
    assert olds[0] not in mine and olds[1] not in mine       # the two oldest pruned (31 + 1 new - 30)
    assert (bk / "other.env.20200101T000000Z").exists() and (bk / "svc-extra.env.20200101T000000Z").exists()
    assert f"backup: {newest}" in out and f"restore: cp {newest} {_env(live, 'svc')}" in out


def test_no_write_when_the_backup_fails(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ZZ_ADD=1\n"})
    live = _live(tmp_path, {"svc": "A=1\n"})
    (tmp_path / "bk").write_text("a file where the backup dir should be")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 1 and "Backup failed" in out and "nothing was written" in out
    assert _env(live, "svc").read_text() == "A=1\n"


def test_check_writes_nothing_and_never_prints_secret_values(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ZZ_GH_TOKEN=ghp_OLDexample\nZZ_LEVEL=info\n"})
    (work / "services" / "svc" / ".env_example").write_text(
        "ZZ_GH_TOKEN=ghp_NEWexampleVALUE\nZZ_LEVEL=info\nZZ_NEW_API_KEY=example-key-789\n")
    live = _live(tmp_path, {"svc": f"ZZ_GH_TOKEN={SECRET}\nZZ_LEVEL=debug\n"})
    before = _env(live, "svc").read_bytes()
    mtime = _env(live, "svc").stat().st_mtime_ns
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "--all-keys", "svc")
    assert code == 1
    for secret in (SECRET, "ghp_NEWexampleVALUE", "ghp_OLDexample", "example-key-789", "debug", "'info'"):
        assert secret not in out
    assert "svc: ZZ_GH_TOKEN" in out and "svc: ZZ_NEW_API_KEY" in out
    assert _env(live, "svc").read_bytes() == before and _env(live, "svc").stat().st_mtime_ns == mtime
    assert not (tmp_path / "bk").exists() and not (tmp_path / "env-sync.lock").exists()


def test_check_fails_on_branch_changed_key_and_passes_on_untouched_divergence(tmp_path, monkeypatch, capsys):
    in_scope = f"{sync_mod.SYNC_PREFIXES[0]}HARDENING_PROBE"
    assert should_sync_key(in_scope, all_keys=False)
    _, work = _repo(tmp_path, {"svc": f"ZZ_OLD=1\n{in_scope}=1\n"})
    live = _live(tmp_path, {"svc": f"ZZ_OLD=2\n{in_scope}=1\n"})
    template = work / "services" / "svc" / ".env_example"
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    # ZZ_OLD is out of default scope, so this run never compared it; an all-keys check counts it.
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "--all-keys", "svc")
    assert code == 0 and "Diverged on keys this branch did not touch: 1" in out
    template.write_text(f"ZZ_OLD=1\n{in_scope}=1\nZZ_BRANCH_NEW=5\n")   # uncommitted branch edit counts
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and "FAIL branch key missing from the live .env:\n  svc: ZZ_BRANCH_NEW" in out
    _env(live, "svc").write_text(f"ZZ_OLD=2\n{in_scope}=1\nZZ_BRANCH_NEW=6\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and "FAIL branch key differs in the live .env:\n  svc: ZZ_BRANCH_NEW" in out
    _env(live, "svc").write_text(f"ZZ_OLD=2\n{in_scope}=1\nZZ_BRANCH_NEW=5\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    # Case (b): an in-scope key missing from the live .env fails even when the branch did not touch it.
    _env(live, "svc").write_text("ZZ_OLD=2\nZZ_BRANCH_NEW=5\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and f"FAIL in-scope key missing from the live .env:\n  svc: {in_scope}" in out


def test_check_exits_2_when_it_cannot_find_branch_keys(tmp_path, monkeypatch, capsys):
    _, plain = _repo(tmp_path, {"svc": "ZZ_A=1\n"}, remote=False)
    live = _live(tmp_path, {"svc": "ZZ_A=1\n"})
    code, out = _run(monkeypatch, capsys, plain, live, tmp_path, "--check", "svc")
    assert code == 2 and "could not find the keys this branch changed" in out


def test_summary_reports_unchecked_key_count(tmp_path, monkeypatch, capsys):
    in_scope = f"{sync_mod.SYNC_PREFIXES[0]}HARDENING_PROBE"
    _, work = _repo(tmp_path, {"svc": f"{in_scope}=1\nZZ_A=1\nZZ_B=1\n", "other": "ZZ_C=1\nZZ_D=1\n",
                               "no-live-env": "ZZ_E=1\n"})
    live = _live(tmp_path, {"svc": f"{in_scope}=1\n", "other": "ZZ_C=1\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "svc")
    assert code == 0
    assert "No changes needed" not in out
    assert ("Checked 1 keys in 1 services. Not checked: 5 keys in 3 services "
            "(outside this run's services and keys). Name a service (add --all-keys for all its keys) to check it. "
            "Of those, 1 services have a template but no live .env: no-live-env.") in out
    # The "skip <svc>: no .env" note is a skip, not an update (it used to print under "Updated:").
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "svc", "no-live-env")
    assert "Updated:" not in out and "Skipped:\n  skip no-live-env: no .env" in out
    res = sync_file(live / "services" / "no-live-env" / ".env", work / "services" / "no-live-env" / ".env_example",
                    dry_run=False, all_keys=True)
    assert res.updated == [] and res.skipped == ["skip no-live-env: no .env"]


def _branch_copy(tmp_path: Path, name: str, template: str) -> Path:
    """A second 'worktree': its own copy of the script and its own template, so ROOT differs."""
    root = tmp_path / name
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / SCRIPT.name)
    (root / "services" / "svc").mkdir(parents=True)
    (root / "services" / "svc" / ".env_example").write_text(template)
    return root


def _cli(root: Path, live: Path, tmp_path: Path, *argv: str, env: dict | None = None) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(root / "scripts" / SCRIPT.name), *argv, "--env-root", str(live),
         "--backup-dir", str(tmp_path / "bk"), "--lock-file", str(tmp_path / "env-sync.lock")],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_concurrent_runs_keep_both_additions(tmp_path):
    live = _live(tmp_path, {"svc": "BASE=1\n"})
    n = 6   # two is the contract; six makes a lost update far likelier if the lock ever breaks
    roots = [_branch_copy(tmp_path, f"branch{i}", f"BASE=1\nZZ_NEW_{i}=v{i}\n") for i in range(n)]
    procs = [_cli(r, live, tmp_path, "--all-keys", "svc") for r in roots]
    outs = [p.communicate(timeout=60)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), outs
    final = sync_mod.parse_kv(_env(live, "svc"))
    assert final["BASE"] == "1" and all(final[f"ZZ_NEW_{i}"] == f"v{i}" for i in range(n)), final
    assert len(list((tmp_path / "bk").glob("svc.env.*"))) == n   # one backup per write, none overwritten


def test_a_held_lock_makes_a_writing_run_wait_then_refuse(tmp_path):
    live = _live(tmp_path, {"svc": "BASE=1\n"})
    root = _branch_copy(tmp_path, "branch", "BASE=1\nZZ_NEW=1\n")
    lock = tmp_path / "env-sync.lock"
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        proc = _cli(root, live, tmp_path, "--all-keys", "svc", env={"ORION_ENV_SYNC_LOCK_WAIT_S": "0.3"})
        out = proc.communicate(timeout=30)[0]
    assert proc.returncode == 1 and "another env sync holds" in out
    assert _env(live, "svc").read_text() == "BASE=1\n"


def test_lifecycle_add_diverge_check_force_keys_check_restore(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ZZ_KEEP=1\n"})
    live = _live(tmp_path, {"svc": "ZZ_KEEP=1\n"})
    template = work / "services" / "svc" / ".env_example"
    template.write_text("ZZ_KEEP=1\nZZ_FEATURE_FLAG=on\n")              # the branch adds a key
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and "svc: ZZ_FEATURE_FLAG" in out
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_FEATURE_FLAG", "svc")   # add
    assert code == 0 and sync_mod.parse_kv(_env(live, "svc"))["ZZ_FEATURE_FLAG"] == "on"
    _env(live, "svc").write_text(_env(live, "svc").read_text().replace("ZZ_FEATURE_FLAG=on", "ZZ_FEATURE_FLAG=off"))
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")                       # diverged by hand
    assert code == 1 and "FAIL branch key differs in the live .env:\n  svc: ZZ_FEATURE_FLAG" in out
    pre_write = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_FEATURE_FLAG", "svc")   # fix
    assert code == 0, out
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    newest = sorted((tmp_path / "bk").glob("svc.env.*"))[-1]
    shutil.copyfile(newest, _env(live, "svc"))                          # the printed restore: cp <backup> <live>
    assert _env(live, "svc").read_bytes() == pre_write


# --- review findings (2026-11-29) -------------------------------------------------------------


def test_check_passes_a_branch_credential_key_the_host_filled_in(tmp_path, monkeypatch, capsys):
    """Template ships ZZ_API_TOKEN empty; the operator pasted the real value. --force-keys refuses to
    flatten it, so --check must not demand it either, or the check could never pass."""
    _, work = _repo(tmp_path, {"svc": "ZZ_OLD=1\n"})
    (work / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_API_TOKEN=\nZZ_DB_PASS=CHANGE_ME\n")
    live = _live(tmp_path, {"svc": f"ZZ_OLD=1\nZZ_API_TOKEN={SECRET}\nZZ_DB_PASS=hunter2\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    assert SECRET not in out and "hunter2" not in out
    _env(live, "svc").write_text("ZZ_OLD=1\nZZ_DB_PASS=hunter2\n")   # missing entirely: still a failure
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and "svc: ZZ_API_TOKEN" in out


def test_an_indented_live_key_is_seen_and_never_duplicated(tmp_path):
    svc = tmp_path / "svc"
    svc.mkdir()
    (svc / ".env_example").write_text("ZZ_A=new\n")
    (svc / ".env").write_text("  ZZ_A=old\n")
    res = sync_file(svc / ".env", svc / ".env_example", dry_run=False, all_keys=True)
    assert res.updated == [] and any("ZZ_A" in d for d in res.diverged)
    assert (svc / ".env").read_text() == "  ZZ_A=old\n"


def test_dry_run_force_keys_reports_the_stale_branch_refusal(tmp_path, monkeypatch, capsys):
    up, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\n"})
    (up / "README.md").write_text("main moved on\n")
    _g(up, "add", "-A")
    _g(up, "commit", "-qm", "main moves")
    live = _live(tmp_path, {"svc": "ZZ_ALPHA=old\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--dry-run", "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 1 and "does not contain origin/main" in out and "ZZ_ALPHA=old" in _env(live, "svc").read_text()


def test_override_is_logged_only_after_the_backup_succeeds(tmp_path, monkeypatch, capsys):
    up, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\n"})
    (up / "README.md").write_text("main moved on\n")
    _g(up, "add", "-A")
    _g(up, "commit", "-qm", "main moves")
    live = _live(tmp_path, {"svc": "ZZ_ALPHA=old\n"})
    monkeypatch.setenv("ORION_ALLOW_STALE_ENV_OVERWRITE", "1")
    monkeypatch.setattr(sync_mod, "backup_env", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 1 and "Backup failed" in out
    assert not (tmp_path / "bk" / "overrides.log").exists() and "ZZ_ALPHA=old" in _env(live, "svc").read_text()


def test_a_failed_write_names_what_was_written_and_how_to_restore(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"a": "ZZ_ADD=1\n", "b": "ZZ_ADD=1\n"})
    live = _live(tmp_path, {"a": "X=1\n", "b": "X=1\n"})
    real = sync_mod.atomic_write

    def flaky(path, text):
        if path.parent.name == "b":
            raise OSError("disk full")
        real(path, text)

    monkeypatch.setattr(sync_mod, "atomic_write", flaky)
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "a", "b")
    assert code == 1 and "Write failed for b" in out and "Written before it: a." in out
    assert out.count("restore: cp ") == 2 and _env(live, "b").read_text() == "X=1\n"


def test_check_records_ok_only_on_a_pass_and_cannot_run_on_exit_2(tmp_path, monkeypatch, capsys):
    """The draft-PR gate keys on these lines: `<utc> <branch> <head-sha> ok` only on exit 0."""
    _, work = _repo(tmp_path, {"svc": "ZZ_OLD=1\n"})
    live = _live(tmp_path, {"svc": "ZZ_OLD=1\n"})
    log = tmp_path / "bk" / "check.log"
    (work / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_NEW=1\n")
    _g(work, "commit", "-qam", "new key")
    head = _g(work, "rev-parse", "HEAD").strip()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and not log.exists()                         # a failure writes no line
    _env(live, "svc").write_text("ZZ_OLD=1\nZZ_NEW=1\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    assert log.read_text().splitlines()[-1].split()[1:4] == ["feat/x", head, "ok"]
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert sync_mod.check_log_has_ok(head, log) and not sync_mod.check_log_has_ok("0" * 40, log)
    _env(live, "svc").unlink()                                    # no live .env: cannot run
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 2 and log.read_text().splitlines()[-1].split()[3] == "cannot-run"
    assert not sync_mod.check_log_has_ok("", log) and not sync_mod.check_log_has_ok(head, tmp_path / "absent.log")


def test_a_pruned_backup_stays_gone_after_the_next_run(tmp_path, monkeypatch, capsys):
    """Spec rollback section: a pruned backup must not come back (no sweep or sync resurrects it)."""
    _, work = _repo(tmp_path, {"svc": "ZZ_A=1\n"})
    live = _live(tmp_path, {"svc": "B=1\n"})
    bk = tmp_path / "bk"
    bk.mkdir()
    olds = [bk / f"svc.env.2020{m:02d}01T000000Z" for m in range(1, 13)] + \
           [bk / f"svc.env.2021{m:02d}01T000000Z" for m in range(1, 13)] + \
           [bk / f"svc.env.2022{m:02d}01T000000Z" for m in range(1, 7)]
    for p in olds:   # exactly the cap
        p.write_text("old")
    assert len(olds) == sync_mod.BACKUP_KEEP
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 0, out
    assert not olds[0].exists()
    (work / "services" / "svc" / ".env_example").write_text("ZZ_A=1\nZZ_B=1\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 0 and not olds[0].exists() and not olds[1].exists()
    assert len([p for p in bk.iterdir() if p.name.startswith("svc.env.")]) == sync_mod.BACKUP_KEEP


def test_check_with_uncommitted_template_edits_records_dirty_not_ok(tmp_path, monkeypatch, capsys):
    """The ok line names HEAD; a pass that read uncommitted edits must not certify HEAD."""
    _, work = _repo(tmp_path, {"svc": "ZZ_OLD=1\n"})
    live = _live(tmp_path, {"svc": "ZZ_OLD=1\nZZ_NEW=1\n"})
    (work / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_NEW=1\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0 and "uncommitted .env_example edits" in out
    log = tmp_path / "bk" / "check.log"
    head = _g(work, "rev-parse", "HEAD").strip()
    assert log.read_text().split()[3] == "dirty" and not sync_mod.check_log_has_ok(head, log)
    _g(work, "commit", "-qam", "new key")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    head = _g(work, "rev-parse", "HEAD").strip()
    assert code == 0 and sync_mod.check_log_has_ok(head, log)


def test_check_scoped_to_one_service_still_covers_every_template_the_branch_touched(tmp_path, monkeypatch, capsys):
    """Orion's review of #4074, q3: naming services narrows the scope check only; branch keys are always compared."""
    _, work = _repo(tmp_path, {"svc": "ZZ_OLD=1\n", "other": "ZZ_X=1\n"})
    live = _live(tmp_path, {"svc": "ZZ_OLD=1\n", "other": "ZZ_X=1\n"})
    (work / "services" / "svc" / ".env_example").write_text("ZZ_OLD=1\nZZ_NEW=1\n")
    _g(work, "commit", "-qam", "svc key")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "other")
    assert code == 1 and "svc: ZZ_NEW" in out and not (tmp_path / "bk" / "check.log").exists()


def test_force_keys_refuses_a_key_this_branch_did_not_change(tmp_path, monkeypatch, capsys):
    """Orion's review of #4074, round 2 q1: naming a key is the decision only for keys this branch changed."""
    _, work = _repo(tmp_path, {"svc": "ZZ_ALPHA=new\nZZ_BETA=new\n"})
    live = _live(tmp_path, {"svc": "ZZ_ALPHA=old\nZZ_BETA=old\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 1 and "did not change" in out and "svc: ZZ_ALPHA" in out
    assert _env(live, "svc").read_bytes() == before and not (tmp_path / "bk").exists()
    # A key this branch changed goes through without the flag.
    (work / "services" / "svc" / ".env_example").write_text("ZZ_ALPHA=newer\nZZ_BETA=new\n")
    _g(work, "commit", "-qam", "alpha")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_ALPHA", "svc")
    assert code == 0 and "ZZ_ALPHA=newer" in _env(live, "svc").read_text()
    # --allow-untouched works and is logged.
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_BETA", "svc")
    assert code == 0 and "ZZ_BETA=new" in _env(live, "svc").read_text()
    log = (tmp_path / "bk" / "overrides.log").read_text()
    assert "--allow-untouched\tsvc\tZZ_BETA" in log and "old" not in log


class _ThreadLib:
    def __init__(self, threads):
        self.threads, self.replies = threads, []

    def hooks_enabled(self):
        return True

    def pr_info(self, ref, **kw):
        return {"number": 7, "headRefName": "feat/x"} if self.threads is not None else None

    def threads_for_pr(self, number, **kw):
        return self.threads or []

    def session_id_from(self, payload):
        return "manual"

    def reply(self, thread_id, body, **kw):
        self.replies.append((thread_id, body, kw.get("waiver")))


def test_live_value_waiver_is_posted_to_orions_thread_with_names_not_values(tmp_path, monkeypatch, capsys):
    """Orion's review of #4074, round 3 q1: an overwrite with a guard waived is posted where Orion reads."""
    _, work = _repo(tmp_path, {"svc": "ZZ_BETA=new\n"})
    live = _live(tmp_path, {"svc": "ZZ_BETA=old_secretish\n"})
    fake = _ThreadLib([{"thread_id": "t1", "pr_number": 7}])
    monkeypatch.setattr(sync_mod, "_thread_lib", lambda: fake)
    monkeypatch.setenv("ORION_SESSION_THREADS_HOOKS", "1")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_BETA", "svc")
    assert code == 0 and "Posted to Orion's thread t1" in out
    (tid, body, waiver), = fake.replies
    assert tid == "t1" and waiver is True and "--allow-untouched on svc (ZZ_BETA)" in body
    assert "old_secretish" not in body and "new" not in body.split("(ZZ_BETA)")[1]
    # No PR yet: nothing posted, and the output says the ready gate will post it.
    fake2 = _ThreadLib(None)
    monkeypatch.setattr(sync_mod, "_thread_lib", lambda: fake2)
    _env(live, "svc").write_text("ZZ_BETA=old\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_BETA", "svc")
    assert code == 0 and not fake2.replies and "posts it to Orion when the PR is marked ready" in out


def test_ok_line_names_host_and_env_root_and_a_scratch_root_does_not_certify(tmp_path, monkeypatch, capsys):
    """Orion's review of #4074, round 2 q4: an ok minted against a made-up .env must not pass the gate."""
    _, work = _repo(tmp_path, {"svc": "ZZ_OLD=1\n"})
    scratch = _live(tmp_path, {"svc": "ZZ_OLD=1\n"})
    code, out = _run(monkeypatch, capsys, work, scratch, tmp_path, "--check", "svc")
    assert code == 0, out
    log = tmp_path / "bk" / "check.log"
    line = log.read_text().splitlines()[-1]
    head = _g(work, "rev-parse", "HEAD").strip()
    assert " host=" in line and line.endswith(f"env_root={scratch.resolve()}")
    assert sync_mod.check_log_has_ok(head, log, env_root=scratch)
    assert not sync_mod.check_log_has_ok(head, log, env_root=work)   # the gate asks for the primary checkout


# --- issue #4361: an unmerged removal must not leave the live .env short of main -------------

MAIN_LIST = 'ZZ_CHANNELS=["a","gone","b"]\nZZ_ROUTES={"a":"A","gone":"G"}\n'


def _removal_branch(tmp_path: Path, template: str) -> tuple[Path, Path]:
    """main lists MAIN_LIST; feat/x commits `template`."""
    up, work = _repo(tmp_path, {"svc": MAIN_LIST})
    (work / "services" / "svc" / ".env_example").write_text(template, encoding="utf-8")
    _g(work, "commit", "-qam", "change")
    return up, work


def _parity_blocks(up: Path, live: Path) -> list[str]:
    import check_env_template_parity as parity

    d = live / "services" / "svc"
    (d / ".env_example").write_text((up / "services" / "svc" / ".env_example").read_text(), encoding="utf-8")
    return parity.check_service(d)[0]


def test_unmerged_removal_keeps_entries_main_lists(tmp_path, monkeypatch, capsys):
    up, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=["a","b"]\nZZ_ROUTES={"a":"A"}\n')
    live = _live(tmp_path, {"svc": MAIN_LIST})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_CHANNELS,ZZ_ROUTES", "svc")
    assert code == 0, out
    assert _env(live, "svc").read_text() == MAIN_LIST   # nothing to add, so not even reordered
    assert "Held until merge" in out and "--force-keys ZZ_ROUTES --allow-untouched svc" in out
    assert _parity_blocks(up, live) == []
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    assert "Held until merge" in out


def test_add_and_remove_writes_the_addition_and_holds_the_removal(tmp_path, monkeypatch, capsys):
    up, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=["a","b","new"]\nZZ_ROUTES={"a":"A2"}\n')
    live = _live(tmp_path, {"svc": MAIN_LIST})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1, out   # the addition and the changed value are still required
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_CHANNELS,ZZ_ROUTES", "svc")
    assert code == 0, out
    assert _env(live, "svc").read_text() == 'ZZ_CHANNELS=["a","b","new","gone"]\nZZ_ROUTES={"a":"A2","gone":"G"}\n'
    assert _parity_blocks(up, live) == []
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out


def test_after_merge_the_printed_command_removes_the_entry(tmp_path, monkeypatch, capsys):
    after = 'ZZ_CHANNELS=["a","b"]\nZZ_ROUTES={"a":"A"}\n'
    _, work = _repo(tmp_path, {"svc": after})   # main already holds the removal
    live = _live(tmp_path, {"svc": MAIN_LIST})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path,
                     "--force-keys", "ZZ_CHANNELS,ZZ_ROUTES", "--allow-untouched", "svc")
    assert code == 0, out
    assert _env(live, "svc").read_text() == after
    assert "Held until merge" not in out


def test_host_only_entry_is_not_held() -> None:
    assert sync_mod.hold_main_entries('["a"]', '["a","host-only"]', '["a"]') == ('["a"]', [])


def test_held_value_keeps_shell_quotes() -> None:
    value, held = sync_mod.hold_main_entries("'[\"new\"]'", "'[\"gone\"]'", "'[\"gone\"]'")
    assert (value, held) == ("'[\"new\",\"gone\"]'", ["gone"])


@pytest.mark.parametrize("live_text", ["ZZ_OTHER=1\n", "ZZ_CHANNELS=\n", "ZZ_CHANNELS=[broken\n"])
def test_missing_or_unreadable_live_value_is_not_written_short(tmp_path, monkeypatch, capsys, live_text):
    _, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=["a","b"]\nZZ_ROUTES={"a":"A"}\n')
    live = _live(tmp_path, {"svc": live_text})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path,
                     "--force-keys", "ZZ_CHANNELS,ZZ_ROUTES", "svc")
    assert code == 0, out
    values = sync_mod.parse_kv(_env(live, "svc"))
    assert values["ZZ_CHANNELS"] == '["a","b","gone"]'
    assert values["ZZ_ROUTES"] == '{"a":"A","gone":"G"}'


def test_plain_sync_adding_a_missing_key_holds_main_entries(tmp_path, monkeypatch, capsys):
    _, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=["a","b"]\nZZ_ROUTES={"a":"A"}\n')
    live = _live(tmp_path, {"svc": "ZZ_OTHER=1\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--all-keys", "svc")
    assert code == 0, out
    assert sync_mod.parse_kv(_env(live, "svc"))["ZZ_CHANNELS"] == '["a","b","gone"]'
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "--all-keys", "svc")
    assert code == 0, out


def test_entry_main_added_after_the_clone_is_seen_before_planning(tmp_path, monkeypatch, capsys):
    up, work = _repo(tmp_path, {"svc": 'ZZ_CHANNELS=["a"]\n'})
    (up / "services" / "svc" / ".env_example").write_text('ZZ_CHANNELS=["a","late"]\n', encoding="utf-8")
    _g(up, "commit", "-qam", "main adds an entry")
    live = _live(tmp_path, {"svc": 'ZZ_CHANNELS=["late"]\n'})
    monkeypatch.setenv("ORION_ALLOW_STALE_ENV_OVERWRITE", "1")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path,
                     "--force-keys", "ZZ_CHANNELS", "--allow-untouched", "svc")
    assert code == 0, out
    assert sync_mod.parse_kv(_env(live, "svc"))["ZZ_CHANNELS"] == '["a","late"]'


def test_unreadable_main_template_refuses_a_structured_overwrite(tmp_path, monkeypatch, capsys):
    _, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=["a","b"]\nZZ_ROUTES={"a":"A"}\n')
    live = _live(tmp_path, {"svc": MAIN_LIST})

    def broken(*_a):
        raise sync_mod.EnvCheckError("git show origin/main failed")

    monkeypatch.setattr(sync_mod, "main_template", broken)
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_CHANNELS", "svc")
    assert code == 1, out
    assert "could not be read" in out
    assert _env(live, "svc").read_text() == MAIN_LIST


# --- Orion's review of PR #4365 ----------------------------------------------


def test_gate_blocks_a_live_value_that_lost_its_shape(tmp_path) -> None:
    for broken in ('ZZ_CHANNELS=a,b\nZZ_ROUTES={"a":"A","gone":"G"}\n', 'ZZ_CHANNELS=[broken\n'):
        up, _ = _repo(tmp_path / str(len(broken)), {"svc": MAIN_LIST})
        live = _live(tmp_path / str(len(broken)), {"svc": broken})
        assert any("ZZ_CHANNELS is not a JSON list" in b for b in _parity_blocks(up, live))


def test_shape_change_is_held_until_merge(tmp_path, monkeypatch, capsys):
    up, work = _removal_branch(tmp_path, 'ZZ_CHANNELS=a,b\nZZ_ROUTES={"a":"A","gone":"G"}\n')
    live = _live(tmp_path, {"svc": MAIN_LIST})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--force-keys", "ZZ_CHANNELS", "svc")
    assert code == 0, out
    assert _env(live, "svc").read_text() == MAIN_LIST
    assert sync_mod.SHAPE_HELD in out
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out


def test_host_only_entry_survives_while_an_entry_is_held() -> None:
    assert sync_mod.hold_main_entries('["a"]', '["a","gone","host"]', '["a","gone"]') == (
        '["a","gone","host"]', ["gone"])
    live = '{"a":"A","gone":"mine","host":"H"}'
    assert sync_mod.hold_main_entries('{"a":"A"}', live, '{"a":"A","gone":"G"}') == (live, ["gone"])


def test_shape_hold_never_reverts_an_applied_value_or_leaves_it_short() -> None:
    h = sync_mod.hold_main_entries
    assert h('{"a":"A"}', '{"a":"A"}', '["a"]') == ('{"a":"A"}', [])
    assert h("a,b", "a,b", '["a","b"]') == ("a,b", [])
    assert h('{"a":"A"}', '["a"]', '["a","b"]') == ('["a","b"]', [sync_mod.SHAPE_HELD])


# --- issue #3979: JSON route-map entry drift must be named, not silent -------------

_ROUTE_KIND = "memory.field_goals.proposed.v1"
_ROUTE_EXAMPLE = (
    f'SQL_WRITER_ROUTE_MAP_JSON={{"{_ROUTE_KIND}":"FieldGoalEpisodeSQL","other.kind.v1":"OtherSQL"}}\n'
)
_ROUTE_STALE = (
    f'SQL_WRITER_ROUTE_MAP_JSON='
    f'{{"{_ROUTE_KIND}":"FieldGoalProvenanceLogSQL","other.kind.v1":"OtherSQL","host.only.v1":"HostSQL"}}\n'
)


def test_sql_writer_route_map_json_is_in_default_sync_contract() -> None:
    """Default sync must compare the route map; otherwise a stale kind is invisible."""
    assert should_sync_key("SQL_WRITER_ROUTE_MAP_JSON", all_keys=False) is True
    assert "SQL_WRITER_ROUTE_MAP_JSON" in sync_mod.SYNC_EXACT


def test_json_object_entry_diffs_names_mismatched_kinds() -> None:
    diffs = sync_mod.json_object_entry_diffs(
        '{"memory.field_goals.proposed.v1":"FieldGoalEpisodeSQL","other.kind.v1":"OtherSQL"}',
        '{"memory.field_goals.proposed.v1":"FieldGoalProvenanceLogSQL","other.kind.v1":"OtherSQL","host.only.v1":"HostSQL"}',
    )
    assert diffs == [
        ("memory.field_goals.proposed.v1", "FieldGoalEpisodeSQL", "FieldGoalProvenanceLogSQL")
    ]
    assert sync_mod.json_object_entry_diffs(
        '{"a":"A"}', '{"a":"A","host":"H"}'
    ) == []
    assert sync_mod.json_object_entry_diffs('["a"]', '["a"]') is None
    assert sync_mod.json_template_live_not_object('{"a":"A"}', '{not json') is True
    assert sync_mod.json_template_live_not_object('{"a":"A"}', '["a"]') is True
    assert sync_mod.json_template_live_not_object('["a"]', '["b"]') is False
    assert sync_mod.json_object_only_on_right('{"a":"A"}', '{"a":"A","host":"H"}') == [("host", "H")]


def test_plan_file_reports_route_map_kind_drift_not_host_extras(tmp_path: Path) -> None:
    svc = tmp_path / "orion-sql-writer"
    svc.mkdir()
    (svc / ".env_example").write_text(_ROUTE_EXAMPLE, encoding="utf-8")
    (svc / ".env").write_text(_ROUTE_STALE, encoding="utf-8")
    res = sync_mod.plan_file(svc / ".env", svc / ".env_example", all_keys=False)
    assert any(_ROUTE_KIND in d for d in res.diverged)
    assert any("FieldGoalProvenanceLogSQL" in d for d in res.diverged)
    assert any("FieldGoalEpisodeSQL" in d for d in res.diverged)
    assert res.entry_diverged == [f"orion-sql-writer: SQL_WRITER_ROUTE_MAP_JSON[{_ROUTE_KIND}]"]
    assert any("host.only" in line for line in res.live_only)
    assert not any("host.only" in d for d in res.diverged)
    assert not any("other.kind" in d for d in res.diverged)


def test_check_holds_branch_route_retarget_while_live_matches_main(tmp_path, monkeypatch, capsys):
    """Stacked branch: template moved, live still matches origin/main → hold, not fail."""
    old = (
        f'SQL_WRITER_ROUTE_MAP_JSON='
        f'{{"{_ROUTE_KIND}":"FieldGoalProvenanceLogSQL","other.kind.v1":"OtherSQL"}}\n'
    )
    up, work = _repo(tmp_path, {"orion-sql-writer": old})
    (work / "services" / "orion-sql-writer" / ".env_example").write_text(_ROUTE_EXAMPLE, encoding="utf-8")
    _g(work, "commit", "-qam", "retarget field goal route")
    live = _live(tmp_path, {"orion-sql-writer": _ROUTE_STALE})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 0, out
    assert "Held until merge" in out
    assert _ROUTE_KIND in out
    assert "FAIL branch key differs from the live .env:" not in out
    assert "FAIL JSON object entry differs from .env_example:" not in out
    assert "host.only.v1" in out
    assert "would drop" in out


def test_check_fails_stale_route_after_main_already_retargeted(tmp_path, monkeypatch, capsys):
    """After main has the new class, a live map still on the old class must FAIL by kind."""
    _up, work = _repo(tmp_path, {"orion-sql-writer": _ROUTE_EXAMPLE})
    live = _live(tmp_path, {"orion-sql-writer": _ROUTE_STALE})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 1, out
    assert f"SQL_WRITER_ROUTE_MAP_JSON[{_ROUTE_KIND}]" in out
    fail_section = out.split("Live-only JSON entries:")[0]
    assert "host.only" not in fail_section
    assert "host.only.v1" in out
    assert "would drop" in out


def test_check_cannot_check_when_in_scope_live_env_missing(tmp_path, monkeypatch, capsys):
    """In-scope service with a template but no live .env is exit 2, not a vacuous pass."""
    _, work = _repo(tmp_path, {"orion-sql-writer": _ROUTE_EXAMPLE})
    live = tmp_path / "live-empty"
    live.mkdir()
    (live / "services").mkdir()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 2, out
    assert "Could not check:" in out
    assert "no live .env" in out
    assert "recorded:" in out and "cannot-run" in out


def test_check_passes_when_only_host_extra_route_entries_differ(tmp_path, monkeypatch, capsys):
    """Host-only live route entries must not fail --check when template kinds match."""
    _, work = _repo(tmp_path, {"orion-sql-writer": _ROUTE_EXAMPLE})
    live = _live(tmp_path, {"orion-sql-writer": _ROUTE_STALE.replace(
        "FieldGoalProvenanceLogSQL", "FieldGoalEpisodeSQL"
    )})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 0, out
    assert "FAIL JSON object entry" not in out
    assert "Live-only JSON entries: 1" in out
    assert "host.only.v1" in out
    assert "would drop" in out


def test_check_fails_untouched_in_scope_route_map_entry_drift(tmp_path, monkeypatch, capsys):
    """After merge, default-scope --check must still fail a stale in-scope route kind."""
    _, work = _repo(tmp_path, {"orion-sql-writer": _ROUTE_EXAMPLE})
    live = _live(tmp_path, {"orion-sql-writer": _ROUTE_STALE})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 1, out
    assert "FAIL JSON object entry differs from .env_example:" in out
    assert f"SQL_WRITER_ROUTE_MAP_JSON[{_ROUTE_KIND}]" in out


def test_check_fails_when_live_route_map_is_not_a_json_object(tmp_path, monkeypatch, capsys):
    """A mangled map must be a named failure, not an unnamed diverge count."""
    _, work = _repo(tmp_path, {"orion-sql-writer": _ROUTE_EXAMPLE})
    live = _live(tmp_path, {"orion-sql-writer": "SQL_WRITER_ROUTE_MAP_JSON={not json\n"})
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "orion-sql-writer")
    assert code == 1, out
    assert "SQL_WRITER_ROUTE_MAP_JSON[not-a-json-object]" in out
    assert "Diverged on keys this branch did not touch" not in out


def test_force_keys_warns_when_it_drops_live_only_json_entries(tmp_path, monkeypatch, capsys):
    """--force-keys still replaces the whole object, and names what that deletes."""
    example = 'ZZ_ROUTES={"a":"A"}\n'
    _, work = _repo(tmp_path, {"svc": example})
    live = _live(tmp_path, {"svc": 'ZZ_ROUTES={"a":"A","host.only.v1":"HostSQL"}\n'})
    code, out = _run(
        monkeypatch, capsys, work, live, tmp_path,
        "--allow-untouched", "--force-keys", "ZZ_ROUTES", "svc",
    )
    assert code == 0, out
    assert "drops live-only" in out
    assert "host.only.v1" in out
    written = sync_mod.parse_kv(_env(live, "svc"))["ZZ_ROUTES"]
    assert json.loads(written) == {"a": "A"}


# --- D1 per-service Postgres roles: the template DSN has an empty password ------------------------

ROLE_DSN = "postgresql://orion_pilot:@orion-athena-sql-db:5432/conjourney"
ROLE_DSN_LIVE = "postgresql://orion_pilot:LIVEpw0123456789abcdef@orion-athena-sql-db:5432/conjourney"


def test_fills_template_url_password() -> None:
    assert sync_mod.fills_template_url_password(ROLE_DSN, ROLE_DSN_LIVE)
    assert not sync_mod.fills_template_url_password(ROLE_DSN, ROLE_DSN)  # still empty
    assert not sync_mod.fills_template_url_password(
        ROLE_DSN, "postgresql://orion_pilot:CHANGE_ME@orion-athena-sql-db:5432/conjourney")  # a stand-in
    assert not sync_mod.fills_template_url_password(
        ROLE_DSN, "postgresql://postgres:pw@orion-athena-sql-db:5432/conjourney")  # another user
    assert not sync_mod.fills_template_url_password(
        ROLE_DSN, "postgresql://orion_pilot:pw@other-host:5432/conjourney")  # another host
    assert not sync_mod.fills_template_url_password(
        "postgresql://orion_pilot:x@h/db", "postgresql://orion_pilot:y@h/db")  # template has a password


def test_check_passes_when_live_fills_the_template_dsn_password(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": "ZZ_PG_DSN=postgresql://postgres:postgres@h:5432/db\n"})
    live = _live(tmp_path, {"svc": f"ZZ_PG_DSN={ROLE_DSN_LIVE}\n"})
    template = work / "services" / "svc" / ".env_example"
    template.write_text(f"ZZ_PG_DSN={ROLE_DSN}\n")  # the branch swaps the DSN to the role form
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 0, out
    assert "LIVEpw" not in out
    # A live value still on another user is a real difference.
    _env(live, "svc").write_text("ZZ_PG_DSN=postgresql://postgres:postgres@orion-athena-sql-db:5432/conjourney\n")
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--check", "svc")
    assert code == 1 and "svc: ZZ_PG_DSN" in out


def test_force_keys_refuses_to_blank_a_filled_dsn_password(tmp_path, monkeypatch, capsys):
    _, work = _repo(tmp_path, {"svc": f"ZZ_PG_DSN={ROLE_DSN}\n"})
    live = _live(tmp_path, {"svc": f"ZZ_PG_DSN={ROLE_DSN_LIVE}\n"})
    before = _env(live, "svc").read_bytes()
    code, out = _run(monkeypatch, capsys, work, live, tmp_path, "--allow-untouched", "--force-keys", "ZZ_PG_DSN", "svc")
    assert code == 1 and "ZZ_PG_DSN would replace a non-empty live value" in out
    assert "LIVEpw" not in out and _env(live, "svc").read_bytes() == before
