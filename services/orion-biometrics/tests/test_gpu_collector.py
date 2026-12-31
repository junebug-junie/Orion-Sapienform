"""Regression coverage for `collect_gpu_stats()`'s process-list attachment (app/utils.py).

Added alongside the Hub Biometrics view's GPU-processes section. `gpu_host_stats.sh`
writes a sibling "<ts>.procs.csv" next to the main "<ts>.csv" -- both end in ".csv",
and the process attachment must degrade to an empty list per
row (never raise) when the sibling file is missing or unreadable.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.utils as utils_module
from app.utils import collect_gpu_stats


@pytest.fixture(autouse=True)
def _telemetry_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(utils_module, "LOG_FILE", str(tmp_path / "logs" / "error.log"))
    return tmp_path


def _fake_script(monkeypatch: pytest.MonkeyPatch, csv_path: Path) -> None:
    """Stand in for the real gpu_host_stats.sh: it prints the path of the file it wrote."""
    monkeypatch.setattr(
        utils_module.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=f"{csv_path}\n", stderr=""),
    )


def _write_gpu_csv(tmp_path: Path, stem: str) -> None:
    (tmp_path / f"{stem}.csv").write_text(
        "timestamp,gpu_index,gpu_uuid,gpu_name,utilization_gpu,memory_used_mb,memory_total_mb,power_draw_watts\n"
        f"{stem},0,GPU-aaa,Tesla P4,8,512,7680,22.1\n"
        f"{stem},1,GPU-bbb,V100-PCIE-32GB,95,30000,32768,180.4\n",
        encoding="utf-8",
    )


def _write_procs_csv(tmp_path: Path, stem: str) -> None:
    (tmp_path / f"{stem}.procs.csv").write_text(
        "gpu_uuid,pid,process_name,used_memory_mb\n"
        "GPU-bbb,12345,python3,29800\n"
        "GPU-bbb,12399,python3,150\n",
        encoding="utf-8",
    )


def test_processes_attached_to_correct_gpu_row_by_uuid(monkeypatch, tmp_path):
    _fake_script(monkeypatch, tmp_path / "2026-09-02T00:00:00.csv")
    _write_gpu_csv(tmp_path, "2026-09-02T00:00:00")
    _write_procs_csv(tmp_path, "2026-09-02T00:00:00")

    result = collect_gpu_stats()

    assert result["gpus"][0]["gpu_uuid"] == "GPU-aaa"
    assert result["gpus"][0]["processes"] == []
    assert result["gpus"][1]["gpu_uuid"] == "GPU-bbb"
    assert len(result["gpus"][1]["processes"]) == 2
    assert result["gpus"][1]["processes"][0]["pid"] == "12345"
    assert result["gpus"][1]["processes"][0]["process_name"] == "python3"


def test_missing_procs_file_degrades_to_empty_list_not_raise(monkeypatch, tmp_path):
    _fake_script(monkeypatch, tmp_path / "2026-09-02T00:00:00.csv")
    _write_gpu_csv(tmp_path, "2026-09-02T00:00:00")
    # Deliberately no .procs.csv written.

    result = collect_gpu_stats()

    assert "error" not in result
    for gpu in result["gpus"]:
        assert gpu["processes"] == []


def test_the_file_this_run_wrote_is_read_not_the_newest_one(monkeypatch, tmp_path):
    _fake_script(monkeypatch, tmp_path / "2026-09-02T00:00:00.csv")
    _write_gpu_csv(tmp_path, "2026-09-02T00:00:00")
    newer = tmp_path / "2026-09-02T00:00:30.csv"
    newer.write_text("gpu_index,gpu_uuid\n", encoding="utf-8")
    os.utime(newer, (time.time() + 60, time.time() + 60))

    result = collect_gpu_stats()

    assert result["latest_file"] == "2026-09-02T00:00:00.csv"
    assert len(result["gpus"]) == 2


def test_real_script_carries_gpu_temperature_into_measurements(monkeypatch, tmp_path):
    """End to end through the real gpu_host_stats.sh (fake nvidia-smi on PATH): the new last
    column reaches collect_gpu_stats() by header name and extract_measurements() per card."""
    from orion.telemetry.biometrics_pipeline import extract_measurements

    # Same line shape as circe's real output 2026-09-29.
    _run_real_script(
        monkeypatch,
        tmp_path,
        "case \"$*\" in\n"
        "  *query-gpu*) echo '0, GPU-aaa, Tesla V100-PCIE-32GB, 0, 27888, 32768, 36.91, 39, 250.00'\n"
        "               echo '3, GPU-ddd, Tesla V100-PCIE-32GB, 100, 15384, 32768, 210.68, 71, 150.00' ;;\n"
        "esac",
    )

    result = collect_gpu_stats()
    assert [g["temperature_gpu_c"].strip() for g in result["gpus"]] == ["39", "71"]
    # The enforced limit rides along by header name (orion-gpu-power-limits readback, 2026-10-29).
    assert [g["power_limit_watts"].strip() for g in result["gpus"]] == ["250.00", "150.00"]
    m = extract_measurements({"gpu": result})
    assert m["gpu0_temp_c"] == 39.0 and m["gpu3_temp_c"] == 71.0 and m["gpu_temp_c_max"] == 71.0


def _run_real_script(monkeypatch, tmp_path, nvidia_smi: str) -> Path:
    """collect_gpu_stats() runs the real gpu_host_stats.sh, with this nvidia-smi on PATH."""
    import subprocess as real_subprocess

    script = Path(__file__).resolve().parents[3] / "orion" / "sensors" / "gpu_host_stats.sh"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "nvidia-smi"
    fake.write_text("#!/bin/bash\n" + nvidia_smi + "\n", encoding="utf-8")
    fake.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("GPU_STATS_OUTDIR", str(out))
    real_run = real_subprocess.run
    monkeypatch.setattr(
        utils_module.subprocess, "run", lambda _cmd, **kw: real_run(["bash", str(script)], **kw)
    )
    return out


@pytest.mark.parametrize(
    "nvidia_smi",
    [
        # What athena printed from 2026-12-16 01:05Z to 2026-12-17 19:14Z (issue #5345).
        "echo 'Failed to initialize NVML: Unknown Error'; exit 255",
        "echo 'Failed to initialize NVML: Unknown Error'",
        "exit 0",
    ],
)
def test_failed_read_is_no_card_and_never_an_old_reading(monkeypatch, tmp_path, nvidia_smi):
    from app.metrics import BiometricsCollector
    from orion.telemetry.biometrics_pipeline import extract_measurements

    out = _run_real_script(monkeypatch, tmp_path, nvidia_smi)
    _write_gpu_csv(out, "2026-09-02T00:00:00")  # a good reading from before

    errors: list = []
    gpu = BiometricsCollector()._collect_gpu(errors)

    assert gpu["gpus"] == []
    assert len(errors) == 1 and errors[0].startswith("gpu:nvidia-smi")
    assert [p.name for p in out.glob("*.csv")] == ["2026-09-02T00:00:00.csv"]
    m = extract_measurements({"gpu": gpu, "power": {"gpu_power_watts": []}})
    assert not [k for k in m if k.startswith("gpu")], "missing must stay missing, never zero"


def test_failed_process_list_keeps_the_card_reading(monkeypatch, tmp_path):
    _run_real_script(
        monkeypatch,
        tmp_path,
        "case \"$*\" in *query-gpu*) echo '0, GPU-aaa, Tesla P4, 0, 1, 7680, 22.1, 39, 75.00' ;;"
        " *) echo 'Unknown Error'; exit 1 ;; esac",
    )
    result = collect_gpu_stats()
    assert "error" not in result
    assert [g["processes"] for g in result["gpus"]] == [[]]


_GOOD = "0, GPU-aaa, Tesla P4, 0, 1, 7680, 22.1, 88, 75.00"


@pytest.mark.parametrize(
    "rest",
    [
        "echo 'Unable to determine the device handle for GPU1: GPU is lost'; exit 15",
        "echo '1, [Unknown Error], Tesla T10, 0, 1, 16384, 30.0, 40, 150.00'",
        "exit 15",
    ],
)
def test_one_lost_card_keeps_the_others_but_gives_no_total(monkeypatch, tmp_path, rest):
    """The good card's heat must stay watched; a sum without the lost card is not the host's sum."""
    from app.metrics import BiometricsCollector
    from orion.telemetry.biometrics_pipeline import extract_measurements

    _run_real_script(
        monkeypatch, tmp_path, f"case \"$*\" in *query-gpu*) echo '{_GOOD}'; {rest} ;; esac"
    )
    errors: list = []
    collector = BiometricsCollector()
    gpu = collector._collect_gpu(errors)

    assert [g["gpu_uuid"].strip() for g in gpu["gpus"]] == ["GPU-aaa"]
    assert len(errors) == 1
    m = extract_measurements({"gpu": gpu, "power": collector._collect_power(gpu, {})})
    assert m["gpu0_temp_c"] == 88.0 and m["gpu0_watts"] == 22.1
    assert "gpu_watts_total" not in m and "gpu_count" not in m


def test_a_csv_that_cannot_be_written_is_an_error_not_an_old_reading(monkeypatch, tmp_path):
    out = _run_real_script(monkeypatch, tmp_path, f"echo '{_GOOD}'")
    _write_gpu_csv(out, "2026-09-02T00:00:00")
    # A file where the folder should be: fails for root too, unlike a read-only folder.
    monkeypatch.setenv("GPU_STATS_OUTDIR", str(out / "2026-09-02T00:00:00.csv"))

    result = collect_gpu_stats()

    assert result["gpus"] == [] and "could not write" in result["error"]


def test_a_stuck_nvidia_smi_ends_with_an_error(monkeypatch, tmp_path):
    _run_real_script(monkeypatch, tmp_path, "exec sleep 8")
    monkeypatch.setattr(utils_module, "SCRIPT_TIMEOUT_SEC", 0.5)
    started = time.monotonic()
    result = collect_gpu_stats()
    assert time.monotonic() - started < 5
    assert result["gpus"] == [] and "no answer" in result["error"]


def test_a_missing_nvidia_smi_is_an_error_not_zero_cards(tmp_path):
    """Orion's review of PR #5353: a header-only file read as "this host has no cards"."""
    import shutil
    import subprocess

    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("bash", "date", "mkdir", "grep", "timeout", "mv", "printf"):
        found = shutil.which(tool)
        if found:
            (bindir / tool).symlink_to(found)
    script = Path(__file__).resolve().parents[3] / "orion/sensors/gpu_host_stats.sh"
    proc = subprocess.run(
        [str(bindir / "bash"), str(script)],
        env={"PATH": str(bindir), "GPU_STATS_OUTDIR": str(tmp_path / "out")},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "nvidia-smi not found" in proc.stderr
    assert proc.stdout.strip() == ""
