import subprocess
import csv
import os
from datetime import datetime

GPU_SCRIPT = "/orion/sensors/gpu_host_stats.sh"
# The script's two reads end within 24 s (10 s + 2 s each). Under the 30 s tick.
SCRIPT_TIMEOUT_SEC = 26.0
_EXIT_PARTIAL = 3
LOG_FILE = "/app/logs/error.log"


def _log_error(text):
    """Never raises: on a full disk the log line is lost, not the reading."""
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a") as log:
            log.write(f"[{datetime.now().isoformat()}] {text}\n")
    except OSError:
        pass


def _read_gpu_processes(csv_path):
    """Read the ".procs.csv" sibling of ``csv_path`` (same timestamp
    stem) and group rows by gpu_uuid. Missing/unreadable file -> {} (never
    raises); this is additive telemetry, not required for the base reading.
    """
    full_path = csv_path.removesuffix(".csv") + ".procs.csv"
    if not os.path.isfile(full_path):
        return {}
    try:
        with open(full_path, newline="") as f:
            reader = csv.DictReader(f)
            by_uuid = {}
            for row in reader:
                uuid = row.get("gpu_uuid", "")
                by_uuid.setdefault(uuid, []).append(
                    {
                        "pid": row.get("pid"),
                        "process_name": row.get("process_name"),
                        "used_memory_mb": row.get("used_memory_mb"),
                    }
                )
            return by_uuid
    except Exception as e:
        _log_error(f"GPU process read error: {e}")
        return {}


def _run_gpu_script():
    """Run the script. Returns (path of the CSV this run wrote, error or None).

    The error comes with a path when only part of the cards could be read. The
    script's own exit codes are described at the top of gpu_host_stats.sh.
    """
    try:
        proc = subprocess.run(
            [GPU_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=SCRIPT_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"gpu script gave no answer in {SCRIPT_TIMEOUT_SEC:g} s") from e
    problem = (proc.stderr or "").strip()[-300:]  # the last lines say why it stopped
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode not in (0, _EXIT_PARTIAL) or not lines:
        raise RuntimeError(problem or f"gpu script exit {proc.returncode}, no file")
    if proc.returncode == _EXIT_PARTIAL:
        return lines[-1], problem or "part of the cards could not be read"
    return lines[-1], None


def collect_gpu_stats():
    """
    Read the GPUs now: run the script, then read the file that this run wrote.

    Never an older file (issue #5345). Blocks for up to SCRIPT_TIMEOUT_SEC, so
    call it off the event loop. Returns {"gpus": [...]} and, when some or all
    cards could not be read, "error". Never raises.
    """
    try:
        csv_path, error = _run_gpu_script()

        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        # 📖 Read the matching process listing, if present, and attach each
        # GPU's process list by gpu_uuid. Absent/unreadable procs file
        # degrades to an empty list per row, never raises -- process capture
        # is additive telemetry, not required for the base GPU reading.
        processes_by_uuid = _read_gpu_processes(csv_path)
        for row in rows:
            uuid = row.get("gpu_uuid", "")
            row["processes"] = processes_by_uuid.get(uuid, [])

        result = {"latest_file": os.path.basename(csv_path), "gpus": rows}
        if error:
            _log_error(f"GPU read is partial: {error}")
            result["error"] = error
        return result

    except Exception as e:
        _log_error(f"GPU read error: {e}")

        return {"gpus": [], "error": str(e)}
