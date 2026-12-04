"""Run the door API plus A2/A4/D3 side processes in one container."""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time

logger = logging.getLogger("orion.docker_door.supervise")

# Only the wall itself is critical. Audit sidecars (steps/tripwires/retention/census) respawn;
# a dead recorder must not take docker ps/logs/exec down for every turn.
CRITICAL = frozenset({"door"})
CHILDREN = (
    ("door", [sys.executable, "-m", "app.door"]),
    ("record_steps", [sys.executable, "-m", "app.record_steps"]),
    ("tripwires", [sys.executable, "-m", "app.tripwires"]),
    ("retention", [sys.executable, "-m", "app.retention"]),
    ("census", [sys.executable, "-m", "app.census"]),
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    procs: dict[str, subprocess.Popen] = {}

    def _start(name: str, cmd: list[str]) -> None:
        if name != "door" and not os.environ.get("ORION_BUS_URL", "").strip():
            logger.warning("DOCKER_DOOR skip_child name=%s reason=no_ORION_BUS_URL", name)
            return
        procs[name] = subprocess.Popen(cmd)
        logger.info("DOCKER_DOOR started name=%s pid=%s", name, procs[name].pid)

    for name, cmd in CHILDREN:
        _start(name, cmd)

    def _stop(*_a: object) -> None:
        for name, proc in list(procs.items()):
            proc.send_signal(signal.SIGTERM)
        for name, proc in list(procs.items()):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    cmd_by_name = {name: cmd for name, cmd in CHILDREN}
    while True:
        for name, proc in list(procs.items()):
            code = proc.poll()
            if code is None:
                continue
            if name not in CRITICAL:
                logger.error(
                    "DOCKER_DOOR child_exited name=%s code=%s; respawning (non-critical)",
                    name, code,
                )
                _start(name, cmd_by_name[name])
                continue
            logger.error("DOCKER_DOOR child_exited name=%s code=%s; stopping siblings", name, code)
            _stop()
            raise SystemExit(code or 1)
        time.sleep(1)


if __name__ == "__main__":
    main()
