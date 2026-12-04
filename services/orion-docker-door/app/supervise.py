"""Run the door API plus A2/A4 side processes in one container."""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time

logger = logging.getLogger("orion.docker_door.supervise")

CHILDREN = (
    ("door", [sys.executable, "-m", "app.door"]),
    ("record_steps", [sys.executable, "-m", "app.record_steps"]),
    ("tripwires", [sys.executable, "-m", "app.tripwires"]),
    ("retention", [sys.executable, "-m", "app.retention"]),
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    procs: list[tuple[str, subprocess.Popen]] = []
    for name, cmd in CHILDREN:
        # Side processes need the bus; the door itself still serves without it.
        if name != "door" and not os.environ.get("ORION_BUS_URL", "").strip():
            logger.warning("DOCKER_DOOR skip_child name=%s reason=no_ORION_BUS_URL", name)
            continue
        procs.append((name, subprocess.Popen(cmd)))
        logger.info("DOCKER_DOOR started name=%s pid=%s", name, procs[-1][1].pid)

    def _stop(*_a: object) -> None:
        for name, proc in procs:
            proc.send_signal(signal.SIGTERM)
        for name, proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while True:
        for name, proc in procs:
            code = proc.poll()
            if code is not None:
                logger.error("DOCKER_DOOR child_exited name=%s code=%s; stopping siblings", name, code)
                _stop()
                raise SystemExit(code or 1)
        time.sleep(1)


if __name__ == "__main__":
    main()
