"""The pool runs as ONE process (Orion's review of #4265, round 3, Q6).

TurnHoldIndex (orion/gpu_pool/priority_ceiling.py) is process memory, and so is the runtime's lock,
its admit details and its scheduler state. Two uvicorn workers would each see only the turns they
happened to admit: the priority ceiling would cap some held turns and not others, and the live check
on #4294 would read a passing 0 for the turns the other worker never saw. This gate fails the build if
anything starts a second worker: --workers, WEB_CONCURRENCY (uvicorn's default for --workers), gunicorn,
or a compose command/entrypoint that replaces the Dockerfile's.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

SERVICE = Path(__file__).resolve().parents[1]


def _cmd() -> list[str]:
    text = (SERVICE / "Dockerfile").read_text()
    lines = [ln for ln in text.splitlines() if ln.strip().upper().startswith(("CMD", "ENTRYPOINT"))]
    assert lines, "the Dockerfile must name how the pool starts"
    cmd = lines[-1].split(None, 1)[1]
    return json.loads(cmd)


def test_the_dockerfile_starts_one_uvicorn_process():
    cmd = _cmd()
    assert cmd[0] == "uvicorn" and "app.main:app" in cmd, cmd
    assert "gunicorn" not in " ".join(cmd)
    if "--workers" in cmd:
        assert cmd[cmd.index("--workers") + 1] == "1", cmd
    assert not any(re.match(r"--workers=(?!1$)", a) for a in cmd), cmd


def test_compose_does_not_override_the_command_or_ask_for_workers():
    compose = yaml.safe_load((SERVICE / "docker-compose.yml").read_text())
    for name, svc in compose["services"].items():
        assert "command" not in svc and "entrypoint" not in svc, f"{name} must keep the Dockerfile's single-process CMD"
        env = svc.get("environment") or []
        keys = [str(e).split("=", 1)[0] for e in env] if isinstance(env, list) else list(env)
        assert not {"WEB_CONCURRENCY", "UVICORN_WORKERS"} & set(keys), f"{name} sets a worker count"


def test_the_env_template_does_not_ask_for_workers():
    text = (SERVICE / ".env_example").read_text()
    assert not re.search(r"^\s*(WEB_CONCURRENCY|UVICORN_WORKERS)\s*=", text, re.M)
