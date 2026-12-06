"""Compose file -> the inspect shape that Orion's Docker door judges.

The door (`door.py`) decides with `host_reach(inspect)`, where `inspect` is what
`GET /containers/{id}/json` returns. This module builds the same shape from a compose service, so a
CI gate (`scripts/check_host_reach.py`) and service tests run the door's own rule on compose files,
not a copy of the rule. Moved here from services/orion-recall/tests/test_compose_code_mount_read_only.py
(PR #4169) for the host-reach gate (safe-sandbox spec, patch D2).

It fails loudly instead of guessing. A variable with no value and no default, a compose interpolation
form it does not model, a bind it cannot parse, or `volumes_from` raise `ComposeReachError`: an
empty or skipped source is a mount the door never got to judge.

Needs PyYAML (the gate and tests have it). door.py stays stdlib only; it does not import this module.
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml

# Where the repo lives on the host. Relative bind sources ("./app", "../../orion") resolve against the
# compose file's folder in this tree, the same way `docker compose -f services/x/docker-compose.yml`
# resolves them on athena. The door's verdict depends on the host path, not on where CI checked out.
HOST_REPO_ROOT = "/mnt/scripts/Orion-Sapienform"
# Host variables a compose file may use that no .env_example sets. Any path under /home gets the same
# door verdict (HOST_WRITE_PREFIXES holds /home), so the exact user does not matter.
HOST_ENV = {"HOME": "/home/operator"}
# The Docker daemon's data root on athena (`docker info` -> "Docker Root Dir: /mnt/docker", 2026-12-03).
# The live door asks the daemon (Door.docker_root); the gate has no daemon, so the value is pinned here.
# With door.py's default (/var/lib/docker) a bind of /mnt/docker, which holds every container's files and
# volumes, would read as harmless.
HOST_DOCKER_ROOT = "/mnt/docker"
# Gate-only reason "data:<src>": a READ-ONLY bind of a folder that holds Orion's memory or state. The door
# does not refuse exec for these (reading is not reaching the host), but a service that mounts another
# organ's store can read memory past every grant, so the registry must name it. Roots from the compose
# census of 2026-12-03: Postgres data (/mnt/postgres), FalkorDB and organ logs (/mnt/graphdb), warm and
# lukewarm storage, Claude session folders (/mnt/orion-fcc, ~/.claude), percepts, chat attachments.
# Writable binds under these are the organ's own store (the service that writes it); they are not listed.
# /mnt/telemetry is left out on purpose: it holds sensor and snapshot files, not memory.
DATA_ROOTS = ("/mnt/postgres", "/mnt/graphdb", "/mnt/storage-warm", "/mnt/storage-lukewarm", "/mnt/orion-fcc",
              "/mnt/orion-percepts", "/mnt/orion-chat-attachments")


class ComposeReachError(ValueError):
    """The compose file says something this converter cannot turn into an exact mount."""


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"


def resolve(text: str, env: Mapping[str, str], _depth: int = 0) -> str:
    """${VAR}, ${VAR:-default} (defaults may nest) and ${VAR:?message} -> value. No value raises.

    A value read from an .env_example is interpolated too, as compose does with --env-file.
    `$$` is compose's escape for a literal `$`. Other forms (`${VAR-x}`, bare `$VAR`) raise, so a
    new form is modelled on purpose rather than read wrong.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != "$":
            out.append(ch)
            i += 1
            continue
        if text.startswith("$$", i):
            out.append("$")
            i += 2
            continue
        if not text.startswith("${", i):
            raise ComposeReachError(f"unsupported compose interpolation (use ${{VAR:-default}}): {text!r}")
        depth, j = 1, i + 2
        while j < len(text) and depth:
            if text.startswith("${", j):
                depth += 1
                j += 2
                continue
            if text[j] == "}":
                depth -= 1
            j += 1
        if depth:
            raise ComposeReachError(f"unclosed ${{ in {text!r}")
        inner = text[i + 2:j - 1]
        m = re.match(rf"^({_NAME})(?:(:-|:\?|\?)(.*))?$", inner, re.S)
        if not m:
            raise ComposeReachError(f"unsupported compose interpolation (use ${{VAR:-default}}): {text!r}")
        name, op, arg = m.group(1), m.group(2), m.group(3)
        value = env.get(name) or ""
        if value and "$" in value:
            # --env-file values interpolate too (FCC_CONFIG_DIR=${HOME}/.fcc). A cycle stops at depth 8.
            if _depth >= 8:
                raise ComposeReachError(f"compose variable ${{{name}}} expands in a loop: {text!r}")
            value = resolve(value, env, _depth + 1)
        if not value and op == ":-" and arg:
            value = resolve(arg, env, _depth + 1)
        if not value:
            # ${VAR:?msg} is "required": the .env_example must give it a value, like a missing default.
            raise ComposeReachError(f"compose variable ${{{name}}} has no value and no default: {text!r}")
        out.append(value)
        i = j
    return "".join(out)


def _source(source: str, base_dir: str) -> str:
    if source.startswith("~"):
        source = HOST_ENV["HOME"] + source[1:]
    elif not source.startswith("/"):
        source = posixpath.join(base_dir, source)
    return posixpath.normpath(source)


def mount(volume: Any, env: Mapping[str, str], base_dir: str) -> Optional[dict[str, Any]]:
    """One compose volume as a docker inspect Mounts entry; None for a named or anonymous volume."""
    if isinstance(volume, dict):  # long form
        kind = volume.get("type", "volume")
        if kind != "bind":
            if kind not in ("volume", "tmpfs", "npipe", "image", "cluster"):
                raise ComposeReachError(f"unknown volume type {kind!r}: {volume!r}")
            src = str(volume.get("source") or "")
            if src.startswith(("/", ".", "~", "$")):
                raise ComposeReachError(f"a {kind} volume with a path source is not modelled: {volume!r}")
            return None
        if "source" not in volume or "target" not in volume:
            raise ComposeReachError(f"bind without source or target: {volume!r}")
        source = resolve(str(volume["source"]), env)
        target = resolve(str(volume["target"]), env)
        rw = not volume.get("read_only")
    else:
        raw = str(volume)
        parts = resolve(raw, env).split(":")
        if len(parts) == 1:
            if not raw.startswith("$") and parts[0].startswith("/"):
                return None  # anonymous volume at a container path ("/data")
            raise ComposeReachError(f"volume not parsed: {volume!r}")
        if len(parts) > 3:
            raise ComposeReachError(f"volume not parsed: {volume!r}")
        if not parts[0].startswith(("/", ".", "~")):
            if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", parts[0]):
                # Not a path and not a volume name ("data/x", or a variable that resolved oddly):
                # compose would refuse it or read it as a bind this converter cannot place.
                raise ComposeReachError(f"volume not parsed: {volume!r}")
            return None  # named volume
        source, target = parts[0], parts[1]
        opts = parts[2].split(",") if len(parts) > 2 else []
        rw = "ro" not in opts
    return {"Type": "bind", "Source": _source(source, base_dir), "Destination": target, "RW": rw}


def _truthy(value: Any) -> bool:
    """A compose boolean: YAML true, or a string such as "true" after interpolation ("false" is false)."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "on", "1")
    return bool(value)


def check_top_level(data: Mapping[str, Any]) -> None:
    """Compose features outside a service that can put a host path into a container. Raise; not modelled."""
    for name, spec in (data.get("volumes") or {}).items():
        opts = (spec or {}).get("driver_opts") if isinstance(spec, Mapping) else None
        if isinstance(opts, Mapping) and (opts.get("device") or "bind" in str(opts.get("o") or "")):
            raise ComposeReachError(f"named volume {name!r} binds a host path through driver_opts; not modelled")


def inspect_service(service: Mapping[str, Any], env: Mapping[str, str], base_dir: str) -> dict[str, Any]:
    """A compose service as `{"HostConfig": ..., "Mounts": [...]}`, the part host_reach reads."""
    if service.get("volumes_from"):
        raise ComposeReachError("volumes_from is not modelled; the door would judge mounts this gate skips")
    for key in ("secrets", "configs"):
        if service.get(key):
            # compose bind-mounts file-backed secrets/configs into the container; not modelled yet.
            raise ComposeReachError(f"{key}: is not modelled; the door would judge mounts this gate skips")
    for key in ("network_mode", "pid", "ipc"):
        value = service.get(key)
        if isinstance(value, str) and value.startswith(("service:", "container:")):
            # The door judges the other container's reach for these (Door.target_reach); this gate does not.
            raise ComposeReachError(f"{key}: {value} is not modelled; it shares another container's namespace")

    def opt(key: str) -> Any:
        value = service.get(key)
        return resolve(value, env) if isinstance(value, str) else value

    host = {
        "Privileged": _truthy(opt("privileged")),
        "NetworkMode": opt("network_mode") or "",
        "PidMode": opt("pid") or "",
        "IpcMode": opt("ipc") or "",
        "CapAdd": service.get("cap_add") or None,
        "Devices": [resolve(d, env) if isinstance(d, str) else d for d in service.get("devices") or []] or None,
        "SecurityOpt": service.get("security_opt") or None,
        "UsernsMode": opt("userns_mode") or "",
        "UTSMode": opt("uts") or "",
        "CgroupnsMode": opt("cgroup") or "",
        "DeviceCgroupRules": service.get("device_cgroup_rules") or None,
    }
    mounts = []
    for volume in service.get("volumes") or []:
        m = mount(volume, env, base_dir)
        if m is not None:
            mounts.append(m)
    return {"HostConfig": host, "Mounts": mounts}


# host_reach() returns the first reason only. These clear the setting a reason names, so the next call
# finds the next one. Mount reasons are found per mount instead (host_reach checks mounts one by one).
_CLEAR: dict[str, str] = {
    "privileged": "Privileged", "pid_host": "PidMode", "network_host": "NetworkMode", "ipc_host": "IpcMode",
    "userns_host": "UsernsMode", "uts_host": "UTSMode", "cgroupns_host": "CgroupnsMode",
    "devices": "Devices", "device_cgroup_rules": "DeviceCgroupRules",
}


def all_reasons(inspect: Mapping[str, Any], host_reach: Callable[[dict[str, Any]], Optional[str]]) -> list[str]:
    """Every reason the door's `host_reach` gives for this container, not only the first."""
    host = dict(inspect.get("HostConfig") or {})
    reasons: list[str] = []
    for _ in range(32):
        reason = host_reach({"HostConfig": dict(host), "Mounts": []})
        if reason is None:
            break
        reasons.append(_qualify(reason, host))
        if reason in _CLEAR:
            host[_CLEAR[reason]] = None
        elif reason.startswith("cap_add:"):
            host["CapAdd"] = None
        elif reason.startswith("security_opt:"):
            bad = reason.split(":", 1)[1]
            host["SecurityOpt"] = [o for o in host.get("SecurityOpt") or [] if str(o) != bad] or None
        else:
            raise ComposeReachError(f"host_reach gave a reason this converter cannot clear: {reason!r}")
    else:
        raise ComposeReachError("host_reach kept giving reasons; converter loop")
    for m in inspect.get("Mounts") or []:
        reason = host_reach({"HostConfig": {}, "Mounts": [m]})
        if reason is None:
            reason = data_reason(m)
            if reason and reason not in reasons:
                reasons.append(reason)
            continue
        # host_reach gives "mount:/sys" for a read-only and a writable bind alike. The registry must see
        # the difference, or dropping ":ro" would still match the entry written for the read-only bind.
        if m.get("RW") and not reason.startswith(("writable:", "socket:")):
            reason += ":rw"
        if reason not in reasons:
            reasons.append(reason)
    return reasons


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def data_reason(mount: Mapping[str, Any]) -> Optional[str]:
    """"data:<src>" for a read-only bind of an Orion memory/state folder (DATA_ROOTS, ~/.claude), else None."""
    src = posixpath.normpath(str(mount.get("Source") or "")) if mount.get("Source") else ""
    if not src or mount.get("RW") or mount.get("Type") not in (None, "bind"):
        return None
    if any(_under(src, root) for root in DATA_ROOTS):
        return f"data:{src}"
    parts = src.split("/")
    if _under(src, "/home") and ".claude" in parts:
        return f"data:{src}"
    return None


def _device_host_path(device: Any) -> str:
    if isinstance(device, dict):  # docker inspect form, or compose long form
        return str(device.get("PathOnHost") or device.get("source") or device)
    return str(device).split(":", 1)[0]


def _qualify(reason: str, host: Mapping[str, Any]) -> str:
    """host_reach says "devices"; the registry needs which ones, so adding /dev/mem is a new reason."""
    if reason == "devices":
        return "devices:" + ",".join(sorted(_device_host_path(d) for d in host.get("Devices") or []))
    if reason == "device_cgroup_rules":
        return "device_cgroup_rules:" + ",".join(sorted(str(r) for r in host.get("DeviceCgroupRules") or []))
    return reason


class _Override(list):
    """A `!override` sequence: replaces the base service's value instead of merging."""


class _OverrideMap(dict):
    """A `!override` mapping."""


class _Reset:
    """A `!reset` value: removes the key from the base service."""


class _ComposeLoader(yaml.SafeLoader):
    pass


def _override(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.SequenceNode):
        return _Override(loader.construct_sequence(node, deep=True))
    if isinstance(node, yaml.MappingNode):
        return _OverrideMap(loader.construct_mapping(node, deep=True))
    return loader.construct_scalar(node)


_ComposeLoader.add_constructor("!override", _override)
_ComposeLoader.add_constructor("!reset", lambda loader, node: _Reset())


def load_compose(text: str) -> dict[str, Any]:
    """A compose file as a dict, with compose's `!override` and `!reset` tags understood."""
    data = yaml.load(text, Loader=_ComposeLoader)  # noqa: S506 -- SafeLoader subclass
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ComposeReachError("compose file is not a mapping")
    return data


# Lists compose merges (by item) when a service extends another; every other key: the child wins.
_MERGED_LISTS = ("devices", "cap_add", "security_opt", "device_cgroup_rules")


def _volume_target(volume: Any) -> str:
    if isinstance(volume, dict):
        return str(volume.get("target") or "")
    parts = str(volume).split(":")
    return parts[1] if len(parts) > 1 else parts[0]


def _merge(base: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in base.items() if k != "extends"}
    for key, value in child.items():
        if key == "extends":
            continue
        if isinstance(value, _Reset):
            out.pop(key, None)
        elif isinstance(value, (_Override, _OverrideMap)):
            out[key] = value
        elif key == "volumes" and isinstance(value, list) and isinstance(out.get(key), list):
            merged = {_volume_target(v): v for v in out[key]}
            merged.update({_volume_target(v): v for v in value})
            out[key] = list(merged.values())
        elif key in _MERGED_LISTS and isinstance(value, list) and isinstance(out.get(key), list):
            out[key] = list(out[key]) + [v for v in value if v not in out[key]]
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def expand_service(services: Mapping[str, Any], name: str, _seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """A service with `extends` (same file) merged in, as compose does. `extends: {file: ...}` raises."""
    if name in _seen:
        raise ComposeReachError(f"extends loop: {' -> '.join(_seen + (name,))}")
    service = services.get(name)
    if service is None:
        raise ComposeReachError(f"extends names a service that is not in this file: {name!r}")
    service = dict(service or {})
    ext = service.get("extends")
    if not ext:
        return {k: v for k, v in service.items() if not isinstance(v, _Reset)}
    if isinstance(ext, str):
        ext = {"service": ext}
    if not isinstance(ext, Mapping) or ext.get("file"):
        raise ComposeReachError(f"extends from another file is not modelled: {ext!r}")
    base = expand_service(services, str(ext.get("service")), _seen + (name,))
    return _merge(base, service)


def parse_env_example(text: str) -> dict[str, str]:
    """KEY=VALUE lines of a .env_example (comments, blanks and `export` handled; quotes stripped)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.match(rf"^{_NAME}$", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        out[key] = value
    return out


def load_env(*paths: Path) -> dict[str, str]:
    """HOST_ENV, then each .env_example in order (later wins), as compose reads --env-file twice."""
    env = dict(HOST_ENV)
    for p in paths:
        if p.is_file():
            env.update(parse_env_example(p.read_text(encoding="utf-8", errors="replace")))
    return env
