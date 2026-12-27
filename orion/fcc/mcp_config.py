"""Render ephemeral MCP config for fcc-claude turns."""
from __future__ import annotations

import json
import os
import re
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from orion.fcc import mcp_names

_TEMPLATE_PATH = Path(__file__).resolve().parent / "fcc_claude_mcp.template.json"
_TMP_ROOT = Path("/tmp/orion-fcc-mcp")


@dataclass
class McpPreflightError(Exception):
    error_code: str
    message: str

    def __str__(self) -> str:
        return self.message


def _require(env: Mapping[str, str], key: str, *, error_code: str) -> str:
    val = str(env.get(key) or "").strip()
    if not val:
        raise McpPreflightError(error_code=error_code, message=f"Missing {key} in FCC env")
    return val


def _probe_convex_version(base_url: str, *, timeout_sec: float = 5.0) -> None:
    url = f"{str(base_url).rstrip('/')}/version"
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            if resp.status >= 400:
                raise McpPreflightError(
                    error_code="fcc_mcp_aitown_unreachable",
                    message=f"Convex /version returned {resp.status}",
                )
    except McpPreflightError:
        raise
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise McpPreflightError(
            error_code="fcc_mcp_aitown_unreachable",
            message=f"Convex unreachable at {base_url}: {exc}",
        ) from exc


def _probe_convex_auth(base_url: str, admin_key: str, *, timeout_sec: float = 8.0) -> None:
    payload = json.dumps({"path": "testing:stopAllowed", "args": {}, "format": "json"}).encode("utf-8")
    req = urllib.request.Request(
        f"{str(base_url).rstrip('/')}/api/query",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Convex {admin_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8")
        parsed = json.loads(body) if body.strip() else {}
        if isinstance(parsed, dict) and parsed.get("status") == "error":
            raise McpPreflightError(
                error_code="fcc_mcp_aitown_auth",
                message=str(parsed.get("errorMessage") or parsed),
            )
    except McpPreflightError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            raise McpPreflightError(
                error_code="fcc_mcp_aitown_auth",
                message=f"Convex auth rejected ({exc.code})",
            ) from exc
        raise McpPreflightError(
            error_code="fcc_mcp_aitown_unreachable",
            message=f"Convex auth probe failed ({exc.code})",
        ) from exc
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        raise McpPreflightError(
            error_code="fcc_mcp_aitown_unreachable",
            message=f"Convex auth probe failed: {exc}",
        ) from exc


def _require_tool(command: str, *, error_code: str) -> None:
    if shutil.which(command) is None:
        raise McpPreflightError(
            error_code=error_code,
            message=f"Required command not found on PATH: {command}",
        )


def _validate_context_mode_dir(raw: object) -> Path:
    """Context Mode needs an absolute, writable storage root (Docker volume)."""
    text = str(raw or "").strip()
    path = Path(text) if text else None
    if path is None or not path.is_absolute():
        raise McpPreflightError(
            error_code="fcc_mcp_context_mode_dir",
            message=f"Context Mode storage dir must be an absolute path, got {text!r}",
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise McpPreflightError(
            error_code="fcc_mcp_context_mode_dir",
            message=f"Context Mode storage dir not creatable: {path}: {exc}",
        ) from exc
    if not os.access(path, os.W_OK):
        raise McpPreflightError(
            error_code="fcc_mcp_context_mode_dir",
            message=f"Context Mode storage dir not writable: {path}",
        )
    return path


def _deep_replace(obj: Any, replacements: Dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: _deep_replace(v, replacements) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_replace(v, replacements) for v in obj]
    if isinstance(obj, str):
        out = obj
        for needle, repl in replacements.items():
            out = out.replace(needle, repl)
        return out
    return obj


def render_mcp_config(
    *,
    correlation_id: str,
    fcc_env: Mapping[str, str],
    tmp_dir: Optional[Path] = None,
    include_aitown: bool = False,
    aitown_env: Optional[Mapping[str, str]] = None,
    include_gitnexus: bool = False,
    include_context_mode: bool = False,
    context_mode_dir: Optional[str] = None,
    context_mode_project_dir: Optional[str] = None,
    reading_binding: Any = None,
    reading_only: bool = False,
    reading_bus_url: Optional[str] = None,
    introspect_binding: Any = None,
    introspect_bus_url: Optional[str] = None,
    reading_binding_file: Optional[Path] = None,
    introspect_binding_file: Optional[Path] = None,
    introspect_memory_allowed: bool = False,
) -> Path:
    """Render this process's MCP config.

    ``reading_binding``/``introspect_binding`` bind the tools to one turn (a
    spawned process). ``*_binding_file`` instead points the server at a file
    the warm pool rewrites per turn (orion/fcc/turn_binding_file.py); pass one
    form or the other per server, never both.
    """
    if reading_binding is not None and reading_binding_file is not None:
        raise ValueError("pass reading_binding or reading_binding_file, not both")
    if introspect_binding is not None and introspect_binding_file is not None:
        raise ValueError("pass introspect_binding or introspect_binding_file, not both")
    if reading_only:
        # Deliberate source readers need only built-in WebFetch/WebSearch.
        # An empty *explicit* config also works when normal MCP is disabled.
        return _write_mcp_config(correlation_id, {"mcpServers": {}}, tmp_dir)
    # No GitHub MCP server (spec 2026-12-03, A1): it started a container per turn with
    # `docker run`, which the Docker door refuses, and Juniper is retiring the harness MCP
    # servers. Orion reaches GitHub with the gh CLI and GH_TOKEN. The key may live in the
    # container env as well as ~/.fcc/.env (now mounted read-only, so nothing copies it there).
    firecrawl_env = {**fcc_env}
    if not str(firecrawl_env.get("FIRECRAWL_API_KEY") or "").strip():
        firecrawl_env["FIRECRAWL_API_KEY"] = os.environ.get("FIRECRAWL_API_KEY", "")
    firecrawl_key = _require(firecrawl_env, "FIRECRAWL_API_KEY", error_code="fcc_mcp_firecrawl_missing")
    _require_tool("npx", error_code="fcc_mcp_node_missing")

    template = json.loads(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    replacements = {
        "__FIRECRAWL_API_KEY__": firecrawl_key,
    }
    rendered = _deep_replace(template, replacements)

    if reading_binding is not None or reading_binding_file is not None:
        if not reading_bus_url:
            raise McpPreflightError("fcc_reading_bus_missing", "ORION_BUS_URL required for reading tools")
        if reading_binding_file is not None:
            reading_bind_env = {"ORION_READING_BINDING_FILE": str(reading_binding_file)}
        else:
            from orion.schemas.reading import ReadingToolBindingV1
            binding = ReadingToolBindingV1.model_validate(reading_binding)
            reading_bind_env = {"ORION_READING_BINDING": binding.model_dump_json()}
        rendered["mcpServers"][mcp_names.ORION_READING] = {
            "type": "stdio", "command": "python3",
            "args": ["-P", "-m", "orion.world_pulse_read.mcp_server"],
            "env": {"ORION_BUS_URL": reading_bus_url,
                    "PYTHONPATH": str(_TEMPLATE_PATH.parents[2]),
                    **reading_bind_env},
        }

    if introspect_binding is not None or introspect_binding_file is not None:
        if not introspect_bus_url:
            raise McpPreflightError("fcc_introspect_bus_missing", "ORION_BUS_URL required for introspect tools")
        if introspect_binding_file is not None:
            memory_allowed = bool(introspect_memory_allowed)
            introspect_bind_env = {"ORION_INTROSPECT_BINDING_FILE": str(introspect_binding_file)}
        else:
            from orion.schemas.introspect import IntrospectToolBindingV1
            ib = IntrospectToolBindingV1.model_validate(introspect_binding)
            memory_allowed = ib.memory_allowed
            introspect_bind_env = {"ORION_INTROSPECT_BINDING": ib.model_dump_json()}
        if include_aitown and memory_allowed:
            raise McpPreflightError(
                "fcc_introspect_outward_memory",
                "introspect memory access must be off when an outward-facing MCP (AI Town) is attached",
            )
        rendered["mcpServers"][mcp_names.ORION_INTROSPECT] = {
            "type": "stdio", "command": "python3",
            "args": ["-P", "-m", "orion.introspect.mcp_server"],
            "env": {"ORION_BUS_URL": introspect_bus_url,
                    "PYTHONPATH": str(_TEMPLATE_PATH.parents[2]),
                    **introspect_bind_env},
        }

    if include_aitown:
        ae = dict(aitown_env or fcc_env)
        convex_url = _require(ae, "AITOWN_CONVEX_URL", error_code="fcc_mcp_aitown_config")
        admin_key = _require(ae, "AITOWN_ADMIN_KEY", error_code="fcc_mcp_aitown_config")
        world_id = _require(ae, "AITOWN_WORLD_ID", error_code="fcc_mcp_aitown_config")
        _probe_convex_version(convex_url)
        _probe_convex_auth(convex_url, admin_key)
        rendered["mcpServers"][mcp_names.ORION_AITOWN] = {
            "type": "stdio",
            "command": "python3",
            "args": ["-m", "orion_aitown_mcp"],
            "env": {
                "AITOWN_CONVEX_URL": convex_url,
                "AITOWN_ADMIN_KEY": admin_key,
                "AITOWN_WORLD_ID": world_id,
                "AITOWN_ORION_AGENT_ID": str(ae.get("AITOWN_ORION_AGENT_ID") or ""),
                "AITOWN_ORION_PLAYER_ID": str(ae.get("AITOWN_ORION_PLAYER_ID") or ""),
            },
        }

    if include_gitnexus:
        # Read-oriented code-graph MCP (query/context/impact/trace) over the
        # host-built .gitnexus/ index; no secrets required. Requires a global
        # registry entry (~/.gitnexus/registry.json) resolving to the workspace.
        _require_tool("gitnexus", error_code="fcc_mcp_gitnexus_missing")
        rendered["mcpServers"][mcp_names.GITNEXUS] = {
            "type": "stdio",
            "command": "gitnexus",
            "args": ["mcp"],
        }

    if include_context_mode:
        # MCP-only stage: bare `context-mode` runs the stdio MCP server.
        # Plugin/hook mode is a separate patch and must not coexist with this
        # entry once the plugin owns the server (duplicate tool registration).
        _require_tool("context-mode", error_code="fcc_mcp_context_mode_missing")
        storage = _validate_context_mode_dir(context_mode_dir)
        project_dir = str(context_mode_project_dir or "").strip()
        if not project_dir:
            raise McpPreflightError(
                error_code="fcc_mcp_context_mode_config",
                message="Context Mode requires a project dir (HARNESS_FCC_WORKSPACE)",
            )
        rendered["mcpServers"][mcp_names.CONTEXT_MODE] = {
            "type": "stdio",
            "command": "context-mode",
            "env": {
                "CONTEXT_MODE_PLATFORM": "claude-code",
                "CONTEXT_MODE_PROJECT_DIR": project_dir,
                "CONTEXT_MODE_DIR": str(storage),
            },
        }

    return _write_mcp_config(correlation_id, rendered, tmp_dir)


def _write_mcp_config(correlation_id: str, rendered: dict, tmp_dir: Optional[Path]) -> Path:
    root = tmp_dir or _TMP_ROOT
    safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", str(correlation_id))
    out = root / f"{safe_id}.json"
    try:
        root.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rendered, indent=2), encoding="utf-8")
    except OSError as exc:
        raise McpPreflightError(
            error_code="fcc_mcp_render_failed",
            message=f"Failed to write MCP config: {exc}",
        ) from exc
    return out


def render_wonder_mcp_config(*, correlation_id: str, binding: Mapping[str, Any], tmp_dir: Optional[Path] = None) -> Path:
    return _write_mcp_config(correlation_id, {"mcpServers": wonder_mcp_servers(correlation_id=correlation_id, binding=binding)}, tmp_dir)


def wonder_mcp_servers(*, correlation_id: str, binding: Mapping[str, Any]) -> dict[str, Any]:
    """The only servers a wonder sitting may see: the wonder hands, nothing else."""
    return {
        "orion-wonder": {
            "type": "stdio",
            "command": "python3",
            "args": ["-P", "-m", "orion.wonder.mcp_server"],
            "env": {
                "PYTHONPATH": str(_TEMPLATE_PATH.parents[2]),
                "ORION_WONDER_BINDING": json.dumps(dict(binding)),
                "ORION_WONDER_CORRELATION_ID": correlation_id,
            },
        }
    }


def cleanup_mcp_config(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
