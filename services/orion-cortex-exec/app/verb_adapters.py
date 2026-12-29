from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
from uuid import uuid4

import yaml
import orion
from pydantic import BaseModel, Field

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.verbs.base import BaseVerb, VerbContext
from orion.core.verbs.models import VerbEffectV1
from orion.core.verbs.registry import verb
from orion.schemas.cortex.schemas import ExecutionPlan, PlanExecutionArgs, PlanExecutionRequest, PlanExecutionResult
from orion.schemas.notify import NotificationRequest
from orion.notify.client import NotifyClient
from orion.cognition.compactor.truncate import truncate_at_word_boundary
from orion.cognition.github_compactor.constants import (
    GITHUB_PULLS_MAX_PAGES,
    GITHUB_PULLS_PER_PAGE,
    PR_BODY_MAX_CHARS,
)

from .router import PlanRouter
from . import orch_paths
from .self_study_analysis import run_self_study_analysis
from .settings import settings
from .disk_health import (  # noqa: F401
    _normalize_nvme_smart_log,
    _normalize_smartctl_device,
    other_snapshot_names,
    read_disk_health_snapshot,
)
from .workflow_journal_exec import maybe_publish_workflow_journal_write
from .executor import _truncate_list

logger = logging.getLogger("orion.cortex.exec.verb_adapters")
VERBS_DIR = Path(orion.__file__).resolve().parent / "cognition" / "verbs"


@lru_cache(maxsize=128)
def _load_verb_recall_profile(verb_name: str | None) -> str | None:
    if not verb_name:
        return None
    path = VERBS_DIR / f"{verb_name}.yaml"
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        logger.warning("Failed to parse verb yaml for recall profile: %s", path)
        return None
    profile = data.get("recall_profile")
    if isinstance(profile, str):
        profile = profile.strip()
    return profile or None


class LegacyPlanOutput(BaseModel):
    result: PlanExecutionResult


@verb("legacy.plan")
class LegacyPlanVerb(BaseVerb[PlanExecutionRequest, LegacyPlanOutput]):
    input_model = PlanExecutionRequest
    output_model = LegacyPlanOutput

    async def execute(
        self,
        ctx: VerbContext,
        payload: PlanExecutionRequest,
    ) -> Tuple[LegacyPlanOutput, List[VerbEffectV1]]:
        bus = ctx.meta.get("bus")
        source = ctx.meta.get("source")
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or "unknown")

        if bus is None or source is None:
            logger.error("LegacyPlanVerb missing bus or source in context meta.")
            return LegacyPlanOutput(
                result=PlanExecutionResult(
                    verb_name=payload.plan.verb_name,
                    request_id=payload.args.request_id,
                    status="fail",
                    blocked=False,
                    blocked_reason=None,
                    steps=[],
                    mode=(payload.args.extra or {}).get("mode"),
                    final_text=None,
                    memory_used=False,
                    recall_debug={},
                    error="missing_execution_context",
                )
            ), []

        payload_context = payload.context or {}
        plan_metadata = payload.plan.metadata if isinstance(payload.plan.metadata, dict) else {}
        ctx_payload = {
            **payload_context,
            **(payload.args.extra or {}),
            "user_id": payload.args.user_id,
            "trigger_source": payload.args.trigger_source,
            "plan_metadata": plan_metadata,
        }
        if "personality_file" in plan_metadata:
            # Preserve personality declaration from verb profile metadata all the way into execution ctx.
            ctx_payload["personality_file"] = plan_metadata.get("personality_file")
        if payload.gpu_lease is not None:
            ctx_payload["gpu_lease"] = payload.gpu_lease.model_dump(mode="json")
        if payload.gateway_pool_wait_sec is not None:
            ctx_payload["gateway_pool_wait_sec"] = float(payload.gateway_pool_wait_sec)
        recall_cfg = ctx_payload.get("recall")
        if not isinstance(recall_cfg, dict):
            recall_cfg = {}

        verb_name = payload.plan.verb_name or ctx.meta.get("verb")
        recall_profile = _load_verb_recall_profile(verb_name)
        if recall_profile and not recall_cfg.get("profile"):
            recall_cfg = {**recall_cfg, "profile": recall_profile}
            ctx_payload["recall"] = recall_cfg

        diagnostic = False
        try:
            extra = payload.args.extra or {}
            options = extra.get("options") if isinstance(extra, dict) else {}
            diagnostic = bool(
                settings.diagnostic_mode
                or extra.get("diagnostic")
                or (isinstance(options, dict) and (options.get("diagnostic") or options.get("diagnostic_mode")))
            )
        except Exception:
            diagnostic = settings.diagnostic_mode

        if diagnostic:
            ctx_payload["diagnostic"] = True

        router = PlanRouter()
        result = await router.run_plan(
            bus,
            source=source,
            req=payload,
            correlation_id=correlation_id,
            ctx=ctx_payload,
        )
        journal_err = await maybe_publish_workflow_journal_write(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            payload=payload,
            result=result,
        )
        if journal_err:
            result = result.model_copy(update={"status": "fail", "error": journal_err})
        try:
            from .grammar_publish import flush_cortex_exec_grammar

            collector = ctx_payload.get("_cortex_exec_grammar_collector")
            if collector is not None:
                collector.record_result_emitted(
                    reply_present=bool(ctx.meta.get("reply_to") or ctx.meta.get("reply_channel")),
                    status=str(result.status),
                )
            await flush_cortex_exec_grammar(
                bus,
                collector,
                correlation_id=correlation_id,
                channel=settings.grammar_event_channel,
                source_name=settings.service_name,
                enabled=settings.publish_cortex_exec_grammar,
            )
        except Exception:
            logger.warning(
                "cortex_exec_grammar_legacy_plan_publish_failed corr=%s",
                correlation_id,
                exc_info=True,
            )
        return LegacyPlanOutput(result=result), []


def _actions_source(source: ServiceRef | None) -> ServiceRef:
    if isinstance(source, ServiceRef):
        return source
    return ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name)


def _metadata_from_payload(payload: PlanExecutionRequest) -> Dict[str, Any]:
    metadata = payload.context.get("metadata") if isinstance(payload.context, dict) else {}
    return metadata if isinstance(metadata, dict) else {}


class SkillVerbOutput(BaseModel):
    ok: bool = True
    status: str = "success"
    final_text: str | None = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Dict[str, Any] | None = None


class NotifyChatMessageOutput(SkillVerbOutput):
    notification_id: str | None = None


def _resolve_tailscale_binary() -> tuple[str | None, list[str]]:
    """
    Resolve a usable tailscale CLI path. Tries ORION_ACTIONS_TAILSCALE_PATH first, then
    common absolute paths, then PATH. Containers often lack `tailscale` on PATH even when
    the binary is bind-mounted at /usr/bin/tailscale (see docker-compose.tailscale-live.yml).
    """
    configured = str(settings.tailscale_path or "tailscale").strip() or "tailscale"
    seen: set[str] = set()
    candidates: list[str] = []
    for cand in (configured, "/usr/bin/tailscale", "/usr/sbin/tailscale", "tailscale"):
        if cand and cand not in seen:
            seen.add(cand)
            candidates.append(cand)
    for cand in candidates:
        path = Path(cand)
        if path.is_absolute():
            if path.is_file() and os.access(path, os.X_OK):
                return str(path.resolve()), candidates
        else:
            resolved = shutil.which(cand)
            if resolved:
                return resolved, candidates
    return None, candidates


def _resolve_nvidia_smi_binary() -> tuple[str | None, list[str]]:
    """Resolve nvidia-smi like the Tailscale CLI: env path, common mount targets, then PATH."""
    configured = str(settings.nvidia_smi_path or "").strip()
    seen: set[str] = set()
    candidates: list[str] = []
    for cand in (configured, "/usr/bin/nvidia-smi", "/usr/sbin/nvidia-smi", "nvidia-smi"):
        if cand and cand not in seen:
            seen.add(cand)
            candidates.append(cand)
    for cand in candidates:
        path = Path(cand)
        if path.is_absolute():
            if path.is_file() and os.access(path, os.X_OK):
                return str(path.resolve()), candidates
        else:
            resolved = shutil.which(cand)
            if resolved:
                return resolved, candidates
    return None, candidates


class SafeCommandRunner:
    def __init__(self, *, allowed_commands: set[str], timeout_sec: float) -> None:
        self.allowed_commands = set(allowed_commands)
        self.timeout_sec = float(timeout_sec)

    def run(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if not command:
            raise PermissionError("empty_command")
        binary = str(command[0]).strip()
        base = os.path.basename(binary) or binary
        if base not in self.allowed_commands:
            raise PermissionError(f"command_not_allowlisted:{binary}")
        if os.path.isabs(binary) and os.path.isfile(binary) and os.access(binary, os.X_OK):
            resolved = binary
        else:
            resolved = shutil.which(base)
        if not resolved:
            raise FileNotFoundError(base)
        run_kw: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": self.timeout_sec,
            "check": False,
            "cwd": cwd,
        }
        if env is not None:
            run_kw["env"] = env
        return subprocess.run([resolved, *command[1:]], **run_kw)


def _skill_args(payload: PlanExecutionRequest) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    metadata = _metadata_from_payload(payload)
    if isinstance(metadata.get("skill_args"), dict):
        out.update(metadata.get("skill_args") or {})
    extra = payload.args.extra or {}
    if isinstance(extra.get("skill_args"), dict):
        out.update(extra.get("skill_args") or {})
    return out


def _skill_result_output(*, skill_name: str, result: Dict[str, Any], ok: bool = True, status: str = "success", error: Dict[str, Any] | None = None) -> SkillVerbOutput:
    return SkillVerbOutput(
        ok=ok,
        status=status,
        final_text=json.dumps(result, sort_keys=True),
        metadata={"skill_name": skill_name, "skill_result": result},
        error=error,
    )


def _http_json_get(url: str, *, timeout_sec: float) -> Dict[str, Any]:
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
        data = response.read().decode("utf-8")
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("http_json_not_object")
    return payload


def _http_json_post(url: str, *, body: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
    """POST counterpart to ``_http_json_get`` -- no existing skill needed one
    until AskCameraVerb, which must send ``{task_type, request}`` to
    orion-vision-host's ``/v1/vision/task`` rather than merely GET a
    pre-computed projection."""
    encoded = json.dumps(body).encode("utf-8")
    request = Request(
        url,
        data=encoded,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
        data = response.read().decode("utf-8")
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("http_json_not_object")
    return payload


def _parse_nvidia_smi_csv(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 9:
            continue
        memory_used = float(parts[5])
        memory_total = float(parts[6]) if float(parts[6]) else 0.0
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "uuid": parts[2],
                "temperature_c": float(parts[3]),
                "utilization_gpu_pct": float(parts[4]),
                "memory_used_mb": memory_used,
                "memory_total_mb": memory_total,
                "memory_used_ratio": (memory_used / memory_total) if memory_total else 0.0,
                "power_draw_w": float(parts[7]) if parts[7] not in {"[N/A]", "N/A", ""} else None,
                "pstate": parts[8],
            }
        )
    return rows


def _map_docker_engine_containers(containers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    mapped: List[Dict[str, Any]] = []
    for container in containers:
        ports = container.get("Ports") if isinstance(container.get("Ports"), list) else []
        mapped.append(
            {
                "id": container.get("Id"),
                "name": ((container.get("Names") or [None])[0] or "").lstrip("/"),
                "image": container.get("Image"),
                "state": container.get("State"),
                "status": container.get("Status"),
                "command": container.get("Command"),
                "ports": [
                    {
                        "private_port": port.get("PrivatePort"),
                        "public_port": port.get("PublicPort"),
                        "type": port.get("Type"),
                    }
                    for port in ports
                ],
            }
        )
    return mapped


def _parse_docker_ps_lines(text: str) -> List[Dict[str, Any]]:
    containers: List[Dict[str, Any]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        containers.append(
            {
                "id": payload.get("ID") or payload.get("ID".lower()) or payload.get("Id"),
                "name": payload.get("Names") or payload.get("Name"),
                "image": payload.get("Image"),
                "state": payload.get("State"),
                "status": payload.get("Status"),
                "command": payload.get("Command"),
                "ports": payload.get("Ports"),
            }
        )
    return containers


_DOCKER_PRUNE_PREVIEW_MODE_ALIASES = frozenset({"preview", "dry_run", "dry-run", "plan", "simulate", "list"})
_DOCKER_PRUNE_EXECUTE_MODE_ALIASES = frozenset({"execute", "prune", "apply", "mutate"})


def _docker_prune_user_request_text(skill_args: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("user_request", "request", "prompt", "natural_language", "text", "description", "instruction"):
        val = skill_args.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " ".join(parts).strip()


def _docker_prune_nl_run_mode(text: str) -> Optional[str]:
    """Infer preview|execute from natural-language hints. None = no strong signal."""
    t = (text or "").lower().strip()
    if not t:
        return None
    if any(p in t for p in ("don't ", "do not ", "never prune", "should not prune", "without deleting", "no deletion")):
        return "preview"
    preview_markers = (
        "dry-run",
        "dry run",
        "dryrun",
        "would be pruned",
        "would be removed",
        "show me which",
        "which stopped containers",
        "preview mode",
        "preview only",
        "no changes",
        "list matching",
        "dry-run cleanup",
    )
    if any(m in t for m in preview_markers):
        return "preview"
    if re.search(r"\bprune\b", t):
        if "dry" in t or "would be" in t or "show me" in t:
            return "preview"
        return "execute"
    return None


def _resolve_docker_prune_run_mode(skill_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Resolve canonical run_mode: preview | execute. Default preview (no mutation)."""
    resolution: Dict[str, Any] = {"sources_considered": []}
    resolution["skill_arg_keys"] = sorted(str(k) for k in skill_args.keys())
    hint_blob = _docker_prune_user_request_text(skill_args)
    resolution["sources_considered"].append(
        {"step": "user_text_fields", "chars": len(hint_blob), "head": hint_blob[:220]}
    )
    raw_mode = skill_args.get("mode")
    if isinstance(raw_mode, str):
        m = raw_mode.strip().lower()
        if m in _DOCKER_PRUNE_PREVIEW_MODE_ALIASES:
            resolution["source"] = "mode_arg"
            resolution["raw_mode"] = raw_mode
            return "preview", resolution
        if m in _DOCKER_PRUNE_EXECUTE_MODE_ALIASES:
            resolution["source"] = "mode_arg"
            resolution["raw_mode"] = raw_mode
            return "execute", resolution

    if bool(skill_args.get("execute", False)):
        resolution["source"] = "execute_flag"
        resolution["sources_considered"].append({"step": "execute_flag", "value": True})
        return "execute", resolution

    if "dry_run" in skill_args:
        resolution["source"] = "dry_run_flag"
        dv = bool(skill_args.get("dry_run"))
        resolution["sources_considered"].append({"step": "dry_run_key", "value": dv})
        return ("preview" if dv else "execute"), resolution

    nl = _docker_prune_nl_run_mode(hint_blob)
    resolution["sources_considered"].append({"step": "nl_infer", "result": nl})
    if nl:
        resolution["source"] = "natural_language"
        resolution["natural_language"] = nl
        return nl, resolution

    resolution["source"] = "default_safe_preview"
    resolution["sources_considered"].append({"step": "fallback", "reason": "no_mode_flags_or_nl"})
    return "preview", resolution


def _docker_inspect_labels_and_size(runner: SafeCommandRunner, container_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Map full container id -> {created, size_root_fs, labels}."""
    out: Dict[str, Dict[str, Any]] = {}
    if not container_ids:
        return out
    chunk_size = 40
    for i in range(0, len(container_ids), chunk_size):
        chunk = container_ids[i : i + chunk_size]
        proc = runner.run(["docker", "container", "inspect", *chunk])
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            continue
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("Id") or "")
            if not cid:
                continue
            cfg = item.get("Config") if isinstance(item.get("Config"), dict) else {}
            labels = cfg.get("Labels") if isinstance(cfg.get("Labels"), dict) else {}
            try:
                sz = int(item.get("SizeRootFs") or 0)
            except (TypeError, ValueError):
                sz = 0
            out[cid] = {
                "created": str(item.get("Created") or ""),
                "size_root_fs": sz,
                "labels": labels,
            }
    return out


def _parse_docker_until_cutoff(until: str) -> Optional[datetime]:
    """Return cutoff UTC: containers with Created strictly before this instant are prune-eligible (Docker ``until`` semantics)."""
    u = str(until or "").strip()
    if not u:
        return None
    low = u.lower()
    now = datetime.now(timezone.utc)
    m = re.match(r"^(\d+)(h|m|d|s)$", low)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"h": timedelta(hours=n), "m": timedelta(minutes=n), "d": timedelta(days=n), "s": timedelta(seconds=n)}[unit]
        return now - delta
    try:
        dt = datetime.fromisoformat(u.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _docker_created_before(creates: str, cutoff: datetime) -> bool:
    if not creates or cutoff is None:
        return True
    try:
        # Docker inspect: "2024-01-15T10:00:00.123456789Z"
        cnorm = creates.replace("Z", "+00:00")
        if re.search(r"\.\d{7,}", cnorm):
            cnorm = re.sub(r"(\.\d{6})\d+", r"\1", cnorm)
        ct = datetime.fromisoformat(cnorm)
        if ct.tzinfo is None:
            ct = ct.replace(tzinfo=timezone.utc)
        return ct.astimezone(timezone.utc) < cutoff
    except Exception:
        return True


def _docker_label_protection_reason(labels: Dict[str, Any], keep_labels: List[str]) -> Optional[str]:
    if not isinstance(labels, dict) or not keep_labels:
        return None
    for kl in keep_labels:
        rule = str(kl).strip()
        if not rule:
            continue
        if "=" in rule:
            k, _, v = rule.partition("=")
            k, v = k.strip(), v.strip()
            if str(labels.get(k)) == v:
                return f"protected_label:{rule}"
        elif rule in labels:
            return f"protected_label_key:{rule}"
    return None


def _read_docker_engine_containers(sock_path: str) -> List[Dict[str, Any]]:
    request = b"GET /containers/json?all=1 HTTP/1.1\r\nHost: docker\r\nConnection: close\r\n\r\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3.0)
        client.connect(sock_path)
        client.sendall(request)
        chunks: list[bytes] = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    response = b"".join(chunks)
    header_blob, _, body = response.partition(b"\r\n\r\n")
    status_line = header_blob.splitlines()[0].decode("utf-8", errors="ignore") if header_blob else ""
    if " 200 " not in f" {status_line} ":
        raise RuntimeError(f"docker_engine_http_error:{status_line}")
    payload = json.loads(body.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("docker_engine_payload_invalid")
    return payload


def _normalize_biometrics_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    nodes = snapshot.get("nodes") if isinstance(snapshot.get("nodes"), dict) else {}
    cluster = snapshot.get("cluster") if isinstance(snapshot.get("cluster"), dict) else {}
    composite = cluster.get("composite") if isinstance(cluster.get("composite"), dict) else {}
    trend = cluster.get("trend") if isinstance(cluster.get("trend"), dict) else {}
    return {
        "status": snapshot.get("status") or "NO_SIGNAL",
        "reason": snapshot.get("reason"),
        "as_of": snapshot.get("as_of"),
        "freshness_s": snapshot.get("freshness_s"),
        "constraint": snapshot.get("constraint") or "NONE",
        "cluster": {"composite": composite, "trend": trend},
        "nodes": nodes,
    }


def _normalize_vision_window_current(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded view of orion-vision-window's GET /api/vision-window/current
    response (see services/orion-vision-window/app/projection.py::envelope_to_http_dict
    for the real wire shape: {status, source, snapshot_id, stream_id, generated_at,
    age_ms, envelope: {...VisionWindowPayload...}}).

    Deliberately drops `envelope.artifact_uris`/`upstream_event_ids`/`meta` (raw
    frame paths and bus correlation plumbing) -- no path back to a raw frame
    crosses out of this reader. That narrower claim only: this is NOT the same
    contract as PerceptionContextV1 (orion/schemas/situation.py), which is
    prose-only and explicitly gates structured per-object detections behind
    proposal-mode sign-off. This normalizer's `top_labels`/`item_count`/
    `detection_count` ARE structured per-object data -- acceptable for a
    skill-runner result read by cortex-exec/an LLM tool call, not equivalent to
    what's licensed to reach the situation brief.

    Never raises on malformed input -- a schema-drifted `top_labels` entry (not
    a [label, count] pair) is skipped rather than crashing the caller, since
    this function runs outside the HTTP-fetch try/except in LookAtCameraVerb.

    "stale" is real data, just aged -- orion-vision-window's own
    http_current_stale_check only flips the status field, the envelope's
    captions/labels stay populated. Only "empty" (nothing to report at all) and
    an unrecognized status count as unavailable.
    """
    status = str(payload.get("status") or "empty")
    envelope = payload.get("envelope") if isinstance(payload.get("envelope"), dict) else {}
    summary = envelope.get("summary") if isinstance(envelope.get("summary"), dict) else {}
    raw_top_labels = summary.get("top_labels") if isinstance(summary.get("top_labels"), list) else []
    top_labels: List[List[Any]] = []
    for pair in raw_top_labels[:5]:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            top_labels.append([pair[0], pair[1]])
    return {
        "available": status in ("ok", "stale"),
        "status": status,
        "window_id": payload.get("snapshot_id"),
        "stream_id": payload.get("stream_id"),
        "generated_at_epoch": payload.get("generated_at"),
        "age_ms": payload.get("age_ms"),
        "item_count": summary.get("item_count"),
        "detection_count": summary.get("detection_count"),
        "top_labels": top_labels,
        "captions": _truncate_list(summary.get("captions"), 3, 500),
    }


def _threshold_findings(*, biometrics_snapshot: Dict[str, Any] | None = None, gpu_snapshot: Dict[str, Any] | None = None, gpu_mem_threshold: float | None = None, biometrics_stability_threshold: float | None = None) -> List[str]:
    findings: List[str] = []
    if biometrics_snapshot and biometrics_stability_threshold is not None:
        cluster = biometrics_snapshot.get("cluster") if isinstance(biometrics_snapshot.get("cluster"), dict) else {}
        composite = cluster.get("composite") if isinstance(cluster.get("composite"), dict) else {}
        stability = composite.get("stability")
        try:
            if stability is not None and float(stability) < float(biometrics_stability_threshold):
                findings.append(f"biometrics_stability_below:{float(stability):.3f}")
        except Exception:
            pass
    if gpu_snapshot and gpu_mem_threshold is not None:
        gpus = gpu_snapshot.get("gpus") if isinstance(gpu_snapshot.get("gpus"), list) else []
        for gpu in gpus:
            try:
                ratio = float(gpu.get("memory_used_ratio") or 0.0)
            except Exception:
                ratio = 0.0
            if ratio > float(gpu_mem_threshold):
                findings.append(f"gpu_mem_above:{gpu.get('name') or gpu.get('index')}:{ratio:.3f}")
    return findings


def _notify_payload_from_findings(findings: List[str], *, metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "recipient_group": str(metadata.get("recipient_group") or "operators"),
        "session_id": str(metadata.get("session_id") or "skills_scheduler"),
        "title": "Orion Skills Threshold Alert",
        "body_text": "Threshold findings: " + "; ".join(findings),
        "dedupe_key": str(metadata.get("dedupe_key") or ("actions:skills:threshold:" + (findings[0] if findings else "none"))),
        "tags": ["actions", "skills", "threshold"],
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _classify_tailscale_peer(peer: Dict[str, Any]) -> str:
    if bool(peer.get("online")) or bool(peer.get("Online")):
        return "active"
    if bool(peer.get("active")) or bool(peer.get("Active")):
        return "idle"
    if bool(peer.get("offline")) or bool(peer.get("Offline")):
        return "offline"
    return "unknown"


def _parse_tailscale_status_json(payload: Dict[str, Any], *, probe_results: Dict[str, Any] | None = None) -> Dict[str, Any]:
    self_data = payload.get("Self") if isinstance(payload.get("Self"), dict) else {}
    peers = payload.get("Peer") if isinstance(payload.get("Peer"), dict) else {}
    observed_at = _utc_now_iso()
    nodes: List[Dict[str, Any]] = []
    backend_state = payload.get("BackendState")

    if self_data:
        self_name = str(self_data.get("HostName") or self_data.get("DNSName") or "self")
        nodes.append(
            {
                "node_name": self_name.rstrip("."),
                "tailscale_ip": self_data.get("TailscaleIPs", [None])[0] if isinstance(self_data.get("TailscaleIPs"), list) else None,
                "dns_name": str(self_data.get("DNSName") or "").rstrip(".") or None,
                "os": self_data.get("OS"),
                "tags": self_data.get("Tags") if isinstance(self_data.get("Tags"), list) else [],
                "owner": self_data.get("User") or self_data.get("Profile"),
                "local_backend_state": backend_state,
                "peer_status_classification": "active",
                "connection_info": {"relay": self_data.get("Relay"), "cur_addr": self_data.get("CurAddr")},
                "latency_probe": (probe_results or {}).get(self_name),
                "observed_at_utc": observed_at,
            }
        )

    for peer in peers.values():
        if not isinstance(peer, dict):
            continue
        node_name = str(peer.get("HostName") or peer.get("DNSName") or peer.get("ID") or "unknown").rstrip(".")
        nodes.append(
            {
                "node_name": node_name,
                "tailscale_ip": peer.get("TailscaleIPs", [None])[0] if isinstance(peer.get("TailscaleIPs"), list) else None,
                "dns_name": str(peer.get("DNSName") or "").rstrip(".") or None,
                "os": peer.get("OS"),
                "tags": peer.get("Tags") if isinstance(peer.get("Tags"), list) else [],
                "owner": peer.get("User") or peer.get("Profile"),
                "local_backend_state": backend_state,
                "peer_status_classification": _classify_tailscale_peer(peer),
                "connection_info": {"relay": peer.get("Relay"), "cur_addr": peer.get("CurAddr")},
                "latency_probe": (probe_results or {}).get(node_name),
                "observed_at_utc": observed_at,
            }
        )
    active_nodes = [n.get("node_name") for n in nodes if n.get("peer_status_classification") == "active" and n.get("node_name")]
    return {
        "available": True,
        "backend_state": backend_state,
        "observed_at_utc": observed_at,
        "node_count": len(nodes),
        "active_nodes": active_nodes,
        "nodes": nodes,
    }


def _derive_active_nodes(mesh_snapshot: Dict[str, Any], node_scope: List[str] | None = None) -> List[str]:
    scoped = {str(item).strip() for item in (node_scope or []) if str(item).strip()}
    out: List[str] = []
    for node in mesh_snapshot.get("nodes") if isinstance(mesh_snapshot.get("nodes"), list) else []:
        if not isinstance(node, dict):
            continue
        name = str(node.get("node_name") or "").strip()
        if not name:
            continue
        if scoped and name not in scoped:
            continue
        if str(node.get("peer_status_classification") or "unknown") == "active":
            out.append(name)
    return out



def _parse_skill_utc(value: object) -> datetime | None:
    """ISO timestamp (skill arg or GitHub field) -> aware UTC datetime, else None."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _truncate_pr_body(body: object, *, max_chars: int = PR_BODY_MAX_CHARS) -> str | None:
    text = str(body or "").strip()
    if not text:
        return None
    trimmed, _truncated = truncate_at_word_boundary(text, max_chars)
    return trimmed


def _infer_services_from_paths(paths: List[str]) -> List[str]:
    services: set[str] = set()
    for path in paths:
        p = str(path or "").strip("/")
        if not p:
            continue
        parts = p.split("/")
        if len(parts) >= 2 and parts[0] == "services":
            services.add(parts[1])
        elif len(parts) >= 2 and parts[0] == "orion":
            services.add(f"orion.{parts[1]}")
        else:
            services.add(parts[0])
    return sorted(services)


def _summarize_prs_by_service(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[int]] = {}
    for item in items:
        number = _safe_int(item.get("number"))
        if number is None:
            continue
        for svc in item.get("inferred_services") if isinstance(item.get("inferred_services"), list) else []:
            grouped.setdefault(str(svc), []).append(number)
    return [{"service": service, "pr_numbers": sorted(numbers)} for service, numbers in sorted(grouped.items())]


@verb("skills.system.time_now.v1")
class TimeNowVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        tz_name = str(skill_args.get("timezone") or os.getenv("ORION_TZ") or settings.orion_tz or "America/Denver")
        now_utc = datetime.now(timezone.utc)
        now_local = now_utc.astimezone(ZoneInfo(tz_name))
        result = {
            "timezone": tz_name,
            "local_iso": now_local.isoformat(),
            "utc_iso": now_utc.isoformat(),
            "local_date": now_local.date().isoformat(),
            "local_time": now_local.time().replace(microsecond=0).isoformat(),
        }
        return _skill_result_output(skill_name="skills.system.time_now.v1", result=result), []


@verb("skills.chat.discussion_window.v1")
class ChatDiscussionWindowVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Bounded SQL read of chat_history_log for journaling workflows (no session semantics)."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.discussion_window.sql_fetch import fetch_discussion_window
        from orion.schemas.discussion_window import DiscussionWindowRequestV1

        merged = dict(_skill_args(payload))
        try:
            req = DiscussionWindowRequestV1.model_validate(merged)
        except Exception as exc:
            return (
                _skill_result_output(
                    skill_name="skills.chat.discussion_window.v1",
                    result={"error": "invalid_request", "detail": str(exc)},
                    ok=False,
                    status="invalid",
                    error={"message": str(exc)},
                ),
                [],
            )
        db_url = (os.environ.get("DATABASE_URL") or "").strip() or str(
            settings.endogenous_runtime_sql_database_url or ""
        ).strip()
        if not db_url:
            return (
                _skill_result_output(
                    skill_name="skills.chat.discussion_window.v1",
                    result={"error": "missing_database_url"},
                    ok=False,
                    status="unavailable",
                    error={"message": "DATABASE_URL or ENDOGENOUS_RUNTIME_SQL_DATABASE_URL required"},
                ),
                [],
            )
        try:
            result_model = await asyncio.to_thread(fetch_discussion_window, db_url, req)
            result = result_model.model_dump(mode="json")
        except Exception as exc:
            logger.exception("skills.chat.discussion_window.v1 failed")
            return (
                _skill_result_output(
                    skill_name="skills.chat.discussion_window.v1",
                    result={"error": "fetch_failed", "detail": str(exc)},
                    ok=False,
                    status="error",
                    error={"message": str(exc)},
                ),
                [],
            )
        return _skill_result_output(skill_name="skills.chat.discussion_window.v1", result=result), []


@verb("skills.gpu.nvidia_smi_snapshot.v1")
class NvidiaSmiSnapshotVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        runner = SafeCommandRunner(allowed_commands={"nvidia-smi"}, timeout_sec=settings.skills_command_timeout_sec)
        smi_bin, _cands = _resolve_nvidia_smi_binary()
        if not smi_bin:
            result = {"available": False, "reason": "nvidia_smi_not_installed", "gpus": []}
            return _skill_result_output(skill_name="skills.gpu.nvidia_smi_snapshot.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
        command = [
            smi_bin,
            "--query-gpu=index,name,uuid,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,pstate",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = await asyncio.to_thread(runner.run, command)
        except FileNotFoundError:
            result = {"available": False, "reason": "nvidia_smi_not_installed", "gpus": []}
            return _skill_result_output(skill_name="skills.gpu.nvidia_smi_snapshot.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
        except PermissionError as exc:
            result = {"available": False, "reason": str(exc), "gpus": []}
            return _skill_result_output(skill_name="skills.gpu.nvidia_smi_snapshot.v1", result=result, ok=False, status="blocked", error={"message": str(exc)}), []
        if proc.returncode != 0:
            result = {"available": False, "reason": (proc.stderr or proc.stdout or "nvidia_smi_failed").strip(), "gpus": []}
            return _skill_result_output(skill_name="skills.gpu.nvidia_smi_snapshot.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
        gpus = _parse_nvidia_smi_csv(proc.stdout)
        result = {"available": True, "gpu_count": len(gpus), "gpus": gpus}
        return _skill_result_output(skill_name="skills.gpu.nvidia_smi_snapshot.v1", result=result), []


@verb("skills.docker.ps_status.v1")
class DockerPsStatusVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        backend = None
        containers: List[Dict[str, Any]] = []
        sock_path = settings.docker_sock_path
        try:
            if sock_path and os.path.exists(sock_path):
                backend = "engine_api"
                raw = await asyncio.to_thread(_read_docker_engine_containers, sock_path)
                containers = _map_docker_engine_containers(raw)
        except Exception:
            backend = None
            containers = []
        if backend is None:
            runner = SafeCommandRunner(allowed_commands={"docker"}, timeout_sec=settings.skills_command_timeout_sec)
            try:
                proc = await asyncio.to_thread(runner.run, ["docker", "ps", "--format", "{{json .}}", "-a"])
            except (PermissionError, FileNotFoundError) as exc:
                result = {"available": False, "backend": None, "reason": str(exc), "containers": []}
                return _skill_result_output(skill_name="skills.docker.ps_status.v1", result=result, ok=False, status="unavailable", error={"message": str(exc)}), []
            if proc.returncode != 0:
                result = {"available": False, "backend": None, "reason": (proc.stderr or proc.stdout or "docker_ps_failed").strip(), "containers": []}
                return _skill_result_output(skill_name="skills.docker.ps_status.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
            backend = "docker_ps"
            containers = _parse_docker_ps_lines(proc.stdout)
        result = {"available": True, "backend": backend, "container_count": len(containers), "containers": containers}
        return _skill_result_output(skill_name="skills.docker.ps_status.v1", result=result), []


@verb("skills.biometrics.snapshot.v1")
class BiometricsSnapshotVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        base_url = str(settings.biometrics_service_url).rstrip("/")
        try:
            raw = await asyncio.to_thread(_http_json_get, f"{base_url}/snapshot", timeout_sec=float(settings.biometrics_http_timeout_sec))
        except Exception as exc:
            result = {"available": False, "reason": str(exc)}
            return _skill_result_output(skill_name="skills.biometrics.snapshot.v1", result=result, ok=False, status="unavailable", error={"message": str(exc)}), []
        result = _normalize_biometrics_snapshot(raw)
        return _skill_result_output(skill_name="skills.biometrics.snapshot.v1", result=result), []


@verb("skills.physiology.state.v1")
class PhysiologyStateVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion's body-economy read: GET /physiology/report on orion-durable-runs, rendered as plain
    first-person text (orion/physiology/report_text.py, the same words `dig body-economy` prints).
    skill_args: sections (list or comma string; default overview), window (24h|7d|30d), family."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.physiology import report_text as rt

        name = "skills.physiology.state.v1"
        args = _skill_args(payload)
        window = str(args.get("window") or "24h").strip()
        family = (str(args.get("family")).strip() or None) if args.get("family") else None
        try:
            sections = rt.normalize_sections(args.get("sections"))
            report = await asyncio.to_thread(
                rt.fetch_report, base_url=str(settings.physiology_report_url), window=window, sections=sections,
                family=family, timeout_sec=float(settings.physiology_report_timeout_sec))
        except (ValueError, rt.ReportUnavailable) as exc:
            reason = str(exc)
            result = {"available": False, "reason": reason, "text": f"I could not read my body report: {reason}"}
            return SkillVerbOutput(ok=False, status="unavailable", final_text=result["text"],
                                   metadata={"skill_name": name, "skill_result": result},
                                   error={"message": reason}), []
        # Same turn-sized cap as `dig body-economy` (40 lines / 4000 chars); a cut is said in the text.
        text = rt.cap_text(rt.render_report_text(report, sections))
        result = {"available": True, "window": window, "sections": list(sections), "family": family,
                  "generated_at": report.get("generated_at"), "missing": report.get("missing") or [], "text": text}
        return SkillVerbOutput(ok=True, status="success", final_text=text,
                               metadata={"skill_name": name, "skill_result": result}), []


@verb("skills.body.inspect.v1")
class BodyInspectVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion's car body read (body car Phase 3 spec §3.4): Hub GET /api/physical-body/state
    passed through unchanged, plus the latest orion-body frame pointer with look=true.
    final_text is the deterministic one-line summary (orion/embodiment/body_inspect.py).
    Hub unreachable -> status hub_unreachable, ok False; never a cached live."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.embodiment import body_inspect as bi

        name = "skills.body.inspect.v1"
        args = _skill_args(payload)
        result = await asyncio.to_thread(
            bi.inspect, hub_base_url=str(settings.body_inspect_hub_url),
            look=bi.parse_look(args.get("look")), timeout_sec=float(settings.body_inspect_timeout_sec))
        if result["status"] == "hub_unreachable":
            return SkillVerbOutput(ok=False, status="unavailable", final_text=result["summary"],
                                   metadata={"skill_name": name, "skill_result": result},
                                   error={"message": result.get("reason") or "hub_unreachable"}), []
        return SkillVerbOutput(ok=True, status="success", final_text=result["summary"],
                               metadata={"skill_name": name, "skill_result": result}), []


@verb("skills.body.traverse.v1")
class BodyTraverseVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion asks its car for ONE bounded move (body car Phase 6 spec 6.2). All the logic is in
    orion/embodiment/body_traverse.py: origin check (chat turn with Juniper only), the four argument
    words, the Hub body state read, one PhysicalBodyActionRequestV1 on the bus, and the wait for the Pi's
    outcome. No model call, no now read, no retry. ok is True only for a completed move; a refusal or
    outcome_unknown is ok False, so the step is never a false green."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.embodiment import body_traverse as bt

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or uuid4())
        bus = ctx.meta.get("bus")
        result = await bt.traverse(
            args=_skill_args(payload), origin=origin, bus=bus,
            source=_actions_source(ctx.meta.get("source")) if bus is not None else None,
            correlation_id=correlation_id, hub_base_url=str(settings.body_inspect_hub_url),
            timeout_sec=float(settings.body_inspect_timeout_sec))
        # why is Orion's own text: it stays in the request and the stored row, not in this log line.
        logger.info("body_traverse corr_id=%s action_id=%s sent=%s status=%s reason=%s", correlation_id,
                    result.get("action_id"), result.get("sent"), result.get("status"), result.get("reason"))
        metadata = {"skill_name": bt.SKILL, "skill_result": result}
        if result["status"] == "completed":
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        status = "unknown" if result["status"] == bt.OUTCOME_UNKNOWN else (
            "refused" if not result["sent"] or result["status"] == "rejected" else "failed")
        return SkillVerbOutput(ok=False, status=status, final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.body.roam.v1")
class BodyRoamVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion starts, stops or re-aims a free roam of their car. All the logic is in
    orion/embodiment/body_roam_verb.py: origin check (a chat turn with Juniper or Orion's own run), the
    argument words, the Hub body state read (a live roam window), one PhysicalBodyRoamRequestV1 on the bus,
    and the wait for the Pi's answer. No model call, no retry. ok is True only when the Pi accepted; a
    refusal or outcome_unknown is ok False, so the step is never a false green."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.embodiment import body_roam_verb as br

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or uuid4())
        bus = ctx.meta.get("bus")
        result = await br.roam(
            args=_skill_args(payload), origin=origin, bus=bus,
            source=_actions_source(ctx.meta.get("source")) if bus is not None else None,
            correlation_id=correlation_id, hub_base_url=str(settings.body_inspect_hub_url),
            timeout_sec=float(settings.body_inspect_timeout_sec))
        # intent and why are Orion's own text: they stay in the request and the result, not in this log line.
        logger.info("body_roam corr_id=%s request_id=%s op=%s sent=%s status=%s why_code=%s", correlation_id,
                    result.get("request_id"), result.get("op"), result.get("sent"), result.get("status"),
                    result.get("why_code"))
        metadata = {"skill_name": br.SKILL, "skill_result": result}
        if result["status"] == br.ACCEPTED:
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        status = "unknown" if result["status"] == br.OUTCOME_UNKNOWN else "refused"
        return SkillVerbOutput(ok=False, status=status, final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['why_code']}"}), []


@verb("skills.body.place.v1")
class BodyPlaceVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion forgets a place their car remembers, refuses it for good, or takes a refusal back. All the logic is in
    orion/embodiment/body_place_verb.py: origin check (the roam verb's), the argument words, one BodyPlaceRequestV1 on
    the bus, and the wait for the planner's answer. No model call, no retry. ok is True for a preview and for a
    finished act; a refusal, no answer or outcome_unknown is ok False."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.embodiment import body_place_verb as bp

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or uuid4())
        bus = ctx.meta.get("bus")
        result = await bp.place(
            args=_skill_args(payload), origin=origin, bus=bus,
            source=_actions_source(ctx.meta.get("source")) if bus is not None else None, correlation_id=correlation_id)
        # The place and the code stay out of the log.
        logger.info("body_place corr_id=%s request_id=%s op=%s sent=%s status=%s why_code=%s", correlation_id,
                    result.get("request_id"), result.get("op"), result.get("sent"), result.get("status"),
                    result.get("why_code"))
        metadata = {"skill_name": bp.SKILL, "skill_result": result}
        if result["status"] in (bp.PREVIEW, bp.DONE):
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        status = {bp.OUTCOME_UNKNOWN: "unknown", bp.NO_ANSWER: "unavailable"}.get(result["status"], "refused")
        return SkillVerbOutput(ok=False, status=status, final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['why_code']}"}), []


@verb("skills.mesh.rest.v1")
class MeshRestVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Juniper puts circe or hecate to rest, or wakes it. All the logic is in orion/rest_mode/act.py: origin check
    (Juniper only), the two arguments, one write of the rest record. No model call, no power action."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.rest_mode import act

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or uuid4())
        bus = ctx.meta.get("bus")
        result = await act.mark(args=_skill_args(payload), origin=origin, correlation_id=correlation_id,
                                redis_of=(lambda: bus.redis) if getattr(bus, "enabled", False) else None)
        logger.info("mesh_rest corr_id=%s host=%s action=%s status=%s reason=%s", correlation_id, result.get("host"),
                    result.get("action"), result["status"], result["reason"])
        metadata = {"skill_name": act.SKILL, "skill_result": result}
        if result["status"] in ("marked", "unchanged"):
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        return SkillVerbOutput(ok=False, status=result["status"], final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.exploration.commission_look.v1")
class CommissionLookVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """A thought of Prime asks an explorer to look somewhere. All the logic is in orion/exploration/commission_look.py: the origin check
    (orion-mind's Prime loop only), the one argument, one HTTP call to orion-mind, which alone writes the agenda. No model call."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.exploration import commission_look

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        result = await asyncio.to_thread(
            commission_look.forward, args=_skill_args(payload), origin=origin, mind_url=str(settings.commission_look_mind_url),
            timeout_sec=float(settings.commission_look_timeout_sec))
        logger.info("commission_look request=%s status=%s reason=%s", result["request_id"], result["status"], result["reason"])
        metadata = {"skill_name": commission_look.SKILL, "skill_result": result}
        if result["status"] == "admitted":
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        return SkillVerbOutput(ok=False, status=result["status"], final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.perception.prime_look.v1")
class PrimeLookVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """A thought of Prime asks a camera one question. All the logic is in orion/prime/look_verb.py: the origin check (orion-mind's Prime
    loop only), the one argument, one HTTP call to orion-vision-council, which has the pictures and asks the model."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.prime import look_verb

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        result = await asyncio.to_thread(look_verb.forward, args=_skill_args(payload), origin=origin,
                                         council_url=str(settings.prime_look_council_url))
        look_id = (result["look"] or {}).get("look_id")
        logger.info("prime_look look=%s status=%s reason=%s", look_id, result["status"], result["reason"])
        metadata = {"skill_name": look_verb.SKILL, "skill_result": result}
        if result["status"] in ("answered", "cannot_tell"):
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        return SkillVerbOutput(ok=False, status=result["status"], final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.exploration.commission_work.v1")
class CommissionWorkVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """A thought of Prime asks for an investigation or a review. All the logic is in orion/exploration/commission_work.py: the origin check
    (orion-mind's Prime loop only), the one argument, one HTTP call to orion-durable-runs, which starts the run or refuses it."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.exploration import commission_work

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        result = await asyncio.to_thread(
            commission_work.forward, args=_skill_args(payload), origin=origin, runs_url=str(settings.commission_work_runs_url),
            timeout_sec=float(settings.commission_work_timeout_sec))
        logger.info("commission_work request=%s status=%s reason=%s", result["request_id"], result["status"], result["reason"])
        metadata = {"skill_name": commission_work.SKILL, "skill_result": result}
        if result["status"] == "admitted":
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        return SkillVerbOutput(ok=False, status=result["status"], final_text=result["summary"], metadata=metadata,
                               error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.pursuit.v1")
class PursuitVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Orion opens a pursuit, says what is next, or picks one up; Juniper stops one. All the logic is in orion/pursuit/verb.py: the origin check,
    the one argument, one HTTP call to orion-durable-runs. ok is True only when the choice was stored."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.pursuit import verb as pursuit_verb

        origin = payload.context.get("turn_origin") if isinstance(payload.context, dict) else None
        result = await asyncio.to_thread(
            pursuit_verb.forward, args=_skill_args(payload), origin=origin, runs_url=str(settings.commission_work_runs_url),
            timeout_sec=float(settings.commission_work_timeout_sec))
        # The reason and the words are Orion's or Juniper's: they stay in the result, not in this log line.
        logger.info("pursuit_verb corr_id=%s status=%s pursuit=%s", ctx.meta.get("correlation_id"), result["status"],
                    (result["answer"] or {}).get("pursuit_id"))
        metadata = {"skill_name": result["skill_name"], "skill_result": result}
        if result["status"] == pursuit_verb.STORED:
            return SkillVerbOutput(ok=True, status="success", final_text=result["summary"], metadata=metadata), []
        return SkillVerbOutput(ok=False, status="unknown" if result["status"] == pursuit_verb.UNKNOWN else "refused", final_text=result["summary"],
                               metadata=metadata, error={"message": f"{result['status']}:{result['reason']}"}), []


@verb("skills.integration.measure.v1")
class IntegrationMeasureVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Starts one integration.measure run in orion-durable-runs through cortex-orch's durable front door, and returns its id. No model call.

    The answer says the run is registered, or why not. It never says how the measurement went: that comes later."""

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        from orion.schemas.durable_run import DurableRunRequestV1
        from orion.schemas.integration_measure import (
            INTEGRATION_MEASURE_SKILL, INTEGRATION_MEASURE_WORKFLOW, IntegrationMeasureRunBriefV1, last_window_end, run_id_for,
        )
        from orion.schemas.resource_admission import ResourceRequirementV1

        from .durable_kickoff import receipt_mismatch, submit_durable_run

        def said(status: str, reason: str | None = None, **found: Any) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
            ok = status == "accepted"
            (logger.info if ok else logger.warning)("integration_measure_verb status=%s run=%s reason=%s", status, found.get("run_id"), reason)
            return _skill_result_output(skill_name=INTEGRATION_MEASURE_SKILL, result={"status": status, "reason": reason, **found},
                                        ok=ok, status="success" if ok else status, error=None if ok else {"message": f"{status}:{reason}"}), []

        args, latest = _skill_args(payload), last_window_end(datetime.now(timezone.utc))
        if set(args) - {"window_end"}:
            return said("refused", "bad_arguments: it takes window_end and nothing else")
        try:
            brief = IntegrationMeasureRunBriefV1(integration_measure=INTEGRATION_MEASURE_WORKFLOW, window_end=args.get("window_end") or latest)
        except ValueError as exc:
            return said("refused", f"bad_arguments: {str(exc)[:300]}")
        found = {"run_id": run_id_for(brief.window_end), "window_end": brief.window_end.isoformat()}
        if brief.window_end > latest:
            return said("refused", "the window is not over, or its last rows are still arriving", **found)
        bus = ctx.meta.get("bus")
        if bus is None:
            return said("unavailable", "missing_bus", **found)
        # Everything but requested_at follows from the window, so the same window asked for twice is the same request to the run store.
        # The front door requires a lane name (pr.review_brief sends the same one). The run asks the GPU pool for nothing.
        request = DurableRunRequestV1(
            run_id=found["run_id"], workflow=INTEGRATION_MEASURE_WORKFLOW, correlation_id=found["run_id"], brief=brief,
            admission=ResourceRequirementV1(resource="llm.route.agent", preferred_lane="agent", priority="background"))
        reply = await submit_durable_run(
            bus=bus, source=_actions_source(ctx.meta.get("source")), request=request,
            request_channel=orch_paths.CORTEX_ORCH_REQUEST_CHANNEL,
            reply_channel=f"orion:cortex:result:integration-measure-kickoff:{found['run_id']}:{uuid4().hex[:8]}",
            envelope_correlation_id=orch_paths._as_envelope_correlation_id(found["run_id"]),
            session_id="integration-measure", user_message=INTEGRATION_MEASURE_WORKFLOW)
        mismatch = receipt_mismatch(reply, request)
        return said("unavailable", mismatch, **found) if mismatch is not None else said("accepted", **found)


@verb("skills.biometrics.raw_recent.v1")
class BiometricsRawRecentVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        query = urlencode({k: v for k, v in {"limit": skill_args.get("limit", 10), "node": skill_args.get("node")}.items() if v is not None})
        base_url = str(settings.biometrics_service_url).rstrip("/")
        url = f"{base_url}/raw/recent" + (f"?{query}" if query else "")
        try:
            raw = await asyncio.to_thread(_http_json_get, url, timeout_sec=float(settings.biometrics_http_timeout_sec))
        except Exception as exc:
            result = {"available": False, "reason": str(exc), "items": []}
            return _skill_result_output(skill_name="skills.biometrics.raw_recent.v1", result=result, ok=False, status="unavailable", error={"message": str(exc)}), []
        return _skill_result_output(skill_name="skills.biometrics.raw_recent.v1", result=raw), []


@verb("skills.perception.look_at_camera.v1")
class LookAtCameraVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Read-only look at what orion-vision-window's current window projection
    shows right now.

    First cut of the `look()` primitive from Movement III / P1 in
    docs/superpowers/specs/2026-08-12-perception-frontier-design.md. Does NOT
    trigger a fresh capture -- reads whatever the passive windowed pipeline
    already produced, on that pipeline's own cadence. The on-demand,
    direct-vision-host-RPC version this docstring used to name as future
    work now exists: see AskCameraVerb (skills.perception.ask_camera.v1,
    added 2026-08-21) for a real question against the most recent captured
    frame, bypassing window/council entirely.
    """

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        stream_id = skill_args.get("stream_id")
        base_url = str(settings.vision_window_service_url).rstrip("/")
        path = (
            f"/api/vision-window/streams/{quote(str(stream_id), safe='')}/current"
            if isinstance(stream_id, str) and stream_id.strip()
            else "/api/vision-window/current"
        )
        try:
            raw = await asyncio.to_thread(
                _http_json_get,
                f"{base_url}{path}",
                timeout_sec=float(settings.vision_window_http_timeout_sec),
            )
            result = _normalize_vision_window_current(raw if isinstance(raw, dict) else {})
        except Exception as exc:
            result = {"available": False, "status": "unavailable", "reason": str(exc)}
            return _skill_result_output(
                skill_name="skills.perception.look_at_camera.v1",
                result=result,
                ok=False,
                status="unavailable",
                error={"message": str(exc)},
            ), []
        if not result["available"]:
            return _skill_result_output(
                skill_name="skills.perception.look_at_camera.v1",
                result=result,
                ok=False,
                status=result["status"],
                error={"message": f"no_current_window:{result['status']}"},
            ), []
        return _skill_result_output(skill_name="skills.perception.look_at_camera.v1", result=result), []


@verb("skills.imagination.render_scene.v1")
class RenderSceneVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Spend real GPU watts to make an image, because Orion chose to.

    Orion's first OUTWARD action. Every other verb reachable from the dispatch
    repertoire either observes Orion (inspect/summarize/observe) or tidies it
    (maintain); this one produces something that did not exist before, and costs
    a physical resource on circe to make.

    Routed through orion-thought's visual chain rather than calling the diffusion
    host directly, deliberately: the chain already owns prompt building,
    artifact storage, captioning and the continuity reset, AND the ambient
    thermal gate. The room the GPU heats can refuse this action, which is the
    only budget in the repo whose referent sits outside Orion.

    A refusal is a SUCCESS of the verb, not a failure of it: `ok` stays true and
    `refused` says what happened. Reporting a thermal refusal as an error would
    make Orion's own restraint look like a broken service, and would poison the
    action's measured effect posterior with failures that never ran.

    Dispatched runs (a `dispatch_id` is present) go through the admitted
    `reverie.visual` durable workflow when CORTEX_EXEC_RENDER_SCENE_DURABLE_ENABLED
    is on: this verb only submits, and execution-dispatch settles the real
    outcome from the run's terminal state. Manual runs keep the direct call.
    """

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        base_url = str(settings.thought_service_url).rstrip("/")
        from orion.schemas.reverie_visual import VisualRunRequestV1
        extra = payload.args.extra or {}
        skill_args = extra.get("skill_args") or extra
        request = VisualRunRequestV1.model_validate({
            **{key: skill_args[key] for key in ("dispatch_id", "proposal_id", "decision_id", "visual_baseline") if key in skill_args},
            "correlation_id": str(ctx.meta.get("correlation_id") or payload.args.request_id or "unknown"),
        })
        if settings.render_scene_durable_enabled and request.dispatch_id:
            return await _submit_render_scene_durable(ctx, request), []
        try:
            raw = await asyncio.to_thread(
                _http_json_post,
                f"{base_url}/visual-chain/run-once",
                body=request.model_dump(mode="json"),
                timeout_sec=float(settings.thought_http_timeout_sec),
            )
        except Exception as exc:
            return _skill_result_output(
                skill_name="skills.imagination.render_scene.v1",
                result={"ran": False, "refused": False, "reason": str(exc), "outcome": "unknown"},
                ok=False,
                status="unavailable",
                error={"message": str(exc)},
            ), []

        data = raw if isinstance(raw, dict) else {}
        result = {
            "outcome": data.get("outcome", "unknown"),
            "execution_receipt": data.get("execution_receipt"),
            "ran": bool(data.get("ran")),
            "refused": bool(data.get("refused")),
            "chain_id": data.get("chain_id"),
            "terminal_reason": data.get("terminal_reason"),
            # How long the visual chain's single-flight lock has been held, when
            # this call bounced off it. Review finding: this allowlist silently
            # dropped the field, so orion-thought's claim that "a dispatch that
            # keeps bouncing off this can say whether it is bouncing off the same
            # stuck run" was false end-to-end -- the value existed in the HTTP
            # response and died here. Same shape as a closed codec allowlist
            # dropping metadata['source'].
            "held_sec": data.get("held_sec"),
            "reason": data.get("reason"),
            "detail": data.get("detail"),
        }
        return _skill_result_output(
            skill_name="skills.imagination.render_scene.v1",
            result=result,
            status="refused" if result["refused"] else "ok",
        ), []


RENDER_SCENE_SKILL = "skills.imagination.render_scene.v1"


def _render_scene_retry_window_sec() -> float:
    from orion.schemas.reverie_visual_run import REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC

    configured = float(settings.render_scene_retry_window_sec or 0.0)
    if configured <= 0:
        from orion.reverie.baseline import load_baseline_policy

        configured = float(load_baseline_policy().interval_sec)
    return min(configured, REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC)


async def _submit_render_scene_durable(ctx: VerbContext, request: Any) -> SkillVerbOutput:
    """Submit one `reverie.visual` run and return as soon as the receipt proves it
    exists. The result is `outcome="unknown"` plus a pending settlement: the verb
    has not made an image yet, and saying anything else would be a guess.

    No fallback to the direct call on a failed submit. The run id is deterministic
    per dispatch, so an accepted-but-unconfirmed submit may still be running; a
    direct call on top of it could render the same dispatch twice.
    """
    from orion.schemas.durable_run import DurableRunRequestV1
    from orion.schemas.resource_admission import ResourceRequirementV1
    from orion.schemas.reverie_visual_run import (
        REVERIE_VISUAL_HOLD_LANE,
        REVERIE_VISUAL_WORKFLOW,
        ReverieVisualRunBriefV1,
        reverie_visual_run_id,
    )

    from .durable_kickoff import receipt_mismatch, submit_durable_run

    dispatch_id = str(request.dispatch_id)
    run_id = reverie_visual_run_id(dispatch_id)
    correlation_id = str(request.correlation_id or ctx.meta.get("correlation_id") or dispatch_id)
    submitted_at = datetime.now(timezone.utc)
    deadline_at = submitted_at + timedelta(seconds=_render_scene_retry_window_sec())
    base = {"outcome": "unknown", "ran": False, "refused": False, "durable_run_id": run_id}

    def _not_submitted(reason: str) -> SkillVerbOutput:
        logger.warning("render_scene_durable_not_submitted dispatch=%s run=%s reason=%s", dispatch_id, run_id, reason)
        return _skill_result_output(
            skill_name=RENDER_SCENE_SKILL,
            result={**base, "reason": reason, "settlement": {"state": "not_submitted", "durable_run_id": run_id, "reason": reason}},
            ok=False,
            status="unavailable",
            error={"message": reason},
        )

    bus = ctx.meta.get("bus")
    if bus is None:
        return _not_submitted("missing_bus")
    try:
        durable_request = DurableRunRequestV1(
            run_id=run_id,
            workflow=REVERIE_VISUAL_WORKFLOW,
            correlation_id=correlation_id,
            requested_at=submitted_at,
            brief=ReverieVisualRunBriefV1(visual_request=request),
            admission=ResourceRequirementV1(
                resource=f"service.route.{REVERIE_VISUAL_HOLD_LANE}",
                preferred_lane=REVERIE_VISUAL_HOLD_LANE,
                deadline_at=deadline_at,
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return _not_submitted(f"invalid_request:{exc}")

    reply = await submit_durable_run(
        bus=bus,
        source=_actions_source(ctx.meta.get("source")),
        request=durable_request,
        request_channel=orch_paths.CORTEX_ORCH_REQUEST_CHANNEL,
        reply_channel=f"orion:cortex:result:reverie-visual-kickoff:{run_id}:{uuid4().hex[:8]}",
        envelope_correlation_id=orch_paths._as_envelope_correlation_id(correlation_id),
        session_id="reverie-visual",
        user_message=REVERIE_VISUAL_WORKFLOW,
    )
    mismatch = receipt_mismatch(reply, durable_request)
    if mismatch is not None:
        return _not_submitted(mismatch)
    logger.info("render_scene_durable_submitted dispatch=%s run=%s deadline_at=%s", dispatch_id, run_id, deadline_at.isoformat())
    return _skill_result_output(
        skill_name=RENDER_SCENE_SKILL,
        result={
            **base,
            "reason": "durable_run_pending",
            "settlement": {
                "state": "pending",
                "durable_run_id": run_id,
                "workflow": REVERIE_VISUAL_WORKFLOW,
                "submitted_at": submitted_at.isoformat(),
                "deadline_at": deadline_at.isoformat(),
            },
        },
        status="ok",
    )


@verb("skills.perception.ask_camera.v1")
class AskCameraVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Ask a real question about what the camera currently sees -- the
    on-demand "look() as a verb" primitive from
    docs/superpowers/specs/2026-08-12-perception-frontier-design.md,
    completing what LookAtCameraVerb's own docstring names as separate,
    larger work: a direct vision-host RPC (bypassing orion-vision-window/
    orion-vision-council entirely) with a real, caller-supplied question,
    not a read of the passive pipeline's last projection.

    Posts task_type=vqa to orion-vision-host's /v1/vision/task with
    request.use_latest_frame=true (see runner.py::_resolve_latest_frame_path)
    -- resolves to the office camera's (cam0, orion-vision-retina-office) most
    recent frame, not a capture freshly triggered by this call (the retina
    captures continuously at 2 frames/s regardless of any consumer; for a
    slow-moving room this is the practical equivalent of "look now" without
    inventing a second capture path).

    A weak/empty answer is a real, honest outcome, not a failure -- the
    currently-loaded VLM (BLIP-base, a captioner, not an instruction-tuned
    VQA model) genuinely cannot answer every question well. Surfaced as
    ok=True with status="no_answer" and the sanitizer's own rejection
    reason carried through in `warnings`, not as an error -- the call
    itself succeeded, the model just didn't produce a usable answer.
    """

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        question = str(skill_args.get("question") or "").strip()
        if not question:
            result = {"available": False, "status": "missing_question", "question": None}
            return _skill_result_output(
                skill_name="skills.perception.ask_camera.v1",
                result=result,
                ok=False,
                status="missing_question",
                error={"message": "skill_args.question is required"},
            ), []

        base_url = str(settings.vision_host_service_url).rstrip("/")
        body = {"task_type": "vqa", "request": {"use_latest_frame": True, "question": question}}
        try:
            raw = await asyncio.to_thread(
                _http_json_post,
                f"{base_url}/v1/vision/task",
                body=body,
                timeout_sec=float(settings.vision_host_http_timeout_sec),
            )
        except Exception as exc:
            result = {"available": False, "status": "unavailable", "question": question, "reason": str(exc)}
            return _skill_result_output(
                skill_name="skills.perception.ask_camera.v1",
                result=result,
                ok=False,
                status="unavailable",
                error={"message": str(exc)},
            ), []

        if not raw.get("ok"):
            error_msg = raw.get("error") or "vision_task_failed"
            status = str((raw.get("meta") or {}).get("error_code") or "error")
            result = {"available": False, "status": status, "question": question, "reason": str(error_msg)}
            return _skill_result_output(
                skill_name="skills.perception.ask_camera.v1",
                result=result,
                ok=False,
                status=status,
                error={"message": str(error_msg)},
            ), []

        artifacts = raw.get("artifacts") or {}
        vqa = artifacts.get("vqa") or {}
        answer = vqa.get("answer") or ""
        result = {
            "available": True,
            "status": "ok" if answer else "no_answer",
            "question": vqa.get("question") or question,
            "answer": answer,
            "confidence": vqa.get("confidence"),
            "model_id": artifacts.get("model_id"),
            "warnings": raw.get("warnings") or [],
        }
        return _skill_result_output(skill_name="skills.perception.ask_camera.v1", result=result), []


@verb("skills.mesh.tailscale_mesh_status.v1")
class TailscaleMeshStatusVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        active_probe = bool(skill_args.get("active_probe", False))
        timeout_sec = float(settings.skills_mesh_ops_timeout_sec or settings.skills_command_timeout_sec)
        resolved_binary, candidates_tried = _resolve_tailscale_binary()
        if not resolved_binary:
            result = {
                "available": False,
                "reason": "tailscale_not_installed",
                "unsupported": True,
                "nodes": [],
                "executor_node": settings.node_name,
                "tailscale_path_configured": str(settings.tailscale_path or ""),
                "tailscale_candidates_tried": candidates_tried,
            }
            return _skill_result_output(skill_name="skills.mesh.tailscale_mesh_status.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
        runner = SafeCommandRunner(allowed_commands={resolved_binary}, timeout_sec=timeout_sec)
        try:
            proc = await asyncio.to_thread(runner.run, [resolved_binary, "status", "--json"])
        except FileNotFoundError:
            result = {
                "available": False,
                "reason": "tailscale_not_installed",
                "unsupported": True,
                "nodes": [],
                "executor_node": settings.node_name,
                "tailscale_path_configured": str(settings.tailscale_path or ""),
                "tailscale_candidates_tried": candidates_tried,
            }
            return _skill_result_output(skill_name="skills.mesh.tailscale_mesh_status.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []
        except Exception as exc:
            result = {"available": False, "reason": str(exc), "nodes": []}
            return _skill_result_output(skill_name="skills.mesh.tailscale_mesh_status.v1", result=result, ok=False, status="fail", error={"message": str(exc)}), []
        if proc.returncode != 0:
            result = {"available": False, "reason": (proc.stderr or proc.stdout or "tailscale_status_failed").strip(), "nodes": []}
            return _skill_result_output(skill_name="skills.mesh.tailscale_mesh_status.v1", result=result, ok=False, status="fail", error={"message": result["reason"]}), []
        raw = json.loads(proc.stdout or "{}")
        probe_results: Dict[str, Any] = {}
        if active_probe:
            for node_name in _derive_active_nodes(_parse_tailscale_status_json(raw)):
                try:
                    ping_proc = await asyncio.to_thread(runner.run, [resolved_binary, "ping", "--timeout", "2s", "--c", "1", node_name])
                    probe_results[node_name] = {"ok": ping_proc.returncode == 0, "summary": (ping_proc.stdout or ping_proc.stderr).strip()[:220]}
                except Exception as exc:
                    probe_results[node_name] = {"ok": False, "summary": str(exc)}
        result = _parse_tailscale_status_json(raw, probe_results=probe_results)
        result["probe_enabled"] = active_probe
        result["executor_node"] = settings.node_name
        result["tailscale_binary"] = resolved_binary
        return _skill_result_output(skill_name="skills.mesh.tailscale_mesh_status.v1", result=result), []


@verb("skills.storage.disk_health_snapshot.v1")
class DiskHealthSnapshotVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    """Disk health from the host's snapshot file, normalized here.

    The host runs smartctl/nvme on a timer (scripts/ops/orion_disk_health_snapshot.py,
    deploy/systemd/orion-disk-health-snapshot.timer) and writes <dir>/<node>.json. This container reads
    it through a read-only bind, so it needs no privileged mode (safe-sandbox spec D4, 2026-12-03).
    A missing snapshot answers available=False; an old one marks every device "snapshot_stale".
    """

    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        node_name = str(skill_args.get("node_name") or settings.node_name)
        wanted = None
        if isinstance(skill_args.get("devices"), list) and skill_args.get("devices"):
            wanted = {str(d).strip() for d in skill_args["devices"] if str(d).strip()}
        folder = Path(settings.disk_health_snapshot_dir)
        # This process only has the snapshots on this host. Asking for another node must not
        # come back as "the disk is missing" when the timer was never installed there.
        if node_name != settings.node_name and not (folder / f"{node_name}.json").is_file():
            result = {
                "node_name": node_name, "available": False,
                "reason": "disk_health_not_collected_on_this_node",
                "executor_node": settings.node_name,
                "other_snapshots": other_snapshot_names(folder, node_name),
                "snapshot_path": str(folder / f"{node_name}.json"),
                "devices": [], "summary": {"healthy": 0, "warning": 0, "failed": 0, "unsupported": 0},
            }
        else:
            result = read_disk_health_snapshot(
                folder,
                node_name=node_name,
                max_age_sec=float(settings.disk_health_snapshot_max_age_sec),
                wanted=wanted,
            )
            result["executor_node"] = settings.node_name
        if result.get("available") is False:
            return _skill_result_output(skill_name="skills.storage.disk_health_snapshot.v1", result=result, ok=False,
                                        status="unavailable", error={"message": result["reason"]}), []
        return _skill_result_output(skill_name="skills.storage.disk_health_snapshot.v1", result=result), []


@verb("skills.repo.github_recent_prs.v1")
class GithubRecentPullRequestsVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        owner = str(skill_args.get("owner") or settings.github_owner or "").strip()
        repo = str(skill_args.get("repo") or settings.github_repo or "").strip()
        lookback_days = int(skill_args.get("lookback_days") or settings.mesh_default_lookback_days or 7)
        if not owner or not repo:
            result = {"available": False, "reason": "github_repo_not_configured", "items": [], "lookback_days": lookback_days}
            return _skill_result_output(skill_name="skills.repo.github_recent_prs.v1", result=result, ok=False, status="unavailable", error={"message": result["reason"]}), []

        now_utc = datetime.now(timezone.utc)
        window_start = _parse_skill_utc(skill_args.get("window_start_utc"))
        window_end = _parse_skill_utc(skill_args.get("window_end_utc"))
        window_mode = "window" if window_start is not None else "rolling"
        if window_start is None:
            window_start = now_utc - timedelta(days=lookback_days)
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "orion-cortex-exec"}
        if settings.github_token:
            headers["Authorization"] = f"Bearer {settings.github_token}"
        base = str(settings.github_api_url or "https://api.github.com").rstrip("/")
        pulls_base = (
            f"{base}/repos/{quote(owner)}/{quote(repo)}/pulls"
            f"?state=closed&sort=updated&direction=desc&per_page={GITHUB_PULLS_PER_PAGE}"
        )
        # Paginate newest-updated first until a page's oldest updated_at is before
        # the window start: a PR merged in the window has updated_at >= merged_at
        # >= window start, so nothing older can qualify. The old single-page fetch
        # silently dropped merges past the 100th most-recently-updated closed PR.
        pull_rows: List[Dict[str, Any]] = []
        pages_fetched = 0
        page_cap_hit = False
        try:
            for page in range(1, GITHUB_PULLS_MAX_PAGES + 1):
                request = Request(f"{pulls_base}&page={page}", headers=headers)
                with urlopen(request, timeout=float(settings.skills_mesh_ops_timeout_sec)) as response:  # noqa: S310
                    page_json = json.loads(response.read().decode("utf-8"))
                pages_fetched += 1
                rows = [row for row in page_json if isinstance(row, dict)] if isinstance(page_json, list) else []
                pull_rows.extend(rows)
                if len(rows) < GITHUB_PULLS_PER_PAGE:
                    break
                oldest_updated = _parse_skill_utc(rows[-1].get("updated_at"))
                if oldest_updated is not None and oldest_updated < window_start:
                    break
            else:
                page_cap_hit = True
        except Exception as exc:
            result = {"available": False, "reason": str(exc), "items": [], "lookback_days": lookback_days}
            return _skill_result_output(skill_name="skills.repo.github_recent_prs.v1", result=result, ok=False, status="unavailable", error={"message": str(exc)}), []
        items: List[Dict[str, Any]] = []
        seen_numbers: set = set()
        for pr in pull_rows:
            merged_at = pr.get("merged_at")
            if not merged_at:
                continue
            # A PR updated between page reads can shift pages and appear twice.
            if pr.get("number") in seen_numbers:
                continue
            merged_dt = datetime.fromisoformat(str(merged_at).replace("Z", "+00:00"))
            if merged_dt < window_start:
                continue
            if window_end is not None and merged_dt > window_end:
                continue
            seen_numbers.add(pr.get("number"))
            touched_paths: List[str] = []
            changed_files_count = int(pr.get("changed_files") or 0)
            files_url = pr.get("url")
            if isinstance(files_url, str) and files_url:
                try:
                    file_request = Request(f"{files_url}/files?per_page=100", headers=headers)
                    with urlopen(file_request, timeout=float(settings.skills_mesh_ops_timeout_sec)) as file_response:  # noqa: S310
                        files_payload = json.loads(file_response.read().decode("utf-8"))
                    if isinstance(files_payload, list):
                        touched_paths = [str(item.get("filename")) for item in files_payload if isinstance(item, dict) and item.get("filename")]
                        changed_files_count = max(changed_files_count, len(touched_paths))
                except Exception:
                    touched_paths = []
            item = {
                "number": pr.get("number"),
                "title": pr.get("title"),
                "author": (pr.get("user") or {}).get("login") if isinstance(pr.get("user"), dict) else None,
                "state": pr.get("state"),
                "merged_at": merged_at,
                "created_at": pr.get("created_at"),
                "updated_at": pr.get("updated_at"),
                "labels": [label.get("name") for label in (pr.get("labels") or []) if isinstance(label, dict) and label.get("name")],
                "base_ref": (pr.get("base") or {}).get("ref") if isinstance(pr.get("base"), dict) else None,
                "head_ref": (pr.get("head") or {}).get("ref") if isinstance(pr.get("head"), dict) else None,
                "url": pr.get("html_url"),
                "changed_files_count": changed_files_count,
                "touched_paths": touched_paths,
                "inferred_services": _infer_services_from_paths(touched_paths),
                "body": _truncate_pr_body(pr.get("body")),
            }
            if len(str(pr.get("body") or "").strip()) > PR_BODY_MAX_CHARS:
                item["body_truncated"] = True
            items.append(item)
        result = {
            "available": True,
            "repo": f"{owner}/{repo}",
            "lookback_days": lookback_days,
            "window_mode": window_mode,
            "window_start_utc": window_start.isoformat(),
            "window_end_utc": (window_end or now_utc).isoformat(),
            "pages_fetched": pages_fetched,
            "page_cap_hit": page_cap_hit,
            "merged_pr_count": len(items),
            "items": items,
            "grouped_summary": _summarize_prs_by_service(items),
            "observed_at_utc": _utc_now_iso(),
        }
        return _skill_result_output(skill_name="skills.repo.github_recent_prs.v1", result=result), []


@verb("skills.runtime.docker_prune_stopped_containers.v1")
class DockerPruneStoppedContainersVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        run_mode, mode_resolution = _resolve_docker_prune_run_mode(skill_args)
        logger.info(
            "docker_prune_run_mode_inputs corr=%s run_mode=%s source=%s skill_arg_keys=%s nl_head=%r",
            ctx.meta.get("correlation_id"),
            run_mode,
            mode_resolution.get("source"),
            mode_resolution.get("skill_arg_keys"),
            (_docker_prune_user_request_text(skill_args) or "")[:220],
        )
        dry_run_compat = run_mode == "preview"
        until = str(skill_args.get("until") or settings.docker_prune_default_until or "").strip()
        keep_labels = [str(item).strip() for item in str(settings.docker_protected_labels or "").split(",") if str(item).strip()]
        if isinstance(skill_args.get("keep_labels"), list):
            keep_labels = [str(item).strip() for item in skill_args.get("keep_labels") if str(item).strip()]
        filters_applied: Dict[str, Any] = {"status": "exited", "until": until or None, "keep_labels": list(keep_labels)}
        cutoff = _parse_docker_until_cutoff(until) if until else None
        runner = SafeCommandRunner(allowed_commands={"docker"}, timeout_sec=float(settings.skills_mesh_ops_timeout_sec))
        try:
            ps_cmd = ["docker", "ps", "-a", "--filter", "status=exited", "--format", "{{json .}}"]
            proc = await asyncio.to_thread(runner.run, ps_cmd)
        except FileNotFoundError as exc:
            result = {
                "node_name": settings.node_name,
                "run_mode": run_mode,
                "mode_resolution": mode_resolution,
                "dry_run": dry_run_compat,
                "mutated": False,
                "user_facing_summary": f"{run_mode.upper()}: Docker CLI is missing or not on PATH; no inspection or changes were attempted.",
                "filters_applied": filters_applied,
                "status": "unavailable",
                "reason": "docker_cli_missing_or_not_on_path",
                "detail": str(exc),
                "docker_host": os.environ.get("DOCKER_HOST", ""),
                "docker_sock_path": str(settings.docker_sock_path or ""),
                "observed_at_utc": _utc_now_iso(),
            }
            return _skill_result_output(
                skill_name="skills.runtime.docker_prune_stopped_containers.v1",
                result=result,
                ok=False,
                status="unavailable",
                error={"message": "docker_cli_missing_or_not_on_path", "detail": str(exc)},
            ), []
        except Exception as exc:
            result = {
                "node_name": settings.node_name,
                "run_mode": run_mode,
                "mode_resolution": mode_resolution,
                "dry_run": dry_run_compat,
                "mutated": False,
                "user_facing_summary": f"{run_mode.upper()}: Docker listing failed ({exc!s}); no changes made.",
                "filters_applied": filters_applied,
                "status": "unavailable",
                "reason": str(exc),
                "observed_at_utc": _utc_now_iso(),
            }
            return _skill_result_output(skill_name="skills.runtime.docker_prune_stopped_containers.v1", result=result, ok=False, status="unavailable", error={"message": str(exc)}), []

        ps_out = (proc.stdout or "") if proc.returncode == 0 else ""
        containers = _parse_docker_ps_lines(ps_out)
        exited_listed = len(containers)
        id_strings = [str(c.get("id") or "").strip() for c in containers if str(c.get("id") or "").strip()]
        inspect_map = _docker_inspect_labels_and_size(runner, id_strings) if id_strings else {}
        if id_strings and not inspect_map and keep_labels:
            ufs = (
                f"{run_mode.upper()}: `docker container inspect` returned no usable data while label protections "
                f"are configured ({keep_labels!r}); refusing to guess prune eligibility."
            )
            result = {
                "node_name": settings.node_name,
                "run_mode": run_mode,
                "mode_resolution": mode_resolution,
                "dry_run": dry_run_compat,
                "mutated": False,
                "user_facing_summary": ufs,
                "filters_applied": filters_applied,
                "exited_listed_count": exited_listed,
                "status": "unavailable",
                "reason": "docker_inspect_failed_with_label_policy",
                "observed_at_utc": _utc_now_iso(),
            }
            return _skill_result_output(
                skill_name="skills.runtime.docker_prune_stopped_containers.v1",
                result=result,
                ok=False,
                status="unavailable",
                error={"message": "docker_inspect_failed_with_label_policy"},
            ), []

        prunable: List[Dict[str, Any]] = []
        protected_skips: List[Dict[str, Any]] = []
        for c in containers:
            raw_id = str(c.get("id") or "").strip()
            if not raw_id:
                continue
            full_key = _resolve_container_state_key(inspect_map, raw_id)
            meta = inspect_map.get(full_key or "", {"created": "", "size_root_fs": 0, "labels": {}})
            if cutoff is not None and not _docker_created_before(str(meta.get("created") or ""), cutoff):
                continue
            lbls = meta.get("labels") if isinstance(meta.get("labels"), dict) else {}
            skip_reason = _docker_label_protection_reason(lbls, keep_labels)
            name = str(c.get("name") or "")
            if name.startswith("/"):
                name = name[1:]
            image = str(c.get("image") or "")
            short_id = raw_id[:12]
            full_id = full_key or raw_id
            est = int(meta.get("size_root_fs") or 0)
            row = {"id": short_id, "full_id": full_id, "name": name, "image": image, "estimated_reclaim_bytes": est}
            if skip_reason:
                protected_skips.append({**row, "skip_reason": skip_reason})
            else:
                prunable.append(row)

        matched_after_filters = len(prunable) + len(protected_skips)
        estimated_reclaim = sum(int(p.get("estimated_reclaim_bytes") or 0) for p in prunable)
        matching_for_response = [
            {"id": p["id"], "name": p["name"], "image": p["image"], "estimated_reclaim_bytes": p["estimated_reclaim_bytes"]} for p in prunable
        ]

        if run_mode == "preview":
            ufs = (
                f"PREVIEW (no changes made): listed {exited_listed} exited container(s); "
                f"{len(prunable)} match removal filters and would be pruned; "
                f"{len(protected_skips)} skipped as protected by labels; "
                f"estimated reclaim ~{estimated_reclaim} bytes (SizeRootFs sum)."
            )
            result = {
                "node_name": settings.node_name,
                "run_mode": "preview",
                "mode_resolution": mode_resolution,
                "dry_run": True,
                "mutated": False,
                "user_facing_summary": ufs,
                "filters_applied": filters_applied,
                "exited_listed_count": exited_listed,
                "matched_container_count": matched_after_filters,
                "would_prune_count": len(prunable),
                "would_prune": matching_for_response,
                "protected_skips": protected_skips,
                "estimated_reclaim_bytes": estimated_reclaim,
                "pruned_container_count": 0,
                "reclaimed_bytes": 0,
                "command": "docker ps -a --filter status=exited + docker container inspect (preview only; no prune/rm)",
                "stdout_stderr_summary": (proc.stderr or "").strip()[:200] if proc.returncode != 0 else "preview_ok",
                "status": "preview" if proc.returncode == 0 else "failed",
                "observed_at_utc": _utc_now_iso(),
            }
            return _skill_result_output(
                skill_name="skills.runtime.docker_prune_stopped_containers.v1",
                result=result,
                ok=proc.returncode == 0,
                status="success" if proc.returncode == 0 else "fail",
                error=None if proc.returncode == 0 else {"message": "docker_ps_list_failed"},
            ), []

        if not settings.skills_allow_mutating_runtime_housekeeping:
            ufs = (
                "EXECUTE was requested, but runtime housekeeping mutations are disabled "
                "(SKILLS_ALLOW_MUTATING_RUNTIME_HOUSEKEEPING=false). No containers were removed. "
                "Use preview mode to list candidates, or enable the policy flag on this executor."
            )
            result = {
                "node_name": settings.node_name,
                "run_mode": "execute",
                "mode_resolution": mode_resolution,
                "dry_run": False,
                "mutated": False,
                "user_facing_summary": ufs,
                "policy_blocked": True,
                "policy_detail": "SKILLS_ALLOW_MUTATING_RUNTIME_HOUSEKEEPING is false",
                "filters_applied": filters_applied,
                "exited_listed_count": exited_listed,
                "matched_container_count": matched_after_filters,
                "would_prune_count": len(prunable),
                "would_prune": matching_for_response,
                "protected_skips": protected_skips,
                "estimated_reclaim_bytes": estimated_reclaim,
                "pruned_container_count": 0,
                "reclaimed_bytes": 0,
                "command": "policy_block: execute not permitted",
                "stdout_stderr_summary": "policy_blocked_execute_opt_in_required",
                "status": "blocked",
                "observed_at_utc": _utc_now_iso(),
            }
            return _skill_result_output(
                skill_name="skills.runtime.docker_prune_stopped_containers.v1",
                result=result,
                ok=False,
                status="blocked",
                error={"message": "execute_mode_blocked_by_policy", "detail": ufs},
            ), []

        pruned_count = 0
        rm_summaries: List[str] = []
        ok_exec = True
        chunk_rm = 30
        for i in range(0, len(prunable), chunk_rm):
            chunk = prunable[i : i + chunk_rm]
            ids = [str(c.get("full_id")) for c in chunk if c.get("full_id")]
            if not ids:
                continue
            rm_proc = await asyncio.to_thread(runner.run, ["docker", "rm", "-f", *ids])
            blob = ((rm_proc.stdout or "") + "\n" + (rm_proc.stderr or "")).strip()
            if blob:
                rm_summaries.append(blob[:400])
            if rm_proc.returncode != 0:
                ok_exec = False
            pruned_count += len([ln for ln in (rm_proc.stdout or "").splitlines() if ln.strip()])

        reclaimed_estimate = estimated_reclaim if ok_exec else None
        ufs = (
            f"EXECUTE: removed {pruned_count} stopped container(s) "
            f"(filters: exited + until={until or 'none'} + label protections applied); "
            f"~{estimated_reclaim} bytes estimated from SizeRootFs before removal; "
            f"{len(protected_skips)} were skipped as protected."
        )
        result = {
            "node_name": settings.node_name,
            "run_mode": "execute",
            "mode_resolution": mode_resolution,
            "dry_run": False,
            "mutated": bool(pruned_count),
            "user_facing_summary": ufs,
            "filters_applied": filters_applied,
            "exited_listed_count": exited_listed,
            "matched_container_count": matched_after_filters,
            "would_prune_count": len(prunable),
            "protected_skips": protected_skips,
            "pruned_container_count": pruned_count,
            "reclaimed_bytes": reclaimed_estimate,
            "estimated_reclaim_bytes": estimated_reclaim,
            "command": "docker rm -f <matched_stopped_ids_respecting_until_and_keep_labels>",
            "stdout_stderr_summary": "; ".join(rm_summaries)[:500] if rm_summaries else ("ok" if ok_exec else "partial_or_failed"),
            "status": "success" if ok_exec else "failed",
            "observed_at_utc": _utc_now_iso(),
        }
        return _skill_result_output(
            skill_name="skills.runtime.docker_prune_stopped_containers.v1",
            result=result,
            ok=ok_exec,
            status="success" if ok_exec else "fail",
            error=None if ok_exec else {"message": "docker_rm_failed", "detail": "; ".join(rm_summaries)[:400]},
        ), []


def _mesh_service_scripts_child_env() -> dict[str, str]:
    """Child env for mesh-utilities scripts invoked from cortex-exec skills.

    Appends ``orion-hub`` to ``EXCLUDE_SERVICES_ADD`` so shared helper scripts
    stay unchanged while the skills runner skips Hub bring-up and env refresh.
    """
    out = os.environ.copy()
    parts = (out.get("EXCLUDE_SERVICES_ADD") or "").split()
    if "orion-hub" not in parts:
        parts.append("orion-hub")
    out["EXCLUDE_SERVICES_ADD"] = " ".join(parts)
    return out


def _allowlisted_mesh_service_script_paths() -> set[Path]:
    root = orch_paths.REPO_ROOT.resolve()
    return {
        (root / "mesh-utilities" / "common" / "up_all_services.sh").resolve(),
        (root / "mesh-utilities" / "common" / "refresh_service_envs.sh").resolve(),
    }


async def _run_mesh_util_shell_skill(
    *,
    ctx: VerbContext,
    skill_name: str,
    script_relpath: str,
) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
    _ = ctx  # reserved for correlation / tracing
    observed = _utc_now_iso()
    if not settings.skills_allow_mesh_service_scripts:
        result = {
            "node_name": settings.node_name,
            "skill": skill_name,
            "script": script_relpath,
            "observed_at_utc": observed,
            "status": "blocked",
            "policy_blocked": True,
            "user_facing_summary": (
                "Mesh service scripts are disabled (SKILLS_ALLOW_MESH_SERVICE_SCRIPTS=false). "
                "Set SKILLS_ALLOW_MESH_SERVICE_SCRIPTS=true on cortex-exec to run this action."
            ),
        }
        return _skill_result_output(
            skill_name=skill_name,
            result=result,
            ok=False,
            status="blocked",
            error={"message": "mesh_script_disabled_by_policy"},
        ), []

    repo_root = orch_paths.REPO_ROOT.resolve()
    script_path = (repo_root / script_relpath).resolve()
    allowed = _allowlisted_mesh_service_script_paths()
    if script_path not in allowed:
        result = {
            "node_name": settings.node_name,
            "skill": skill_name,
            "script": script_relpath,
            "resolved_path": str(script_path),
            "observed_at_utc": observed,
            "status": "error",
            "user_facing_summary": "Script path is not allow-listed for this skill.",
        }
        return _skill_result_output(
            skill_name=skill_name,
            result=result,
            ok=False,
            status="fail",
            error={"message": "mesh_script_not_allowlisted", "path": str(script_path)},
        ), []

    if not script_path.is_file():
        result = {
            "node_name": settings.node_name,
            "skill": skill_name,
            "script": script_relpath,
            "resolved_path": str(script_path),
            "observed_at_utc": observed,
            "status": "missing",
            "user_facing_summary": (
                f"Script not found at {script_path}. "
                "Set ORION_REPO_ROOT if the Orion repo is mounted elsewhere."
            ),
        }
        return _skill_result_output(
            skill_name=skill_name,
            result=result,
            ok=False,
            status="unavailable",
            error={"message": "mesh_script_missing", "path": str(script_path)},
        ), []

    bash_bin = shutil.which("bash") or "/bin/bash"
    bash_path = Path(bash_bin)
    if not bash_path.is_file() or not os.access(bash_path, os.X_OK):
        result = {
            "node_name": settings.node_name,
            "skill": skill_name,
            "observed_at_utc": observed,
            "status": "unavailable",
            "user_facing_summary": "bash executable not found; cannot run mesh utility script.",
        }
        return _skill_result_output(
            skill_name=skill_name,
            result=result,
            ok=False,
            status="unavailable",
            error={"message": "bash_missing", "detail": bash_bin},
        ), []

    timeout_sec = float(settings.skills_mesh_service_script_timeout_sec or 900)
    runner = SafeCommandRunner(allowed_commands={"bash"}, timeout_sec=timeout_sec)

    def _invoke() -> subprocess.CompletedProcess[str]:
        return runner.run(
            [bash_bin, str(script_path)],
            cwd=str(repo_root),
            env=_mesh_service_scripts_child_env(),
        )

    try:
        proc = await asyncio.to_thread(_invoke)
    except Exception as exc:
        result = {
            "node_name": settings.node_name,
            "skill": skill_name,
            "script": script_relpath,
            "observed_at_utc": _utc_now_iso(),
            "status": "unavailable",
            "user_facing_summary": f"Failed to invoke mesh script: {exc!s}",
        }
        return _skill_result_output(
            skill_name=skill_name,
            result=result,
            ok=False,
            status="unavailable",
            error={"message": "mesh_script_invoke_error", "detail": str(exc)},
        ), []

    ok = proc.returncode == 0
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    max_len = 16000
    if len(out) > max_len:
        out = out[: max_len - 40] + "\n...(stdout/stderr truncated)..."

    summary = (
        f"Finished mesh script ({script_relpath}) with exit {proc.returncode}. "
        f"{'OK' if ok else 'Failed — see output tail.'}"
    )
    result = {
        "node_name": settings.node_name,
        "skill": skill_name,
        "script": script_relpath,
        "repo_root": str(repo_root),
        "cwd": str(repo_root),
        "command": f"bash {script_path}",
        "exit_code": proc.returncode,
        "user_facing_summary": summary,
        "stdout_stderr_tail": out,
        "observed_at_utc": _utc_now_iso(),
        "status": "success" if ok else "failed",
    }
    return _skill_result_output(
        skill_name=skill_name,
        result=result,
        ok=ok,
        status="success" if ok else "fail",
        error=None if ok else {"message": "mesh_script_nonzero_exit", "exit_code": proc.returncode},
    ), []


@verb("skills.mesh.up_all_services.v1")
class MeshUpAllServicesVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        _ = payload
        return await _run_mesh_util_shell_skill(
            ctx=ctx,
            skill_name="skills.mesh.up_all_services.v1",
            script_relpath="mesh-utilities/common/up_all_services.sh",
        )


@verb("skills.mesh.refresh_service_envs.v1")
class MeshRefreshServiceEnvsVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        _ = payload
        return await _run_mesh_util_shell_skill(
            ctx=ctx,
            skill_name="skills.mesh.refresh_service_envs.v1",
            script_relpath="mesh-utilities/common/refresh_service_envs.sh",
        )


_SAFE_COMPOSE_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Bigger blast radius than the two fixed mesh-utilities scripts (arbitrary per-service build/up, no per-caller
# auth on the Hub debug route -- review finding 2026-08-12). Belt-and-suspenders denylist for services whose own
# build/restart could take down the very thing serving this request or its immediate neighbors; everything else
# stays reachable through SKILLS_ALLOW_DOCKER_COMPOSE_BRINGUP.
_DOCKER_COMPOSE_BRINGUP_DENYLIST = frozenset({"orion-cortex-exec", "orion-hub"})

# Secret-shaped substrings to scrub from build/up stdout/stderr before it leaves this process. Best-effort, not a
# substitute for not leaking secrets into build output in the first place -- matches the existing no-redaction
# convention for other shell-out skills in this file, but this skill's "any services/<name>, unauthenticated Hub
# route" combination raises the stakes enough to warrant it (review finding 2026-08-12).
_SECRET_LIKE_RE = re.compile(
    r"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|Bearer\s+[A-Za-z0-9._-]{10,}|AKIA[0-9A-Z]{12,})"
)


def _redact_secrets(text: str) -> str:
    return _SECRET_LIKE_RE.sub("[REDACTED]", text or "")


# Delay before the confirming re-poll described above. Module-level (not a settings field) so tests can
# monkeypatch it to ~0 without changing the health-poll-window semantics operators actually configure.
_HEALTH_POLL_CONFIRM_DELAY_SEC = 3.0


def _discover_compose_services(repo_root: Path) -> Dict[str, Path]:
    """Map bare service dirname -> its docker-compose.yml, discovered live under REPO_ROOT/services.

    Mirrors ``orion.self_inventory``'s discovery style: walk the real directory tree each
    call instead of hand-maintaining a static list, so this never drifts from what's actually on disk.
    """
    out: Dict[str, Path] = {}
    services_dir = repo_root / "services"
    if not services_dir.is_dir():
        return out
    for entry in sorted(p for p in services_dir.iterdir() if p.is_dir()):
        compose = entry / "docker-compose.yml"
        if compose.is_file():
            out[entry.name] = compose
    return out


def _resolve_container_state_key(states: Dict[str, Dict[str, Any]], raw_id: str) -> str | None:
    """Match a container id against a dict keyed by the full 64-char ``Id`` ``docker container
    inspect`` always returns, regardless of what id form the caller has on hand.

    `docker compose ps --format json` (and plain `docker ps`) report a 12-char short id; `docker
    container inspect` always returns the full id. Docker guarantees the short id is a prefix of the
    full one, so prefix matching bridges the two forms. Shared by both consumers of an inspect-result
    dict in this module (skills.runtime.docker_prune_stopped_containers.v1's prunable-container scan,
    and skills.docker.compose_service_bringup.v1's health poll) instead of each reimplementing its own
    reconciliation -- a first attempt at fixing the poll-loop side of this (2026-08-12) instead wrote a
    second, independent write-time dual-keying scheme, catching the same bug two structurally different
    ways in one file; consolidated onto this single read-time lookup used by both call sites.
    """
    if not raw_id:
        return None
    if raw_id in states:
        return raw_id
    return next(
        (k for k in states if k.startswith(raw_id) or (len(raw_id) >= 12 and k.startswith(raw_id[:12]))),
        None,
    )


def _docker_inspect_container_states(runner: SafeCommandRunner, container_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Map full container id -> {status, health_status, has_healthcheck}.

    Keyed only by the full 64-char ``Id`` docker inspect returns -- callers with a short id (e.g. from
    `docker compose ps`) must resolve it first via `_resolve_container_state_key`.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not container_ids:
        return out
    proc = runner.run(["docker", "container", "inspect", *container_ids])
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return out
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return out
    if not isinstance(payload, list):
        return out
    for item in payload:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("Id") or "")
        if not cid:
            continue
        state = item.get("State") if isinstance(item.get("State"), dict) else {}
        cfg = item.get("Config") if isinstance(item.get("Config"), dict) else {}
        health = state.get("Health") if isinstance(state.get("Health"), dict) else None
        out[cid] = {
            "status": str(state.get("Status") or "unknown"),
            "health_status": str(health.get("Status")) if health else None,
            "has_healthcheck": bool(cfg.get("Healthcheck")),
        }
    return out


def _compose_ps_container_ids(text: str) -> List[Dict[str, Any]]:
    """Parse ``docker compose ... ps --format json`` output (array or line-delimited JSON)."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            rows = [item for item in parsed if isinstance(item, dict)]
        elif isinstance(parsed, dict):
            rows = [parsed]
    except json.JSONDecodeError:
        for raw_line in stripped.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    out: List[Dict[str, Any]] = []
    for row in rows:
        cid = str(row.get("ID") or row.get("Id") or "").strip()
        if not cid:
            continue
        out.append({"id": cid, "name": str(row.get("Name") or row.get("Names") or cid)})
    return out


async def _run_docker_compose_service_bringup(
    *,
    ctx: VerbContext,
    service_raw: Any,
) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
    _ = ctx
    skill_name = "skills.docker.compose_service_bringup.v1"
    observed = _utc_now_iso()

    if not settings.skills_allow_docker_compose_bringup:
        result = {
            "service": service_raw,
            "observed_at_utc": observed,
            "status": "blocked",
            "policy_blocked": True,
            "user_facing_summary": (
                "Container bring-up is disabled (SKILLS_ALLOW_DOCKER_COMPOSE_BRINGUP=false). "
                "Set SKILLS_ALLOW_DOCKER_COMPOSE_BRINGUP=true on cortex-exec to run this action."
            ),
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="blocked", error={"message": "docker_compose_bringup_disabled_by_policy"}), []

    service = str(service_raw or "").strip()
    repo_root = orch_paths.REPO_ROOT.resolve()
    services_dir = repo_root / "services"
    diagnostics = {
        "repo_root": str(repo_root),
        "repo_root_exists": repo_root.is_dir(),
        "services_dir_exists": services_dir.is_dir(),
    }

    if not service or not _SAFE_COMPOSE_SERVICE_NAME_RE.match(service) or "/" in service or ".." in service:
        result = {
            "service": service_raw,
            "observed_at_utc": observed,
            "status": "not_found",
            "diagnostics": {**diagnostics, "compose_file_exists": False},
            "user_facing_summary": f"Invalid or missing service name: {service_raw!r}.",
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="fail", error={"message": "invalid_service_name", "service": str(service_raw)}), []

    if service in _DOCKER_COMPOSE_BRINGUP_DENYLIST:
        result = {
            "service": service,
            "observed_at_utc": observed,
            "status": "blocked",
            "policy_blocked": True,
            "diagnostics": diagnostics,
            "user_facing_summary": (
                f"{service} is on the container bring-up denylist (self/adjacent-service protection) -- "
                "rebuilding it from inside its own request path is not allowed via this skill."
            ),
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="blocked", error={"message": "service_denylisted", "service": service}), []

    discovered = _discover_compose_services(repo_root)
    compose_path = discovered.get(service)
    diagnostics["compose_file_exists"] = compose_path is not None
    if compose_path is None:
        result = {
            "service": service,
            "observed_at_utc": observed,
            "status": "not_found",
            "diagnostics": diagnostics,
            "available_services": sorted(discovered.keys()),
            "user_facing_summary": (
                f"No services/{service}/docker-compose.yml found under {repo_root}. "
                "If this looks wrong, the read-only repo mount may not be live -- check ORION_HOST_REPO_ROOT."
            ),
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="fail", error={"message": "service_not_found", "service": service}), []

    compose_relpath = f"services/{service}/docker-compose.yml"
    env_file_args: List[str] = []
    root_env = repo_root / ".env"
    if root_env.is_file():
        env_file_args += ["--env-file", ".env"]
    service_env_relpath = f"services/{service}/.env"
    if (repo_root / service_env_relpath).is_file():
        env_file_args += ["--env-file", service_env_relpath]
    diagnostics["env_files_used"] = env_file_args[1::2]

    timeout_sec = float(settings.skills_docker_compose_bringup_timeout_sec or 900)
    runner = SafeCommandRunner(allowed_commands={"docker"}, timeout_sec=timeout_sec)
    base_cmd = ["docker", "compose", *env_file_args, "-f", compose_relpath]
    max_len = 16000

    def _truncate(text: str) -> str:
        t = _redact_secrets((text or "").strip())
        if len(t) > max_len:
            return t[: max_len - 40] + "\n...(stdout/stderr truncated)..."
        return t

    def _invoke(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        return runner.run(cmd, cwd=str(repo_root))

    try:
        build_proc = await asyncio.to_thread(_invoke, [*base_cmd, "build"])
    except Exception as exc:
        result = {
            "service": service,
            "observed_at_utc": _utc_now_iso(),
            "status": "build_failed",
            "diagnostics": diagnostics,
            "user_facing_summary": f"Failed to invoke docker compose build: {exc!s}",
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="unavailable", error={"message": "compose_build_invoke_error", "detail": str(exc)}), []

    build_exit_code = build_proc.returncode
    build_tail = _truncate((build_proc.stdout or "") + "\n" + (build_proc.stderr or ""))

    if build_exit_code != 0:
        result = {
            "service": service,
            "observed_at_utc": _utc_now_iso(),
            "status": "build_failed",
            "diagnostics": diagnostics,
            "build_exit_code": build_exit_code,
            "build_stdout_stderr_tail": build_tail,
            "user_facing_summary": f"docker compose build failed for {service} (exit {build_exit_code}).",
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="fail", error={"message": "compose_build_failed", "exit_code": build_exit_code}), []

    try:
        up_proc = await asyncio.to_thread(_invoke, [*base_cmd, "up", "-d"])
    except Exception as exc:
        result = {
            "service": service,
            "observed_at_utc": _utc_now_iso(),
            "status": "up_failed",
            "diagnostics": diagnostics,
            "build_exit_code": build_exit_code,
            "build_stdout_stderr_tail": build_tail,
            "user_facing_summary": f"Build ok, but failed to invoke docker compose up: {exc!s}",
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="unavailable", error={"message": "compose_up_invoke_error", "detail": str(exc)}), []

    up_exit_code = up_proc.returncode
    up_tail = _truncate((up_proc.stdout or "") + "\n" + (up_proc.stderr or ""))

    if up_exit_code != 0:
        result = {
            "service": service,
            "observed_at_utc": _utc_now_iso(),
            "status": "up_failed",
            "diagnostics": diagnostics,
            "build_exit_code": build_exit_code,
            "build_stdout_stderr_tail": build_tail,
            "up_exit_code": up_exit_code,
            "up_stdout_stderr_tail": up_tail,
            "user_facing_summary": f"docker compose up failed for {service} (exit {up_exit_code}).",
        }
        return _skill_result_output(skill_name=skill_name, result=result, ok=False, status="fail", error={"message": "compose_up_failed", "exit_code": up_exit_code}), []

    poll_window_sec = float(settings.skills_docker_compose_bringup_health_poll_sec or 60)
    poll_interval_sec = 3.0
    # Separate, much tighter timeout than the 900s build/up timeout for the ps/inspect calls made *inside* the
    # poll loop -- a hung `docker container inspect` here should not be able to silently blow the poll-window
    # semantics up to the full build/up budget (review finding 2026-08-12).
    poll_runner = SafeCommandRunner(allowed_commands={"docker"}, timeout_sec=min(15.0, max(3.0, poll_interval_sec * 3)))
    containers: List[Dict[str, Any]] = []
    deadline = time.monotonic() + poll_window_sec

    def _poll_invoke(cmd: List[str]) -> subprocess.CompletedProcess[str]:
        return poll_runner.run(cmd, cwd=str(repo_root))

    async def _snapshot_containers() -> List[Dict[str, Any]]:
        try:
            ps_proc = await asyncio.to_thread(_poll_invoke, [*base_cmd, "ps", "-a", "--format", "json"])
            rows = _compose_ps_container_ids(ps_proc.stdout) if ps_proc.returncode == 0 else []
            states = await asyncio.to_thread(_docker_inspect_container_states, poll_runner, [row["id"] for row in rows])
        except Exception:
            rows, states = [], {}
        snapshot: List[Dict[str, Any]] = []
        for row in rows:
            state_key = _resolve_container_state_key(states, row["id"])
            entry = states.get(state_key, {}) if state_key else {}
            snapshot.append(
                {
                    "name": row["name"],
                    "id": row["id"],
                    "state": entry.get("status", "unknown"),
                    "health": entry.get("health_status"),
                    "has_healthcheck": bool(entry.get("has_healthcheck")),
                }
            )
        return snapshot

    def _is_settled(snapshot: List[Dict[str, Any]]) -> bool:
        return bool(snapshot) and all(
            (c["state"] == "running" and (not c["has_healthcheck"] or c["health"] in ("healthy", "unhealthy")))
            for c in snapshot
        )

    while True:
        containers = await _snapshot_containers()
        if _is_settled(containers):
            # Debounce: a container that flaps restarting -> running -> crash between polls can look settled
            # on a single snapshot. Re-check once more after a short delay before trusting it (review finding
            # 2026-08-12) -- cheap insurance against misclassifying a crash-loop as healthy.
            if _HEALTH_POLL_CONFIRM_DELAY_SEC > 0:
                await asyncio.sleep(_HEALTH_POLL_CONFIRM_DELAY_SEC)
            confirm = await _snapshot_containers()
            if _is_settled(confirm) and [c["id"] for c in confirm] == [c["id"] for c in containers]:
                containers = confirm
                break
            containers = confirm
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))

    if not containers:
        overall_status = "unhealthy"
    else:
        any_bad = any(
            c["state"] != "running" or (c["has_healthcheck"] and c["health"] != "healthy")
            for c in containers
        )
        if any_bad:
            overall_status = "unhealthy"
        elif any(c["has_healthcheck"] for c in containers):
            overall_status = "healthy"
        else:
            overall_status = "running_no_healthcheck"

    ok = overall_status in ("healthy", "running_no_healthcheck")
    summary = (
        f"{service}: build ok, up ok, {len(containers)} container(s) -> {overall_status}."
        if ok
        else f"{service}: build ok, up ok, but containers did not settle within {poll_window_sec:.0f}s -> {overall_status}."
    )
    result = {
        "service": service,
        "observed_at_utc": _utc_now_iso(),
        "status": overall_status,
        "diagnostics": diagnostics,
        "build_exit_code": build_exit_code,
        "build_stdout_stderr_tail": build_tail,
        "up_exit_code": up_exit_code,
        "up_stdout_stderr_tail": up_tail,
        "containers": containers,
        "health_poll_window_sec": poll_window_sec,
        "user_facing_summary": summary,
    }
    return _skill_result_output(
        skill_name=skill_name,
        result=result,
        ok=ok,
        status="success" if ok else "fail",
        error=None if ok else {"message": "containers_not_healthy", "overall_status": overall_status},
    ), []


@verb("skills.docker.compose_service_bringup.v1")
class DockerComposeServiceBringupVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        return await _run_docker_compose_service_bringup(ctx=ctx, service_raw=skill_args.get("service"))


@verb("skills.mesh.mesh_ops_round.v1")
class MeshOpsRoundVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        include_pr_digest = bool(skill_args.get("include_pr_digest", True))
        include_disk_health = bool(skill_args.get("include_disk_health", True))
        include_docker_housekeeping = bool(skill_args.get("include_docker_housekeeping", False))
        write_journal = bool(skill_args.get("write_journal", False))

        mesh_snapshot, _ = await TailscaleMeshStatusVerb().execute(ctx, _plan_request_from_payload(payload, "skills.mesh.tailscale_mesh_status.v1", {"active_probe": bool(skill_args.get("active_probe", False))}))
        mesh_result = (mesh_snapshot.metadata or {}).get("skill_result") if isinstance(mesh_snapshot.metadata, dict) else {}
        active_nodes = _derive_active_nodes(mesh_result if isinstance(mesh_result, dict) else {}, node_scope=skill_args.get("node_scope") if isinstance(skill_args.get("node_scope"), list) else None)

        disk_result: Dict[str, Any] = {"enabled": include_disk_health, "nodes": []}
        if include_disk_health:
            for node_name in active_nodes or [settings.node_name]:
                disk_snapshot, _ = await DiskHealthSnapshotVerb().execute(ctx, _plan_request_from_payload(payload, "skills.storage.disk_health_snapshot.v1", {"node_name": node_name, "devices": skill_args.get("devices")}))
                disk_result["nodes"].append((disk_snapshot.metadata or {}).get("skill_result"))

        pr_result: Dict[str, Any] = {"enabled": include_pr_digest}
        if include_pr_digest:
            prs, _ = await GithubRecentPullRequestsVerb().execute(
                ctx,
                _plan_request_from_payload(payload, "skills.repo.github_recent_prs.v1", {"lookback_days": int(skill_args.get("pr_lookback_days") or settings.mesh_default_lookback_days)}),
            )
            pr_result = (prs.metadata or {}).get("skill_result") if isinstance(prs.metadata, dict) else {"enabled": True}

        docker_result: Dict[str, Any] = {"enabled": include_docker_housekeeping}
        if include_docker_housekeeping:
            docker, _ = await DockerPruneStoppedContainersVerb().execute(
                ctx,
                _plan_request_from_payload(
                    payload,
                    "skills.runtime.docker_prune_stopped_containers.v1",
                    {
                        "dry_run": not bool(skill_args.get("docker_execute", False)),
                        "execute": bool(skill_args.get("docker_execute", False)),
                        "until": skill_args.get("docker_until"),
                        "keep_labels": skill_args.get("keep_labels"),
                    },
                ),
            )
            docker_result = (docker.metadata or {}).get("skill_result") if isinstance(docker.metadata, dict) else {"enabled": True}

        round_result = {
            "round_name": "mesh_ops_round",
            "observed_at_utc": _utc_now_iso(),
            "mesh_presence": mesh_result,
            "active_nodes": active_nodes,
            "storage_health": disk_result,
            "recent_changes": pr_result,
            "runtime_housekeeping": docker_result,
            "overall_health": "ok" if active_nodes else "degraded",
            "partial_failures": [
                item
                for item in [
                    None if mesh_snapshot.ok else "mesh_presence_failed",
                    None if (not include_pr_digest or pr_result.get("available", True)) else "pr_digest_unavailable",
                    None if (not include_docker_housekeeping or docker_result.get("status") not in {"failed", "blocked"}) else f"docker_{docker_result.get('status')}",
                    *[
                        f"disk_health:{node.get('node_name')}:{node.get('reason')}"
                        for node in disk_result["nodes"]
                        if isinstance(node, dict) and node.get("available") is False
                    ],
                ]
                if item
            ],
        }

        if write_journal:
            bus = ctx.meta.get("bus")
            source = _actions_source(ctx.meta.get("source"))
            if bus is not None:
                payload_write = {
                    "entry_id": f"ops-mesh-round-{uuid4()}",
                    "title": "ops.mesh_round.v1",
                    "body": json.dumps(round_result, sort_keys=True),
                    "tags": ["ops", "mesh", "round"],
                    "author": "orion-actions",
                    "created_at": _utc_now_iso(),
                }
                await bus.publish("orion:journal:write", BaseEnvelope(kind="journal.entry.write.v1", source=source, payload=payload_write))
                round_result["journal_write"] = {"attempted": True, "status": "published", "entry_type": "ops.mesh_round.v1"}
            else:
                round_result["journal_write"] = {"attempted": True, "status": "skipped_missing_bus", "entry_type": "ops.mesh_round.v1"}
        return _skill_result_output(skill_name="skills.mesh.mesh_ops_round.v1", result=round_result), []


def _plan_request_from_payload(payload: PlanExecutionRequest, verb_name: str, skill_args: Dict[str, Any]) -> PlanExecutionRequest:
    args_extra = dict(payload.args.extra or {})
    args_extra["skill_args"] = skill_args
    return PlanExecutionRequest(
        plan=ExecutionPlan(verb_name=verb_name, steps=[]),
        args=PlanExecutionArgs(
            request_id=payload.args.request_id,
            user_id=payload.args.user_id,
            trigger_source=payload.args.trigger_source,
            extra=args_extra,
        ),
        context=payload.context or {"metadata": {}},
    )


# The four self-study verbs (inspect, induce, reflect, retrieve) were retired
# 2026-10-30 (fold into curiosity). The daily Layer 1 scan that fed Self Atlas
# was retired with Self Atlas in 2026-11 (dig kit + body atlas replace it).


# ===========================================================================
# skills.self_study.analyze.v1 (2026-08-25)
#
# ONE action shape, FOUR inputs. See app/self_study_analysis.py's module
# docstring for the analysis and orion/schemas/self_study_analysis.py for why
# this is one verb rather than four.
#
# `skill_args.source` is OPTIONAL and the live dispatch route deliberately
# leaves it unset -- the verb then studies whichever input has gone longest
# without being studied. The argument exists so an operator (or a test) can
# pin a run to one lens, not because the proposal arena should be choosing.
# ===========================================================================


@verb("skills.self_study.analyze.v1")
class SelfStudyAnalyzeVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        correlation_id = str(ctx.meta.get("correlation_id") or payload.args.request_id or str(uuid4()))
        raw_source = skill_args.get("source")
        result = await run_self_study_analysis(
            bus=ctx.meta.get("bus"),
            source_ref=_actions_source(ctx.meta.get("source")),
            source=str(raw_source).strip() if isinstance(raw_source, str) and raw_source.strip() else None,
            window_hours=skill_args.get("window_hours"),
            correlation_id=correlation_id,
        )
        data = result.model_dump(mode="json")
        # `skipped_not_notable` / `skipped_recently_journaled` are SUCCESSES:
        # refusing to write is the behaviour this action is built around, and
        # reporting them as failures would drive the theater tripwire
        # (services/orion-execution-dispatch-runtime/app/worker.py) straight
        # into a latch on an action working exactly as designed.
        ok = result.status in ("journaled", "skipped_not_notable", "skipped_recently_journaled")
        return (
            _skill_result_output(
                skill_name="skills.self_study.analyze.v1",
                result=data,
                ok=ok,
                status="success" if ok else "error",
                error=(
                    None
                    if ok
                    else {
                        "message": result.unavailable_reason
                        or (result.journal_write.detail if result.journal_write else result.status),
                        "verb": "skills.self_study.analyze.v1",
                    }
                ),
            ),
            [],
        )


@verb("skills.system.notify_chat_message.v1")
class NotifyChatMessageVerb(BaseVerb[PlanExecutionRequest, NotifyChatMessageOutput]):
    input_model = PlanExecutionRequest
    output_model = NotifyChatMessageOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[NotifyChatMessageOutput, List[VerbEffectV1]]:
        metadata = _metadata_from_payload(payload)
        skill_args = dict(_skill_args(payload))
        body = str(skill_args.get("body_text") or skill_args.get("text") or "").strip()
        if not body:
            ctx_d = payload.context if isinstance(payload.context, dict) else {}
            for key in ("raw_user_text", "user_message"):
                v = ctx_d.get(key)
                if isinstance(v, str) and v.strip():
                    body = v.strip()
                    break
            if not body:
                cap = metadata.get("capability_bridge_user_text")
                if isinstance(cap, str) and cap.strip():
                    body = cap.strip()
            if not body:
                msgs = ctx_d.get("messages")
                if isinstance(msgs, list):
                    for m in reversed(msgs):
                        if not isinstance(m, dict):
                            continue
                        if str(m.get("role") or "").lower() != "user":
                            continue
                        c = m.get("content") or m.get("text") or ""
                        if isinstance(c, str) and c.strip():
                            body = c.strip()
                            break
            if body:
                skill_args["body_text"] = body
        notify_request = NotificationRequest(
            source_service=settings.service_name,
            event_kind="orion.chat.message",
            severity="warning",
            title=str(skill_args.get("title") or "Orion Alert"),
            body_text=str(skill_args.get("body_text") or ""),
            body_md=str(skill_args.get("body_md") or (skill_args.get("body_text") or "")),
            recipient_group=str(skill_args.get("recipient_group") or metadata.get("recipient_group") or "operators"),
            session_id=str(skill_args.get("session_id") or metadata.get("session_id") or "skills_scheduler"),
            correlation_id=str(ctx.meta.get("correlation_id") or payload.args.request_id or str(uuid4())),
            dedupe_key=str(skill_args.get("dedupe_key") or metadata.get("dedupe_key") or f"skills:notify:{uuid4()}"),
            dedupe_window_seconds=int(skill_args.get("dedupe_window_seconds") or 3600),
            tags=list(skill_args.get("tags") or ["skills", "alert"]),
            context={"skill_args": skill_args},
        )
        accepted = await asyncio.to_thread(
            NotifyClient(base_url=settings.notify_url, api_token=settings.notify_api_token, timeout=10).send,
            notify_request,
        )
        base = NotifyChatMessageOutput(
            ok=bool(accepted.ok),
            status="success" if accepted.ok else "fail",
            final_text=notify_request.body_text,
            metadata={"skill_name": "skills.system.notify_chat_message.v1", "notify_status": accepted.status},
            error=None if accepted.ok else {"message": accepted.detail or "notify_failed"},
            notification_id=str(accepted.notification_id) if accepted.notification_id else None,
        )
        return base, []


# --- Autonomous Docker build-cache prune (2026-08-12) -------------------------
#
# Design doc: docs/superpowers/specs/2026-08-12-substrate-action-perception-design.md
#
# WHY THIS EXISTS. Every substrate action Orion had was a read-only LLM call
# with no consequence -- `substrate.inspect` receives only the field-pressure
# numbers that caused its own proposal, so it cannot learn anything that was not
# already in its prompt. Measured this session, every candidate outcome signal
# was dead: field_delta improved ~= worsened in every stratum, `surprise` was
# identical across all concurrent actions on 95.26% of multi-dispatch ticks,
# `success` was true 99.9% of the time.
#
# This action breaks that. It has a real trigger (disk_pressure /
# disk_capacity_pressure are already live field channels), a real consequence
# (disk usage changes), and -- the part that matters -- a real per-action
# outcome: bytes reclaimed, measured before and after by this same verb. That is
# a genuine (action -> outcome) pair with a continuous magnitude, which is the
# thing the retroactive-attribution analysis went looking for and could not find.
#
# It runs here rather than behind a new bus service because orion-cortex-exec
# already holds /var/run/docker.sock -- which is why the sibling docker skills
# above already work. An earlier draft specced a SubstrateReadService for this
# and named orion-biometrics as the responder; biometrics has no socket and
# could never have answered. See the design doc's own correction.

# Both thresholds, deliberately. This is the same lesson as `action_warrant`:
# do not gate on an absolute level whose rest point is undefined.
#
#   At 80% used WITH real reclaimable cache -> pruning is highly effective.
#   At 80% used with NO reclaimable cache   -> pruning accomplishes nothing and
#                                              the real condition is a capacity
#                                              problem that needs a human.
#
# The second condition is what makes this trigger actionable-only, and its
# failure is itself the signal to escalate rather than act.
#
# Measured on this host 2026-08-12: /mnt/docker 469G total, 356G used (80%),
# build cache 271GB across 15,037 entries with 0 active, ~140GB reclaimable,
# observed growth ~2pp/day. 75% gives roughly 7 days of lead time before the
# existing 90% disk_threshold_watchdog alert, and pruning from 75% lands near
# 45%.
BUILDER_PRUNE_MIN_DISK_PCT = 75.0
BUILDER_PRUNE_MIN_RECLAIMABLE_BYTES = 40 * 1024**3

# Keep cache used within this window. The whole reason a wholesale prune is
# painful is that it forces every subsequent build to start from scratch
# (~30 min across 82 containers on this host); entries unused for two weeks
# accelerate nothing and are pure waste. Measured: 8,550 of 15,037 entries
# unused >2 weeks.
BUILDER_PRUNE_DEFAULT_UNTIL_HOURS = 336

# NOTE ON WHAT IS GATED. The design doc phrases the second condition as "stale
# cache >= 40GB". This implementation gates on Docker's own RECLAIMABLE figure
# instead, because per-entry sizes from `docker buildx du --verbose` are not
# trustworthy -- shared layers make most entries report 0B, verified by hand on
# this host (entry counts bucket correctly by age; byte totals do not). The
# `--filter until=` on the prune itself is what bounds *what* gets dropped.
# Reclaimable is the honest measurable proxy; the deviation is recorded here
# rather than silently papered over.


def _builder_prune_disk_usage(path: str) -> Dict[str, Any]:
    """Real filesystem usage for the Docker data-root. `shutil.disk_usage`
    needs no Docker socket and cannot fail from daemon trouble, so a disk
    reading survives even when the cache reading does not."""
    import shutil

    total, used, free = shutil.disk_usage(path)
    return {
        "mount_path": path,
        "total_bytes": int(total),
        "used_bytes": int(used),
        "free_bytes": int(free),
        "used_pct": round(100.0 * used / total, 3) if total else 0.0,
    }


async def _builder_prune_cache_stats(runner: "SafeCommandRunner") -> Dict[str, Any]:
    """Build-cache totals from `docker system df --format json`.

    Returns ``{"available": False, "reason": ...}`` when the daemon cannot be
    reached. That is NOT the same as "no cache", and the caller must not treat
    it as zero -- an unreadable cache means the gate cannot be evaluated, so the
    action declines rather than guessing in either direction.
    """
    try:
        proc = await asyncio.to_thread(
            runner.run, ["docker", "system", "df", "--format", "{{json .}}"]
        )
    except Exception as exc:  # noqa: BLE001 - any failure is "cannot evaluate"
        return {"available": False, "reason": f"docker_system_df_failed:{exc}"}

    stdout = getattr(proc, "stdout", "") or ""
    if getattr(proc, "returncode", 1) != 0:
        return {"available": False, "reason": f"docker_system_df_rc:{getattr(proc, 'returncode', None)}"}

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001 - skip non-JSON preamble rows
            continue
        if str(row.get("Type", "")).strip().lower() != "build cache":
            continue
        return {
            "available": True,
            "total_bytes": _parse_docker_size(row.get("Size")),
            "reclaimable_bytes": _parse_docker_size(row.get("Reclaimable")),
            "entries": int(row.get("TotalCount") or 0),
            "active": int(row.get("Active") or 0),
        }
    return {"available": False, "reason": "build_cache_row_absent"}


def _parse_docker_size(raw: Any) -> int:
    """Parse Docker's human sizes ("271.3GB", "140.4GB (51%)") to bytes.

    Docker appends a percentage to Reclaimable; it is stripped rather than
    parsed, because the percentage is of a total we already have.
    """
    text = str(raw or "").strip()
    if not text:
        return 0
    text = text.split("(")[0].strip()
    units = {"B": 1, "kB": 1000, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4}
    for suffix in ("TB", "GB", "MB", "kB", "KB", "B"):
        if text.endswith(suffix):
            try:
                return int(float(text[: -len(suffix)].strip()) * units[suffix])
            except ValueError:
                return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


@verb("skills.runtime.builder_prune.v1")
class BuilderPruneVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        # Same resolver as the sibling stopped-container prune: canonical
        # run_mode with preview (no mutation) as the DEFAULT. A dry-run flag
        # that does not actually gate the side effect is a failure mode this
        # repo has shipped before, so the mutation below is guarded on
        # run_mode == "execute" explicitly rather than on the absence of a
        # preview flag.
        run_mode, mode_resolution = _resolve_docker_prune_run_mode(skill_args)

        # Container-side path of the host data-root bind mount, NOT the host
        # path. The host's /mnt/docker is not visible in this container; the
        # first live preview run failed with FileNotFoundError on exactly that
        # assumption. See this service's docker-compose.yml.
        default_mount = str(settings.builder_prune_mount_path or "/hostfs/docker")
        data_root = str(skill_args.get("mount_path") or default_mount).strip() or default_mount
        until_hours = int(skill_args.get("until_hours") or BUILDER_PRUNE_DEFAULT_UNTIL_HOURS)
        # 2026-08-12: was skills_mesh_ops_timeout_sec -- 12 SECONDS live. A
        # real prune over 142 GB would have been killed ~12s in, mid-delete,
        # every time. See BUILDER_PRUNE_TIMEOUT_SEC in settings.py for why
        # this needs its own key instead of raising the shared mesh-ops one.
        runner = SafeCommandRunner(
            allowed_commands={"docker"}, timeout_sec=float(settings.builder_prune_timeout_sec)
        )

        before = _builder_prune_disk_usage(data_root)
        cache = await _builder_prune_cache_stats(runner)

        result: Dict[str, Any] = {
            "node_name": settings.node_name,
            "run_mode": run_mode,
            "mode_resolution": mode_resolution,
            "mount_path": data_root,
            "until_hours": until_hours,
            "thresholds": {
                "min_disk_pct": BUILDER_PRUNE_MIN_DISK_PCT,
                "min_reclaimable_bytes": BUILDER_PRUNE_MIN_RECLAIMABLE_BYTES,
            },
            "disk_before": before,
            "cache_before": cache,
        }

        # --- gate: BOTH conditions, or decline and say which failed ---------
        if not cache.get("available"):
            result.update(
                acted=False,
                decision="declined_unmeasurable",
                reason=cache.get("reason") or "cache_unreadable",
                escalate=True,
            )
            return _skill_result_output(
                skill_name="skills.runtime.builder_prune.v1",
                result=result,
                ok=False,
                status="unavailable",
            ), []

        disk_ok = float(before["used_pct"]) >= BUILDER_PRUNE_MIN_DISK_PCT
        cache_ok = int(cache["reclaimable_bytes"]) >= BUILDER_PRUNE_MIN_RECLAIMABLE_BYTES

        if not disk_ok:
            result.update(
                acted=False,
                decision="declined_no_pressure",
                reason=f"used_pct {before['used_pct']} < {BUILDER_PRUNE_MIN_DISK_PCT}",
                escalate=False,
            )
            return _skill_result_output(skill_name="skills.runtime.builder_prune.v1", result=result), []

        if not cache_ok:
            # Disk IS under pressure but there is nothing to reclaim. Pruning
            # would change nothing; the real condition needs a human. This is
            # the branch that keeps the action from becoming theater.
            result.update(
                acted=False,
                decision="declined_nothing_to_reclaim",
                reason=(
                    f"reclaimable {cache['reclaimable_bytes']} < "
                    f"{BUILDER_PRUNE_MIN_RECLAIMABLE_BYTES} at used_pct {before['used_pct']}"
                ),
                escalate=True,
            )
            return _skill_result_output(skill_name="skills.runtime.builder_prune.v1", result=result), []

        if run_mode != "execute":
            result.update(
                acted=False,
                decision="would_act",
                reason="preview_mode",
                escalate=False,
            )
            return _skill_result_output(skill_name="skills.runtime.builder_prune.v1", result=result), []

        # --- act -------------------------------------------------------------
        try:
            proc = await asyncio.to_thread(
                runner.run,
                ["docker", "builder", "prune", "--filter", f"until={until_hours}h", "-f"],
            )
        except Exception as exc:  # noqa: BLE001
            result.update(acted=False, decision="failed", reason=str(exc), escalate=True)
            return _skill_result_output(
                skill_name="skills.runtime.builder_prune.v1",
                result=result,
                ok=False,
                status="error",
                error={"message": str(exc)},
            ), []

        after = _builder_prune_disk_usage(data_root)
        reclaimed = max(0, int(before["used_bytes"]) - int(after["used_bytes"]))
        # 2026-08-12: a prune that reclaimed nothing is NOT a success.
        #
        # The gate above measures `docker system df`'s TOTAL Reclaimable, but
        # the prune below only removes cache older than `until={until_hours}h`.
        # Those are different quantities. If >= 40 GB is reclaimable and all of
        # it is younger than the cutoff, the gate passes, the prune removes
        # ~nothing, and -- before this branch -- the result recorded
        # `acted=True, decision="pruned", bytes_reclaimed=0` as a success.
        # Nothing about the host changed, so the identical condition re-fires
        # on the next tick, forever: real daemon load, zero outcome. That is
        # exactly the theater this skill was written to prevent, reintroduced
        # through the back door of a gate that measures a different number than
        # the action changes.
        #
        # Reported honestly instead, and escalated: repeatedly reclaiming zero
        # while disk stays high is a real condition needing a human, the same
        # judgement `declined_nothing_to_reclaim` already makes.
        if reclaimed <= 0:
            result.update(
                acted=True,
                decision="pruned_nothing",
                escalate=True,
                disk_after=after,
                bytes_reclaimed=0,
                pct_reclaimed=0.0,
                reason=(
                    "prune ran but reclaimed no space: "
                    f"{cache.get('reclaimable_bytes')} bytes reported reclaimable, "
                    f"but none of it is older than {until_hours}h"
                ),
                prune_stdout_tail=(getattr(proc, "stdout", "") or "")[-500:],
            )
            return _skill_result_output(
                skill_name="skills.runtime.builder_prune.v1", result=result
            ), []

        result.update(
            acted=True,
            decision="pruned",
            escalate=False,
            disk_after=after,
            # THE OUTCOME. Continuous, per-action, externally verifiable, and
            # measured by the actor itself rather than inferred from a field
            # delta shared across concurrent actions.
            bytes_reclaimed=reclaimed,
            pct_reclaimed=round(float(before["used_pct"]) - float(after["used_pct"]), 3),
            prune_stdout_tail=(getattr(proc, "stdout", "") or "")[-500:],
        )
        return _skill_result_output(skill_name="skills.runtime.builder_prune.v1", result=result), []


# ===========================================================================
# skills.runtime.image_prune.v1 (2026-08-13)
#
# Orion's second mutating action. Exists because the first one -- builder_prune
# -- declines on every live run (`declined_no_pressure`, disk 71.4% against its
# own 75% gate) while the same host carries 3,833 dangling images. Until the
# per-template cortex route landed, `maintain` could address exactly ONE verb,
# so there was no way to aim at a different lever.
#
# THE GATE MEASURES WHAT THE ACTION CHANGES. `docker system df` reports Images
# "Reclaimable" as 96.56 GB, but that counts every UNUSED image, tagged ones
# included -- and `docker image prune` (no `-a`) removes only DANGLING images.
# Gating on that number would reproduce, exactly, the defect builder_prune's
# author documented above: a gate that passes on one quantity while the action
# moves a different one, reporting success having changed nothing.
#
# So the gate is a COUNT of dangling images, which is precisely the set the
# command removes, and the reported outcome is a real before/after disk delta
# rather than anything Docker predicted.
# ===========================================================================

# Deliberately LOWER than BUILDER_PRUNE_MIN_DISK_PCT (75.0), and this is a
# reasoned difference rather than a fit-to-fire. Build cache has real reuse
# value -- pruning it makes the next build slower, so it earns a higher bar.
# A dangling image is an unreferenced leftover layer set with no reuse value at
# all; nothing is traded away by reclaiming it. Disclosed as an uncalibrated
# starting value, same as every other constant in this family.
IMAGE_PRUNE_MIN_DISK_PCT = 70.0

# Count, not bytes -- see the gate note above. Uncalibrated starting value;
# live reading at authoring time was 3,833.
IMAGE_PRUNE_MIN_DANGLING = 100

# Its own budget, for the same reason BUILDER_PRUNE_TIMEOUT_SEC has one: the
# shared skills-mesh timeout is 12 SECONDS live, and removing thousands of
# image layers is minutes of work that would otherwise be SIGKILLed partway.
# Default only -- the operative value is settings.image_prune_timeout_sec
# (IMAGE_PRUNE_TIMEOUT_SEC), so this can be tuned without a code edit.
IMAGE_PRUNE_TIMEOUT_SEC = 600.0


async def _image_prune_dangling_stats(runner: "SafeCommandRunner") -> Dict[str, Any]:
    """Count of dangling images -- the exact set `docker image prune` removes.

    Returns ``{"available": False, "reason": ...}`` when the daemon cannot be
    reached. That is NOT the same as "no dangling images", and the caller must
    not read it as zero: an unreadable count means the gate cannot be evaluated,
    so the action declines rather than guessing in either direction.
    """
    try:
        proc = await asyncio.to_thread(
            runner.run, ["docker", "images", "--filter", "dangling=true", "--format", "{{.ID}}"]
        )
    except Exception as exc:  # noqa: BLE001 - any failure is "cannot evaluate"
        return {"available": False, "reason": f"docker_images_failed:{exc}"}
    if getattr(proc, "returncode", 1) != 0:
        return {
            "available": False,
            "reason": f"docker_images_rc:{getattr(proc, 'returncode', None)}",
        }
    ids = [line.strip() for line in (getattr(proc, "stdout", "") or "").splitlines() if line.strip()]
    return {"available": True, "dangling_count": len(ids)}


@verb("skills.runtime.image_prune.v1")
class ImagePruneVerb(BaseVerb[PlanExecutionRequest, SkillVerbOutput]):
    input_model = PlanExecutionRequest
    output_model = SkillVerbOutput

    async def execute(self, ctx: VerbContext, payload: PlanExecutionRequest) -> Tuple[SkillVerbOutput, List[VerbEffectV1]]:
        skill_args = _skill_args(payload)
        # Same resolver as the sibling docker prunes: canonical run_mode with
        # preview (no mutation) as the DEFAULT, and the mutation below guarded
        # on run_mode == "execute" explicitly rather than on the absence of a
        # preview flag.
        run_mode, mode_resolution = _resolve_docker_prune_run_mode(skill_args)

        default_mount = str(settings.builder_prune_mount_path or "/hostfs/docker")
        data_root = str(skill_args.get("mount_path") or default_mount).strip() or default_mount

        # `docker` only -- the runner cannot be talked into another binary by
        # anything in skill_args, and no argument below is model-composed.
        runner = SafeCommandRunner(
            allowed_commands={"docker"}, timeout_sec=float(
                settings.image_prune_timeout_sec or IMAGE_PRUNE_TIMEOUT_SEC
            )
        )

        before = _builder_prune_disk_usage(data_root)
        dangling = await _image_prune_dangling_stats(runner)

        result: Dict[str, Any] = {
            "node_name": settings.node_name,
            "run_mode": run_mode,
            "mode_resolution": mode_resolution,
            "mount_path": data_root,
            "thresholds": {
                "min_disk_pct": IMAGE_PRUNE_MIN_DISK_PCT,
                "min_dangling_count": IMAGE_PRUNE_MIN_DANGLING,
            },
            "disk_before": before,
            "dangling_before": dangling,
        }

        # --- gate: BOTH conditions, or decline and say which failed ---------
        if not dangling.get("available"):
            result.update(
                acted=False,
                decision="declined_unmeasurable",
                reason=dangling.get("reason") or "dangling_count_unreadable",
                escalate=True,
            )
            return _skill_result_output(
                skill_name="skills.runtime.image_prune.v1",
                result=result,
                ok=False,
                status="unavailable",
            ), []

        disk_ok = float(before["used_pct"]) >= IMAGE_PRUNE_MIN_DISK_PCT
        count_ok = int(dangling["dangling_count"]) >= IMAGE_PRUNE_MIN_DANGLING

        if not disk_ok:
            result.update(
                acted=False,
                decision="declined_no_pressure",
                reason=f"used_pct {before['used_pct']} < {IMAGE_PRUNE_MIN_DISK_PCT}",
                escalate=False,
            )
            return _skill_result_output(skill_name="skills.runtime.image_prune.v1", result=result), []

        if not count_ok:
            # Disk IS under pressure but there is nothing dangling to remove.
            # Pruning would change nothing; the real condition needs a human.
            result.update(
                acted=False,
                decision="declined_nothing_to_reclaim",
                reason=(
                    f"dangling {dangling['dangling_count']} < {IMAGE_PRUNE_MIN_DANGLING} "
                    f"at used_pct {before['used_pct']}"
                ),
                escalate=True,
            )
            return _skill_result_output(skill_name="skills.runtime.image_prune.v1", result=result), []

        if run_mode != "execute":
            result.update(
                acted=False,
                decision="would_act",
                reason="preview_mode",
                escalate=False,
            )
            return _skill_result_output(skill_name="skills.runtime.image_prune.v1", result=result), []

        # --- act -------------------------------------------------------------
        # NO `-a`. `docker image prune` without it removes ONLY dangling
        # images -- untagged, unreferenced layer sets. `-a` would additionally
        # remove every tagged image not currently backing a running container,
        # which on this host means deleting the images of every stopped
        # service. That flag must never appear here.
        try:
            proc = await asyncio.to_thread(runner.run, ["docker", "image", "prune", "-f"])
        except Exception as exc:  # noqa: BLE001
            result.update(acted=False, decision="failed", reason=str(exc), escalate=True)
            return _skill_result_output(
                skill_name="skills.runtime.image_prune.v1",
                result=result,
                ok=False,
                status="error",
                error={"message": str(exc)},
            ), []

        after = _builder_prune_disk_usage(data_root)
        dangling_after = await _image_prune_dangling_stats(runner)
        reclaimed = max(0, int(before["used_bytes"]) - int(after["used_bytes"]))
        result["disk_after"] = after
        result["dangling_after"] = dangling_after

        # A prune that reclaimed nothing is NOT a success -- same rule as
        # builder_prune. Reported honestly and escalated: repeatedly reclaiming
        # zero while disk stays high is a real condition needing a human.
        if reclaimed <= 0:
            result.update(
                acted=True,
                decision="pruned_nothing",
                escalate=True,
                bytes_reclaimed=0,
                pct_reclaimed=0.0,
                reason=(
                    f"prune ran against {dangling['dangling_count']} dangling images "
                    "but reclaimed no space"
                ),
                prune_stdout_tail=(getattr(proc, "stdout", "") or "")[-500:],
            )
            # 2026-08-13 review finding: this used to fall through to
            # _skill_result_output's defaults (ok=True, status="success"), so a
            # prune that ran and reclaimed NOTHING was reported to every generic
            # consumer as a success -- the honesty lived only inside
            # result["decision"], which nothing downstream reads. `status` is
            # the only signal a generic consumer sees, since cortex-exec's
            # main.py hardcodes ok=True on the outer payload regardless.
            #
            # builder_prune has the identical defect (verb_adapters.py ~3052).
            # NOT fixed here -- it is routed and live, so changing its reported
            # status is a behaviour change to a shipped path that deserves its
            # own patch. Parked.
            return _skill_result_output(
                skill_name="skills.runtime.image_prune.v1",
                result=result,
                ok=False,
                status="empty",
            ), []

        result.update(
            acted=True,
            decision="pruned",
            escalate=False,
            # THE OUTCOME. Measured by the actor from real before/after disk
            # readings, never from what Docker predicted was reclaimable.
            bytes_reclaimed=reclaimed,
            pct_reclaimed=round(float(before["used_pct"]) - float(after["used_pct"]), 3),
            images_removed=(
                int(dangling["dangling_count"]) - int(dangling_after["dangling_count"])
                if dangling_after.get("available")
                else None
            ),
            prune_stdout_tail=(getattr(proc, "stdout", "") or "")[-500:],
        )
        return _skill_result_output(skill_name="skills.runtime.image_prune.v1", result=result), []
