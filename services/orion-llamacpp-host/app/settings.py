# services/llamacpp-host/app/settings.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices

from .profiles import LLMProfileRegistry, LLMProfile

logger = logging.getLogger("llamacpp-host.settings")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,   # ✅ empty strings become "unset" instead of parsing errors
    )

    # Identity
    service_name: str = Field("llamacpp-host", env="SERVICE_NAME")
    service_version: str = Field("0.1.0", env="SERVICE_VERSION")
    orion_bus_url: str = Field("redis://100.92.216.81:6379/0", alias="ORION_BUS_URL")

    # Profiles
    llm_profiles_config_path: Path = Field(
        Path("/app/config/llm_profiles.yaml"),
        env="LLM_PROFILES_CONFIG_PATH",
    )
    llm_profile_name: str = Field(..., env="LLM_PROFILE_NAME")

    # --- GPU pool discovery (orion:llm:worker:announce) ---
    # Which config/gpu_pool.yaml role this worker fills, and the HOST port the pool reaches it
    # on (the container only knows its internal 8080). Both unset -> no announcement, and the
    # pool shows this worker's port as "silent" (no grants) rather than guessing.
    llm_role: Optional[str] = Field(None, alias="LLM_ROLE")
    llm_announce_port: Optional[int] = Field(None, alias="LLM_ANNOUNCE_PORT")
    llm_announce_host: str = Field("circe", alias="LLM_ANNOUNCE_HOST")
    # The profile's backend must be this one, or the worker refuses to start. The Strata chat
    # announcer sets "strata" so a llama.cpp profile name never makes it launch llama-server.
    llm_require_backend: Optional[str] = Field(None, alias="LLM_REQUIRE_BACKEND")

    # Token (optional; only needed for gated/private repos)
    hf_token: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("HF_TOKEN", "hf_token"),
    )

    # --- Optional hard overrides (take precedence over profile.llamacpp) ---
    llamacpp_model_path_override: Optional[str] = Field(None, env="LLAMACPP_MODEL_PATH_OVERRIDE")

    # runtime knob overrides (optional)
    llamacpp_host_override: Optional[str] = Field(None, env="LLAMACPP_HOST_OVERRIDE")
    llamacpp_port_override: Optional[int] = Field(None, env="LLAMACPP_PORT_OVERRIDE")
    llamacpp_ctx_size_override: Optional[int] = Field(None, env="LLAMACPP_CTX_SIZE_OVERRIDE")
    llamacpp_n_gpu_layers_override: Optional[int] = Field(None, env="LLAMACPP_N_GPU_LAYERS_OVERRIDE")
    llamacpp_threads_override: Optional[int] = Field(None, env="LLAMACPP_THREADS_OVERRIDE")
    llamacpp_n_parallel_override: Optional[int] = Field(None, env="LLAMACPP_N_PARALLEL_OVERRIDE")
    llamacpp_batch_size_override: Optional[int] = Field(None, env="LLAMACPP_BATCH_SIZE_OVERRIDE")

    # CUDA override (optional; otherwise profile.gpu.device_ids is used)
    cuda_visible_devices_override: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("CUDA_VISIBLE_DEVICES_OVERRIDE", "CUDA_VISIBLE_DEVICES"),
    )

    _registry: Optional[LLMProfileRegistry] = None

    def load_profile_registry(self) -> LLMProfileRegistry:
        if self._registry is not None:
            return self._registry

        path = self.llm_profiles_config_path
        if not path.exists():
            raise FileNotFoundError(f"llm_profiles.yaml not found at {path}")

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        profiles_raw = raw.get("profiles") if isinstance(raw, dict) else None
        if not isinstance(profiles_raw, dict):
            raise ValueError("llm_profiles.yaml must be a dict with top-level key: 'profiles:'")

        profiles: Dict[str, LLMProfile] = {}
        for name, cfg in profiles_raw.items():
            if not isinstance(cfg, dict):
                continue
            cfg = dict(cfg)
            cfg.setdefault("name", name)
            backend = str(cfg.get("backend") or "").strip()
            # strata, lapilli: announcers for engines in their own containers (main.py launches nothing)
            if backend and backend not in ("llamacpp", "strata", "lapilli"):
                logger.info("Skipping non-llamacpp profile '%s' (backend=%s)", name, backend)
                continue
            profiles[name] = LLMProfile(**cfg)

        self._registry = LLMProfileRegistry(profiles=profiles)
        logger.info("Loaded %d profiles from %s", len(profiles), path)
        return self._registry

    def resolve_profile(self) -> LLMProfile:
        reg = self.load_profile_registry()
        return reg.get(self.llm_profile_name)


settings = Settings()
