from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, AliasChoices

BackendType = Literal["ollama", "vllm", "brain", "llamacpp", "strata", "lapilli"]


class GPUConfig(BaseModel):
    num_gpus: int = Field(..., description="How many GPUs this profile expects")
    tensor_parallel_size: int = Field(1, description="Doc-only for llamacpp")
    device_ids: Optional[List[int]] = Field(default=None)

    max_model_len: Optional[int] = None
    max_batch_tokens: Optional[int] = None
    max_concurrent_requests: Optional[int] = None
    gpu_memory_fraction: Optional[float] = None


class LlamaCppConfig(BaseModel):
    # avoid protected namespace warnings on fields like model_root
    model_config = ConfigDict(protected_namespaces=())

    model_root: str = Field("/models/gguf")

    # Canonical names (what code should use)
    repo_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("repo_id", "hf_repo_id"),
        description="HuggingFace repo id",
    )
    filename: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("filename", "hf_filename"),
        description="GGUF filename in repo",
    )
    mmproj_filename: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("mmproj_filename", "hf_mmproj_filename"),
        description="Multimodal projector GGUF filename (llama-server --mmproj)",
    )
    mmproj_repo_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("mmproj_repo_id", "hf_mmproj_repo_id"),
        description="HF repo for mmproj; defaults to repo_id when omitted",
    )
    draft_filename: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("draft_filename", "hf_draft_filename"),
        description="Draft GGUF filename for llama-server speculative decoding (--model-draft)",
    )
    draft_repo_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("draft_repo_id", "hf_draft_repo_id"),
        description="HF repo for draft GGUF; defaults to repo_id when omitted",
    )
    # Qwen3.8-Flash-Next / "qwen4exp" architecture (ggml-org/llama.cpp#27742, merged
    # 2026-08-27): the model's PLE/n-gram embedding table ships as a GGUF file separate
    # from the main weights and is loaded via --model-ngram, kept off GPU VRAM by design
    # (random-access lookup table, not compute). Independent of the draft_*/spec_type
    # speculative-decoding fields above -- this is a second required model file for one
    # specific architecture, not a drafter.
    ngram_filename: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("ngram_filename", "hf_ngram_filename"),
        description="PLE/n-gram table GGUF filename for llama-server (--model-ngram)",
    )
    ngram_repo_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("ngram_repo_id", "hf_ngram_repo_id"),
        description="HF repo for the ngram table GGUF; defaults to repo_id when omitted",
    )
    ngram_load_mode: Optional[Literal["resident", "read"]] = Field(
        default=None,
        description="llama-server --ngram-load-mode: 'resident' keeps the table in RAM, "
        "'read' reads rows on demand (e.g. via mmap from SSD)",
    )
    # DeepSeek-V4.1-Flash (JigSawPT dsv41-porte fork): expert streaming + Engram mmap.
    # Upstream llama.cpp (including Circe's server-cuda-b10398) does NOT advertise these.
    moe_stream: Optional[bool] = Field(
        default=None,
        description="Enable MoE expert streaming (--moe-stream). Required for V4.1 Engram GGUFs "
        "on the dsv41-porte fork; ignored when the binary lacks the flag.",
    )
    moe_stream_cache: Optional[int] = Field(
        default=None,
        description="VRAM expert-stream cache size in GiB (--moe-stream-cache). Fork minimum 18.",
    )
    moe_stream_l2: Optional[int] = Field(
        default=None,
        description="Pinned host RAM tier for experts in GiB (--moe-stream-l2).",
    )
    moe_stream_io_threads: Optional[int] = Field(
        default=None,
        description="Expert-stream I/O threads (--moe-stream-io-threads).",
    )
    override_tensor: Optional[str] = Field(
        default=None,
        description="llama-server --override-tensor / -ot value (comma-separated "
        "tensor-name-pattern=buffer-type entries).",
    )
    n_gpu_layers_draft: Optional[int] = Field(
        default=None,
        description="Draft model GPU offload layers (--n-gpu-layers-draft)",
    )
    draft_min: Optional[int] = Field(
        default=None,
        description="Minimum draft tokens before verify (--draft-min); classic small-LM "
        "draft path only (spec_type unset / 'draft-simple'). Ignored for block-drafting "
        "spec_type values (draft-dflash/draft-dspark/draft-mtp), which are tuned by "
        "spec_draft_n_max instead -- see docs/speculative.md.",
    )
    draft_max: Optional[int] = Field(
        default=None,
        description="Maximum draft tokens per speculation step (--draft-max); same "
        "classic-path-only scope as draft_min.",
    )
    # llama-server --spec-type (ggml-org/llama.cpp PR #22105 / docs/speculative.md).
    # Selects the speculative-decoding drafter type. Block-drafting types (draft-dflash,
    # draft-dspark, draft-mtp) still use draft_filename/draft_repo_id -> --model-draft for
    # the draft GGUF path, but replace draft_min/draft_max tuning with spec_draft_n_max.
    # List transcribed from docs/speculative.md as of the DFlash merge (2026-06-28) --
    # extend if upstream adds a new type and append_flag starts logging an unexpected skip.
    spec_type: Optional[
        Literal[
            "none",
            "draft-simple",
            "draft-eagle3",
            "draft-dflash",
            "draft-dspark",
            "draft-mtp",
            "ngram-cache",
            "ngram-simple",
            "ngram-map-k",
            "ngram-map-k4v",
            "ngram-mod",
        ]
    ] = Field(default=None, description="llama-server --spec-type")
    spec_draft_n_max: Optional[int] = Field(
        default=None,
        description="llama-server --spec-draft-n-max; server clamps this to the draft "
        "model's trained block size (e.g. 16 for a DFlash drafter with block_size=16).",
    )

    # Which llama-server binary inside the image runs this profile. None/"stock" = the image's
    # own /app/llama-server (upstream llama.cpp). "prism" = PrismML's fork at /app/prism/
    # (Dockerfile.prism), required for Ternary-Bonsai PQ2_0 GGUFs: stock llama.cpp rejects or
    # garbles them. Per profile, not per image, so the agent-gpu2 seat rolls back from Bonsai to
    # the Q4 27B by reordering config/gpu_pool.yaml launch.profiles alone (GPU pool stage 7.2).
    # Fails closed: a "prism" profile on an image without the fork refuses to boot.
    server_build: Optional[Literal["stock", "prism"]] = None

    # llama.cpp host-RAM prompt cache, the llama.cpp #27148 mitigation knobs (stage 7 spec D2).
    # Unset = the binary's defaults (8192 MiB, idle slots saved). cache_ram_mib 0 -> --cache-ram 0
    # disables the RAM cache; cache_idle_slots false -> --no-cache-idle-slots. Set only if the
    # bleed canary reproduces (Juniper 2026-10-01: then on every multi-slot lane). Only false is the
    # mitigation; true emits --cache-idle-slots, which some builds lack (then the boot refuses).
    cache_ram_mib: Optional[int] = None
    cache_idle_slots: Optional[bool] = None

    host: str = "0.0.0.0"
    port: int = 8080
    ctx_size: int = 8192
    n_gpu_layers: int = 80
    threads: int = 16
    n_parallel: int = 2
    batch_size: int = 512
    ubatch_size: Optional[int] = None
    image_min_tokens: Optional[int] = None
    image_max_tokens: Optional[int] = None

    reasoning: Optional[Literal["on", "off", "auto"]] = None
    reasoning_format: Optional[Literal["none", "deepseek", "deepseek-legacy", "auto"]] = None
    # llama-server --reasoning-budget (use 0 to disable Qwen3-style thinking; complements chat_template_kwargs)
    reasoning_budget: Optional[int] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    # llama-server --chat-template-file: replaces the GGUF's embedded template. A relative path is
    # resolved against the directory holding llm_profiles.yaml (/app/config, baked into the image).
    # Fails closed: a missing file or a binary without the flag refuses to boot.
    chat_template_file: Optional[str] = None

    flash_attn: Optional[Literal["on", "off", "auto"]] = None
    rope_scaling: Optional[Literal["none", "linear", "yarn"]] = None
    rope_scale: Optional[float] = None
    yarn_orig_ctx: Optional[int] = None
    no_context_shift: Optional[bool] = None
    split_mode: Optional[Literal["none", "layer", "row"]] = None
    tensor_split: Optional[str] = None

    n_predict: Optional[int] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None


class LLMProfile(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    display_name: Optional[str] = None
    task_type: Literal["chat", "analysis", "tools", "embeddings", "multimodal"] = "chat"

    backend: BackendType
    model_id: str

    supports_tools: bool = False
    supports_embeddings: bool = False
    supports_vision: bool = False

    gpu: GPUConfig
    llamacpp: Optional[LlamaCppConfig] = None

    preferred_verbs: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


class LLMProfileRegistry(BaseModel):
    profiles: Dict[str, LLMProfile] = {}

    def get(self, name: str) -> LLMProfile:
        try:
            return self.profiles[name]
        except KeyError:
            raise KeyError(f"LLM profile '{name}' not found in registry")
