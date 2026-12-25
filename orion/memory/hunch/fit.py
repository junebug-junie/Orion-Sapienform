"""How much card memory and disk the trial needs, worked out from the published configs. No torch.

These are sums, not measurements. Nothing here has been on a card.
"""
from __future__ import annotations

from typing import Any

GIB = 1024 ** 3
CARD_GIB = 32.0
DECODER = {"hidden": 4096, "layers": 36, "mlp": 12288, "heads": 32, "kv_heads": 8, "head_dim": 128,
           "vocab": 151936, "tied": False}
ENCODER = {"hidden": 2560, "layers": 36, "mlp": 9728, "heads": 32, "kv_heads": 8, "head_dim": 128,
           "vocab": 151665, "tied": True}
MEMORY = {"embedding_dim": 2560, "output_dim": 4096, "num_memories": 16, "num_cross_attn_layers": 2}
CUDA_CONTEXT_GIB = 0.8     # guess: driver context and kernels
SCRATCH_GIB = 2.0          # guess: allocator slack and work space
# Bytes on disk, read from the Hugging Face file lists on 2026-12-25.
DISK_BYTES = {
    "Qwen/Qwen3-8B": 16_381_517_336 + 11_422_654,
    "Qwen/Qwen3-Embedding-4B": 8_043_592_088 + 11_422_947,
    "BAAI/bge-large-en-v1.5": 1_340_616_616,
    "BAAI/bge-reranker-v2-m3": 2_271_071_852 + 22_167_344,
    "memorilla/Memorilla-Qwen3-8B (pv4 folder)": 388_258_057,
    "memorilla/Memorilla-Data (pv4 test only)": 6_595_127 + 30_720_088 + 1_112 + 21_693_528,
    "docker image orion-hunch-trial (built on athena, 2026-12-25)": 6_840_000_000,
}


def qwen3_params(c: dict[str, Any]) -> int:
    h, d = c["hidden"], c["head_dim"]
    attn = h * c["heads"] * d * 2 + h * c["kv_heads"] * d * 2 + 2 * d   # q, o; k, v; the two head norms
    layer = attn + 3 * h * c["mlp"] + 2 * h
    return c["vocab"] * h * (1 if c["tied"] else 2) + c["layers"] * layer + h


def memory_params(c: dict[str, Any]) -> int:
    d = c["embedding_dim"]
    attn = 4 * d * d + 4 * d
    ffn = (d * 4 * d + 4 * d) + (4 * d * d + d)
    block = attn + ffn + 4 * d
    return (c["num_memories"] * d + attn + 2 * d + 2 * d + c["num_cross_attn_layers"] * block + 2 * d
            + d * c["output_dim"] + c["output_dim"])


def kv_bytes(c: dict[str, Any], tokens: int, batch: int, width: int = 2) -> int:
    return 2 * c["layers"] * c["kv_heads"] * c["head_dim"] * tokens * batch * width


def estimate(tokens: int = 2048, batch: int = 1) -> dict[str, Any]:
    """Encoder and decoder are never on the card together, so the peak is the larger step."""
    decoder = qwen3_params(DECODER) * 2
    encoder = qwen3_params(ENCODER) * 2
    memory = memory_params(MEMORY) * 4      # float32 on purpose
    kv = kv_bytes(DECODER, tokens, batch)
    extra = (CUDA_CONTEXT_GIB + SCRATCH_GIB) * GIB
    steps = {"embed": encoder + kv_bytes(ENCODER, tokens, 1) + extra, "look": memory + extra,
             "say": decoder + memory + kv + extra}
    peak = max(steps.values()) / GIB
    return {"steps_gib": {k: round(v / GIB, 1) for k, v in steps.items()}, "peak_gib": round(peak, 1),
            "card_gib": CARD_GIB, "fits_one_card_on_paper": peak < CARD_GIB * 0.9,
            "disk_gb": round(sum(DISK_BYTES.values()) / 1e9, 1), "measured": False}
