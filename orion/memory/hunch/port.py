"""Runs the released Memorilla memory on a card with no bfloat16. An adapter, not a copy.

Memorilla (https://github.com/snap-stanford/memorilla, Apache-2.0, Stanford SNAP) is imported from a
separate clone. Four of its files are used, and each is checked against the sha256 of the version that was
read (commit df90345). None of its code or weights is in this repo.

What differs from the authors' own path (memorilla/vllm.py):

- The memory module runs in float32, not bfloat16. It is small (about 0.8 GB), so it need not take the risk.
- The 8B decoder runs in float16. float16 cannot hold values above 65504, which bfloat16 can. Every layer is
  watched, and one bad value stops the run (``Float16Overflow``) instead of giving quiet nonsense.
- Plain transformers instead of vLLM, one question at a time.
- ``look`` is ours, not theirs. The authors only ever turn memory into an answer. We read how much attention
  each message got on the way, because a hunch has to name messages.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

LICENCE = "Apache-2.0"
COMMIT = "df90345"
SHA256 = {
    "memorilla/__init__.py": "02b4f18559749df78343455b752c2c515bc6a59b9396b5f55ff999d75fb8a5b0",
    "memorilla/memory.py": "07c5963d2dc100f148e4eb82b394ad043df43eb6ce047d65cef12fc4206c3395",
    "memorilla/llm.py": "04c32fddc63671da9c1410d1573a786392ff49a0f4ce9c4ece22ca9df5f06b68",
    "memorilla/data.py": "51ecd40acd88a318b16108fd33aeddcdff520438bb7c988d2663f16068dba596",
    "memorilla/utils.py": "ed4f4ef9e283663ad2e0d611c99534ef0f8b25f0ddfc3343d3349a0b82350fca",
    "memorilla/paths.py": "e1e38a450e348bb1726552ceec4d38fc7b1ab83f98b23dd607cdc96e456d6ba0",
    "memorilla/benchmarks.py": "4302da50594cabdcedf1c9f79e1f1ddae712c55c78a41035f06a963a0ee658ed",
}
ASK = ("\n\nWhich earlier moment from my past messages does this remind you of? "
       "Describe that one moment in a single sentence.")
SAY_TOKENS = 64


class Float16Overflow(FloatingPointError):
    """A layer produced a value float16 cannot hold. The run is void, not a loss."""


def load_upstream(src: str | Path) -> SimpleNamespace:
    src = Path(src).expanduser().resolve()
    for name, want in SHA256.items():
        got = hashlib.sha256((src / name).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{name} is not the version that was read (commit {COMMIT}): {got[:12]}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    mods = {n: importlib.import_module(f"memorilla.{n}") for n in ("memory", "llm", "data", "utils", "benchmarks")}
    loaded = Path(mods["memory"].__file__).resolve()
    if loaded != src / "memorilla" / "memory.py":
        raise ValueError(f"another copy of memorilla was imported: {loaded}")
    return SimpleNamespace(**mods)


def load_memory(up: SimpleNamespace, checkpoint: str | Path, device: str) -> Any:
    return up.memory.MemoryModule.from_pretrained(checkpoint).to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def look(memory: Any, docs: torch.Tensor, question: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(share of attention per doc ``[N]``, memory tokens ``[slots, hidden]``) for one question.

    The same steps as ``MemoryModule.forward``, asking each layer for its weights as well. The share is the
    plain mean over layers, heads and slots, and sums to 1. Fixed before any run; not tuned.
    """
    if not memory.supports_cache:
        raise ValueError("only the released shape (learned slots, no document self-attention) is supported")
    param = next(memory.parameters())
    docs = memory.doc_norm(docs.to(param)[None])
    q = question.to(param)[None, None]
    slots = memory.memory_queries.expand(1, -1, -1)
    asked, _ = memory.query_cond_attn(slots, q, q)
    slots = memory.query_cond_norm(slots + asked)
    shares = []
    for norm, attn, ffn_norm, ffn in zip(memory.cross_attn_norms, memory.cross_attn_layers, memory.ffn_norms,
                                         memory.ffn_layers, strict=True):
        got, weights = attn(norm(slots), docs, docs, need_weights=True, average_attn_weights=False)
        shares.append(weights[0].mean(dim=(0, 1)))
        slots = slots + got
        slots = slots + ffn(ffn_norm(slots))
    return torch.stack(shares).mean(0), memory.memory_projection(memory.layer_norm(slots))[0]


def watch_overflow(layers: Any) -> list[Any]:
    """Raise as soon as any of these layers gives a NaN or an infinity. Returns the hook handles."""
    def check(index: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if not bool(torch.isfinite(hidden).all()):
                raise Float16Overflow(f"layer {index} gave a value {hidden.dtype} cannot hold")
        return hook

    return [layer.register_forward_hook(check(i)) for i, layer in enumerate(layers)]


class Decoder:
    """The frozen 8B model in float16. ``tokens=None`` asks it the same thing with no memory at all."""

    def __init__(self, up: SimpleNamespace, model: Any, tokenizer: Any) -> None:
        self.up, self.model, self.tokenizer = up, model.eval(), tokenizer
        self.memory_id = up.utils.prepare_tokenizer(tokenizer)
        # The published table has spare rows past the tokenizer, so nothing is resized (training did resize).
        if self.memory_id >= model.get_input_embeddings().weight.shape[0]:
            raise ValueError("the decoder has no spare row for the memory token")
        watch_overflow(model.model.layers)

    @classmethod
    def load(cls, up: SimpleNamespace, path: str, device: str) -> "Decoder":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, attn_implementation="sdpa")
        return cls(up, model.to(device), AutoTokenizer.from_pretrained(path))

    @torch.inference_mode()
    def say(self, question: str, tokens: torch.Tensor | None, *, system: str | None = None, suffix: str = ASK,
            max_new_tokens: int = SAY_TOKENS) -> str:
        system = system or self.up.benchmarks.HELPFUL_PROMPT
        messages = self.up.data.build_messages(question, system, 0 if tokens is None else len(tokens), suffix)
        if tokens is None:
            messages[0]["content"] = system
        prompt = self.up.data.apply_chat_template(self.tokenizer, messages, add_generation_prompt=True)
        ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.model.device)
        embeds = self.model.get_input_embeddings()(ids)
        if tokens is not None:
            found = int((ids == self.memory_id).sum())
            if found != len(tokens):
                raise ValueError(f"{found} places in the prompt for {len(tokens)} memory tokens")
            embeds = self.up.llm.inject_memory(embeds, tokens[None].to(embeds.device), ids, self.memory_id)
        out = self.model.generate(inputs_embeds=embeds, attention_mask=torch.ones_like(ids), do_sample=False,
                                  temperature=None, top_p=None, top_k=None, max_new_tokens=max_new_tokens,
                                  pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
