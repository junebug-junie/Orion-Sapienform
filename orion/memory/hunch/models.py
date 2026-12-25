"""The local models around the hunch: two embedders and recall's reranker. Loaded from disk, never a service."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from orion.memory.hunch.port import watch_overflow

BATCH = 16


class Embedder:
    """Unit vectors. ``pool="mean"`` is how orion-vector-host runs bge-large; ``pool="last"`` is Qwen3-Embedding."""

    def __init__(self, model: Any, tokenizer: Any, pool: str) -> None:
        if pool not in ("mean", "last"):
            raise ValueError(pool)
        self.model, self.tokenizer, self.pool = model.eval(), tokenizer, pool
        self._seen: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls, path: str, pool: str, device: str, dtype: torch.dtype) -> "Embedder":
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(path, torch_dtype=dtype).to(device)
        if dtype == torch.float16:
            watch_overflow(model.layers)
        return cls(model, AutoTokenizer.from_pretrained(path), pool)

    @torch.inference_mode()
    def many(self, texts: Sequence[str]) -> np.ndarray:
        limit = min(int(getattr(self.tokenizer, "model_max_length", 512)), 512 if self.pool == "mean" else 8192)
        self.tokenizer.padding_side = "right"
        out = []
        for start in range(0, len(texts), BATCH):
            batch = self.tokenizer(list(texts[start:start + BATCH]), return_tensors="pt", padding=True,
                                   truncation=True, max_length=limit).to(self.model.device)
            hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
            mask = batch["attention_mask"]
            if self.pool == "mean":
                pooled = (hidden * mask[..., None]).sum(1).float() / mask.sum(1, keepdim=True)
            else:
                pooled = hidden[torch.arange(len(hidden)), mask.sum(1) - 1].float()
            if not bool(torch.isfinite(pooled).all()):
                raise FloatingPointError("an embedding is not a finite number; the run is void")
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def one(self, text: str) -> np.ndarray:
        if text not in self._seen:
            self._seen[text] = self.many([text])[0]
        return self._seen[text]


class Reranker:
    """bge-reranker-v2-m3 as orion-vector-host runs it: raw logits, 512 tokens."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model, self.tokenizer = model.eval(), tokenizer

    @classmethod
    def load(cls, path: str, device: str, dtype: torch.dtype) -> "Reranker":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=dtype).to(device)
        return cls(model, AutoTokenizer.from_pretrained(path))

    @torch.inference_mode()
    def __call__(self, query: str, docs: list[str]) -> list[float]:
        batch = self.tokenizer([query] * len(docs), docs, return_tensors="pt", padding=True, truncation=True,
                               max_length=512).to(self.model.device)
        return self.model(**batch).logits.view(-1).float().cpu().tolist()

