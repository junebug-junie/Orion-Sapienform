"""Tiny random models with the real shapes of code, so the whole path runs on a CPU in seconds.

Random weights know nothing. A dry run proves the code runs; its scores mean nothing.
"""
from __future__ import annotations

from typing import Any

import torch

from orion.memory.hunch import port
from orion.memory.hunch.models import Embedder
from orion.memory.hunch.run import Loaders

WIDTH = 32
CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tokenizer(texts: list[str]) -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    split = pre_tokenizers.Whitespace()
    special = ["[UNK]", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    words = sorted({w for t in [*texts, port.ASK, "system user assistant Memory You are a helpful"]
                    for w, _ in split.pre_tokenize_str(t)})
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(special + words)}, unk_token="[UNK]"))
    core.pre_tokenizer = split
    tok = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", additional_special_tokens=["<|im_start|>"])
    tok.chat_template = CHAT
    return tok


def config(vocab: int) -> Any:
    from transformers import Qwen3Config

    return Qwen3Config(vocab_size=vocab, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024)


def loaders(up: Any, texts: list[str], dtype: torch.dtype = torch.float16) -> Loaders:
    from transformers import Qwen3ForCausalLM, Qwen3Model

    torch.manual_seed(7)
    vocab = len(tokenizer(texts)) + 8     # spare rows, as the published table has
    encoder = Qwen3Model(config(vocab)).to(dtype)
    plain = Qwen3Model(config(vocab))
    decoder = Qwen3ForCausalLM(config(vocab)).to(dtype)
    memory = up.memory.MemoryModule(embedding_dim=WIDTH, output_dim=WIDTH, num_memories=16, num_heads=4).eval()

    def rerank(query: str, docs: list[str]) -> list[float]:
        words = set(query.lower().split())
        return [float(len(words & set(d.lower().split()))) for d in docs]

    return Loaders(qwen=lambda: Embedder(encoder, tokenizer(texts), "last"),
                   bge=lambda: Embedder(plain, tokenizer(texts), "mean"), rerank=lambda: rerank,
                   memory=lambda: memory, decoder=lambda: port.Decoder(up, decoder, tokenizer(texts)))
