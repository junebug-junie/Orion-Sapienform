"""Needs torch, transformers and the pinned Memorilla clone (MEMORILLA_SRC). CI provides all three."""
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
SRC = os.environ.get("MEMORILLA_SRC", "")
if not SRC:
    pytest.skip("MEMORILLA_SRC is not set", allow_module_level=True)

from orion.memory.hunch import days, port, port_check, tiny  # noqa: E402
from orion.memory.hunch.run import run_arms  # noqa: E402


@pytest.fixture(scope="module")
def up():
    return port.load_upstream(SRC)


@pytest.fixture()
def memory(up):
    torch.manual_seed(3)
    return up.memory.MemoryModule(embedding_dim=32, output_dim=24, num_memories=16, num_heads=4).eval()


def test_a_changed_clone_is_refused(tmp_path):
    for name in port.SHA256:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((Path(SRC) / name).read_bytes())
    (tmp_path / "memorilla/memory.py").open("a").write("\n# changed\n")
    with pytest.raises(ValueError, match="memory.py is not the version"):
        port.load_upstream(tmp_path)


def test_look_gives_the_authors_own_memory_tokens(memory):
    docs, q = torch.randn(9, 32), torch.randn(32)
    share, tokens = port.look(memory, docs, q)
    with torch.inference_mode():
        theirs = memory(docs[None], torch.zeros(1, 9, dtype=torch.bool), q[None])[0]
    assert torch.allclose(tokens, theirs, atol=1e-5)
    assert share.shape == (9,) and share.sum().item() == pytest.approx(1.0, abs=1e-5) and (share > 0).all()


def test_memorilla_knows_nothing_about_order(memory):
    """Shuffle the messages: same memory, and the shares move with the messages. So "before" and "after"
    must always come from the originals."""
    docs, q, mix = torch.randn(12, 32), torch.randn(32), torch.randperm(12)
    share, tokens = port.look(memory, docs, q)
    share2, tokens2 = port.look(memory, docs[mix], q)
    assert torch.allclose(tokens, tokens2, atol=1e-5) and torch.allclose(share[mix], share2, atol=1e-6)


def _decoder(up):
    return tiny.loaders(up, ["one two three four"]).decoder()


def test_the_decoder_runs_in_float16_and_the_memory_reaches_it(up):
    dec = _decoder(up)
    assert dec.model.dtype == torch.float16
    seen = []
    dec.model.model.layers[0].register_forward_pre_hook(lambda m, a, k: seen.append(a[0] if a else k["hidden_states"]),
                                                        with_kwargs=True)
    tokens = torch.arange(16 * tiny.WIDTH, dtype=torch.float32).reshape(16, tiny.WIDTH) / 100
    dec.say("one two", tokens, max_new_tokens=1)
    assert seen[0].dtype == torch.float16
    # Close, not equal: the authors add a difference onto the placeholder, which rounds in float16.
    rows = seen[0][0].float()
    assert all((rows - t).abs().max(dim=1).values.min() < 0.01 for t in tokens)


def test_blind_asks_the_same_question_without_a_memory_slot(up, monkeypatch):
    dec = _decoder(up)
    asked = []
    real = dec.up.data.apply_chat_template
    monkeypatch.setattr(dec.up.data, "apply_chat_template",
                        lambda t, m, add_generation_prompt: asked.append(m) or real(t, m, add_generation_prompt))
    dec.say("one two", None, max_new_tokens=1)
    dec.say("one two", torch.zeros(16, tiny.WIDTH), max_new_tokens=1)
    blind, full = asked
    assert blind[1] == full[1] and "Memory" not in blind[0]["content"]
    assert full[0]["content"].count("<|memory|>") == 16


def test_a_value_too_big_for_float16_stops_the_run(up):
    dec = _decoder(up)
    dec.model.model.layers[1].mlp.forward = lambda x: x * 1e6      # past 65504, the float16 limit
    with pytest.raises(port.Float16Overflow, match="layer 1"):
        dec.say("one two three", None)


def test_the_whole_path_runs_and_every_proposal_is_a_real_earlier_message(up):
    docs, probes = days.build_invented()
    rows = run_arms(docs, probes[:4], {}, tiny.loaders(up, [d["text"] for d in docs]))
    ids = {d["id"] for d in docs}
    assert [r["probe"] for r in rows] == [p["id"] for p in probes[:4]]
    for r in rows:
        assert set(r["arms"]) == {"recall", "embed_bge", "embed_qwen", "look", "say", "say_blind"}
        assert all(set(found) <= ids for found in r["arms"].values())


def test_an_empty_answer_proposes_nothing(up):
    docs, probes = days.build_invented()
    load = tiny.loaders(up, [d["text"] for d in docs])
    silent = type("Silent", (), {"say": lambda self, q, t: "" if t is not None else "bread"})()
    load.decoder = lambda: silent
    row = run_arms(docs, probes[:1], {}, load)[0]
    assert row["arms"]["say"] == [] and len(row["arms"]["say_blind"]) == 10


class _FakeQwen:
    """Unit vector per known word, so a right answer lands on the right choice."""

    def many(self, texts):
        return np.stack([np.eye(4, dtype=np.float32)[hash_of(t)] for t in texts])


def hash_of(text):
    return {"q": 0, "right": 1, "wrong": 2}.get(text.split()[0], 3)


@pytest.mark.parametrize("helps,theirs,want", [(True, 0, True), (False, 0, False), (True, 3, False)])
def test_port_check_passes_only_when_vectors_match_and_memory_helps(helps, theirs, want):
    rows = [{"question": "q", "answer": "right", "choices": ["wrong", "right", ""], "collection_id": i % 30}
            for i in range(90)]

    class Dec:
        def say(self, q, tokens, **_):
            return "right" if helps and tokens is not None else "wrong"

    got = port_check.check(rows, np.eye(4, dtype=np.float16)[[theirs] * 90], {i: None for i in range(30)},
                           load_qwen=_FakeQwen, look=lambda d, q: (None, "tokens"), load_decoder=Dec, system="s")
    assert got["ok"] is want
