"""Real chats have no answer key, so a local model judges the proposals, blind to which search made them."""
from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

from orion.memory.hunch.score import K, SEED

PROMPT = """Two messages from the same person, the earlier one first.

Earlier message:
{earlier}

New message:
{new}

Would a friend who remembered the earlier message be right to say "this reminds me of that"?
Say YES only if the new message goes back to the same matter, or is clearly the same kind of situation
again. Sharing a word, a mood or a general subject is NO.
Answer with one word, YES or NO."""
MAX_TOKENS = 4


def pooled_pairs(ranks: Sequence[Mapping[str, Any]], seed: int = SEED) -> list[tuple[str, str]]:
    """Every (probe, message) any arm put in its first K, once, shuffled. The arm is not in it."""
    pairs = sorted({(r["probe"], d) for r in ranks for ids in r["arms"].values() for d in ids[:K]})
    random.Random(seed).shuffle(pairs)
    return pairs


def known_pairs(probes: Sequence[Mapping[str, Any]], ranks: Sequence[Mapping[str, Any]],
                seed: int = SEED) -> list[tuple[str, str, bool]]:
    """Invented pairs with a known answer: for each probe one true message, and one that some search put in
    its first K although it is from another thread. A random wrong message would be far too easy to reject."""
    rng = random.Random(seed)
    found = {r["probe"]: sorted({d for ids in r["arms"].values() for d in ids[:K]}) for r in ranks}
    out = []
    for p in probes:
        wrong = [d for d in found.get(p["id"], []) if d not in p["gold"]]
        if p["gold"] and wrong:
            out += [(p["id"], rng.choice(p["gold"]), True), (p["id"], rng.choice(wrong), False)]
    rng.shuffle(out)
    return out


def body(new: str, earlier: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": PROMPT.format(new=new, earlier=earlier)}],
            "max_tokens": MAX_TOKENS, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}


def parse(reply: Mapping[str, Any]) -> bool | None:
    """True, False, or None when the model did not answer the question. None is never read as NO."""
    try:
        text = str(reply["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return None
    words = text.strip().strip(".!*\"' ").upper().split()
    return {"YES": True, "NO": False}.get(words[0].strip(".,!*")) if words else None


def accuracy(truth: Sequence[bool], said: Sequence[bool | None]) -> dict[str, float]:
    """The hit rate on YES pairs, on NO pairs, and their mean. No answer counts as wrong."""
    rates = []
    for want in (True, False):
        got = [s is want for t, s in zip(truth, said, strict=True) if t is want]
        rates.append(sum(got) / len(got) if got else 0.0)
    return {"yes_right": rates[0], "no_right": rates[1], "balanced_accuracy": sum(rates) / 2}


def judged_scores(ranks: Sequence[Mapping[str, Any]], labels: Mapping[tuple[str, str], bool | None],
                  ) -> tuple[dict[str, list[float]], list[str]]:
    """Per arm, per probe: the share of its K places filled with a true reminder. A probe with any
    unanswered pair is dropped for every arm. Returns the clusters of the probes that were kept."""
    scores: dict[str, list[float]] = {}
    kept: list[str] = []
    for r in ranks:
        if any(labels.get((r["probe"], d)) is None for ids in r["arms"].values() for d in ids[:K]):
            continue
        kept.append(r["cluster"])
        for arm, ids in r["arms"].items():
            scores.setdefault(arm, []).append(sum(bool(labels[(r["probe"], d)]) for d in ids[:K]) / K)
    return scores, kept
