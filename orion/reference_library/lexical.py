"""Okapi BM25 for the reference shelf.

Same constants and token rules as recall's lived-memory scorer
(``services/orion-recall/app/lived_memory.py``: k1=1.2, b=0.75). That file
stays where it is. This copy scores the shelf only. A shelf score is not a
memory score.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

# Standard English function words (BM25 stopping), not a topic list.
# Kept in step with lived_memory.py. The parity test checks one sentence.
_STOPWORDS = frozenset(
    """a an the and or but if then so because as of at by for from in into on onto to with without
    about over under after before again also just only very really too not no yes ok okay
    i me my mine myself we us our ours you your yours he him his she her hers it its they them their
    this that these those there here what which who whom whose when where why how
    is am are was were be been being do does did doing have has had having will would shall should
    can could may might must let lets get got gonna wanna yeah haha lol oh hey hi hello thanks thank
    all any some each every more most other such own same than both few much many
    up down out off now still even ever like well one two""".split()
)
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’]*")


def tokenize(text: str) -> List[str]:
    out = []
    for raw in _TOKEN.findall(text or ""):
        tok = raw.lower().replace("’", "'")
        if tok.endswith("'s"):
            tok = tok[:-2]
        tok = tok.replace("'", "")
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.append(tok)
    return out


class BM25:
    """Okapi BM25 over a small in-memory corpus (k1=1.2, b=0.75)."""

    def __init__(self, docs: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.tfs)
        self.df = df
        self.idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens: Sequence[str], weights: Dict[str, float] | None = None) -> List[float]:
        weights = weights or {}
        qset = list(dict.fromkeys(query_tokens))
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for t in qset:
                f = tf.get(t)
                if not f:
                    continue
                norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1.0)))
                s += weights.get(t, 1.0) * self.idf.get(t, 0.0) * norm
            out.append(s)
        return out
