"""The draw: which runs go without the feed.

The feed is the section "What your other organs lived since your last run". Starts are taken in blocks of eight inside one kind
of run. A fixed number in each block goes without it. The places are random, so nobody can say which start is next.
"""
from __future__ import annotations

import random
from typing import Optional, Sequence

BLOCK = 8
LOSSES = 2      # of each eight: about 1 run in 4 (Juniper agreed, 2026-12-30)
FEED = "feed"


def next_loss(block_so_far: Sequence[bool], losses: int = LOSSES, rng: Optional[random.Random] = None) -> bool:
    """Whether the next start of this block goes without the feed. ``block_so_far``: whether each earlier start of it did.

    Picking one of the unused places at random, each time, gives every order of the eight the same chance. So no order is
    written down before it is used."""
    if not 0 < losses < BLOCK:
        raise ValueError(f"{losses} of {BLOCK} is not a test")
    left, places = losses - sum(block_so_far), BLOCK - len(block_so_far)
    if places <= 0:
        raise ValueError("the block is full")
    if not 0 <= left <= places:
        raise ValueError("this block was not drawn at this rate")
    return (rng or random.SystemRandom()).randrange(places) < left
