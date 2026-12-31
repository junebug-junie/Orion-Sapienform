"""The id of one guess. It comes from the run and the thing, so a run that restarts places nothing twice."""
from __future__ import annotations

import hashlib


def expectation_id(run_id: str, item_key: str, with_picture: bool) -> str:
    return "exp_" + hashlib.sha256(f"{run_id}|{item_key}|{'p' if with_picture else 'n'}".encode()).hexdigest()[:24]
