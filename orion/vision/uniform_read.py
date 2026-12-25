"""Work uniform or street clothes: a person crop read from its stored SigLIP vector.

Design: docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md ("Uniform or street
clothes"). Juniper's "How could you tell?" reasons say it again and again: "wearing amazon
delivery outfit", "this guy is in street clothes and not a uniform".

Same shape as ``age_band.py``: the camera already stores an image vector for every person crop, the
text side is committed in ``uniform_text_vectors.json`` (``scripts/generate_uniform_text_vectors.py``),
so this module is pure numpy and loads no model.

It is used for one thing: a VETO in the person model (``vision_person_model.uniform_against``). Nothing
here names anyone. It cannot tell one uniform from another. Which people wear one is learned from
their own album, not written down here.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from orion.vision.age_band import AGE_BAND_MODEL_ID

# The stored vectors this read is valid for (the same ones the age read uses).
UNIFORM_MODEL_ID = AGE_BAND_MODEL_ID
UNIFORM_PROMPTS: Dict[str, Sequence[str]] = {
    "uniform": ("a person wearing a work uniform", "a delivery driver in uniform", "a mail carrier in uniform"),
    "street_clothes": ("a person wearing casual clothes", "a person in ordinary street clothes",
                       "a neighbor in everyday clothes"),
}
TEXT_VECTORS_PATH = Path(__file__).with_name("uniform_text_vectors.json")


def prompt_hash() -> str:
    return hashlib.sha256(json.dumps(UNIFORM_PROMPTS, sort_keys=True).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def direction() -> np.ndarray:
    """Unit "uniform" text vector minus unit "street clothes" text vector."""
    raw = json.loads(TEXT_VECTORS_PATH.read_text())
    if raw.get("model_id") != UNIFORM_MODEL_ID or raw.get("prompt_hash") != prompt_hash():
        raise ValueError(f"{TEXT_VECTORS_PATH.name} is stale: regenerate with scripts/generate_uniform_text_vectors.py")
    return np.asarray(raw["uniform"], dtype=np.float64) - np.asarray(raw["street_clothes"], dtype=np.float64)


def uniform_score(vec, model_id: Optional[str]) -> Optional[float]:
    """cos(crop, uniform) - cos(crop, street clothes). Higher = more like a uniform. None when the
    vector is not from ``UNIFORM_MODEL_ID``, has the wrong size, or is all zeros."""
    if model_id != UNIFORM_MODEL_ID or vec is None:
        return None
    d = direction()
    v = np.asarray(vec, dtype=np.float64)
    if v.shape != d.shape:
        return None
    n = float(np.linalg.norm(v))
    return float(v @ d) / n if n else None
