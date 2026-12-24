"""Uniform or street clothes, from a stored crop vector (orion/vision/uniform_read.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from orion.vision import uniform_read as ur


def test_the_committed_text_side_matches_the_prompts_and_separates_the_two() -> None:
    raw = json.loads(ur.TEXT_VECTORS_PATH.read_text())
    assert raw["model_id"] == ur.UNIFORM_MODEL_ID and raw["prompt_hash"] == ur.prompt_hash()
    assert ur.uniform_score(raw["uniform"], ur.UNIFORM_MODEL_ID) > 0 > ur.uniform_score(
        raw["street_clothes"], ur.UNIFORM_MODEL_ID)


def test_length_of_the_vector_does_not_matter() -> None:
    v = np.asarray(json.loads(ur.TEXT_VECTORS_PATH.read_text())["uniform"])
    assert ur.uniform_score(v * 7, ur.UNIFORM_MODEL_ID) == pytest.approx(ur.uniform_score(v, ur.UNIFORM_MODEL_ID))


def test_no_read_from_another_model_a_wrong_size_or_an_empty_vector() -> None:
    v = json.loads(ur.TEXT_VECTORS_PATH.read_text())["uniform"]
    assert ur.uniform_score(v, "google/siglip2-other") is None
    assert ur.uniform_score(v, None) is None
    assert ur.uniform_score(v[:10], ur.UNIFORM_MODEL_ID) is None
    assert ur.uniform_score(None, ur.UNIFORM_MODEL_ID) is None
    assert ur.uniform_score([0.0] * len(v), ur.UNIFORM_MODEL_ID) is None


def test_changed_prompts_without_new_vectors_are_refused(monkeypatch) -> None:
    ur.direction.cache_clear()
    monkeypatch.setitem(ur.UNIFORM_PROMPTS, "uniform", ("a person in a hat",))
    try:
        with pytest.raises(ValueError, match="stale"):
            ur.direction()
    finally:
        ur.direction.cache_clear()
