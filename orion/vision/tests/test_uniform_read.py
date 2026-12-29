"""Uniform or street clothes, from a stored crop vector (orion/vision/uniform_read.py)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from orion.vision import uniform_read as ur


def test_the_committed_text_side_matches_the_prompts_and_separates_the_two() -> None:
    raw = json.loads(ur.TEXT_VECTORS_PATH.read_text())
    assert raw["model_id"] == ur.UNIFORM_MODEL_ID and raw["prompt_hash"] == ur.prompt_hash()
    assert ur.uniform_score(raw["uniform"], ur.UNIFORM_MODEL_ID) > 0 > ur.uniform_score(
        raw["street_clothes"], ur.UNIFORM_MODEL_ID)


def test_new_text_vectors_mean_measuring_the_two_lines_again() -> None:
    """UNIFORM_WEARER_AT (-0.02) and STREET_WEARER_AT (-0.03) in the sql-writer's vision_person_model.py are plain
    numbers on the scale of exactly these vectors. If this fails you changed the vectors: run
    evals/run_uniform_veto_replay_eval.py, set both lines from the medians it prints, then update this."""
    raw = json.loads(ur.TEXT_VECTORS_PATH.read_text())
    got = hashlib.sha256(json.dumps([raw["uniform"], raw["street_clothes"]]).encode()).hexdigest()[:16]
    assert got == "e3af476558e15a01"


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
