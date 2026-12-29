"""The map must not starve itself: from an empty memory, a few looks already teach routes."""
import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "evals" / "house_map_start.py"
_spec = importlib.util.spec_from_file_location("house_map_start", _PATH)
start = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(start)


def test_a_new_house_teaches_routes_from_the_first_roams():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(6, 64))
    for seed in range(5):
        *sure, taught, held = start.drive(centres, np.array([10.0, 5, 4, 3, 2, 1]), spread=0.05, warm=False, looks=160, seed=seed)
        assert sure[0] >= 0.7 and taught >= 0.6
        assert held <= 10  # not a new place for every look
