"""Re-bind ``app`` to ``services/orion-mind`` before each test (other suites overwrite ``app``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_guard_path = Path(__file__).resolve().parent / "_mind_import_guard.py"
_spec = importlib.util.spec_from_file_location("_mind_guard_mod", _guard_path)
assert _spec and _spec.loader
_guard_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_guard_mod)
_guard_mod.ensure_orion_mind_app()

import pytest


@pytest.fixture(autouse=True)
def _mind_app_before_each_test() -> None:
    _guard_mod.ensure_orion_mind_app()
    yield


@pytest.fixture
def three_slots():
    """The slot rules at capacity, in scenarios written when Prime had 3 slots. The rules do not depend on the number."""
    from orion.prime.evals.slot_limit import slot_limit

    with slot_limit(3):
        yield
