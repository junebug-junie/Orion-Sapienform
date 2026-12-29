"""Tests run without a bus, a database, the Pi, the vision hosts or Kev: all are fakes."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("ORION_BUS_URL", "redis://127.0.0.1:6379/0")
os.environ.pop("POSTGRES_URI", None)

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)
