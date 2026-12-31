from __future__ import annotations

import sys
from pathlib import Path

# CI and local: make "import app..." work when pytest runs from this service
# dir, and "import orion..." resolve to this checkout's shared package.
_SERVICE = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[3]
for p in (_SERVICE, _REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
