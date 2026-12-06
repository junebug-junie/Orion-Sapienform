from __future__ import annotations

import sys
from pathlib import Path

# CI and local: make `import app...` work when pytest is run from this service dir.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
