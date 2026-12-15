"""Mind atlas reducer. Patch 2 of docs/superpowers/specs/2026-12-10-mind-atlas-design.md.

Turns stored rows into contacts, concepts, and measures. The picture and Orion's
now read come in later patches. Nothing here decides for Orion.
"""

from orion.mind_atlas.reduce import build_window
from orion.mind_atlas.replay import replay_rollups

__all__ = ["build_window", "replay_rollups"]
