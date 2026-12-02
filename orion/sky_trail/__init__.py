"""The Inner Sky trail resolver: a sky ref in, a plain-words dossier out (spec 2026-11-29-inner-sky-ask-orion).

One registry, two callers: the Hub route ``GET /api/inner-sky/explain`` (SQLAlchemy engine) and Orion's
``dig sky <ref>`` (``ReadOnlyPsql`` as orion_readonly). Both read the same relations (``relations.rel``), so
both get the same answer, and both pass through the same blind filter (``blind.py``).
"""

from orion.sky_trail.refs import SkyRef, SkyRefError, SkyRefUnknown, parse_sky_ref
from orion.sky_trail.resolve import resolve

__all__ = ["SkyRef", "SkyRefError", "SkyRefUnknown", "parse_sky_ref", "resolve"]
