"""``dig sky <ref>``: open one thing Juniper clicked on the Inner Sky (a ``> sky:`` line in chat).

The same resolver as the Hub's ``GET /api/inner-sky/explain`` (``orion.sky_trail.resolve``), run through
ReadOnlyPsql as orion_readonly. Every hop it prints is a ref, so Orion can keep walking. Writes no
``experience_use`` row: a pasted ref was never shown by ``GET /temporal-self/now``; the dig log records the run.
"""

from __future__ import annotations

from typing import Any

from orion.schemas.sky_dossier import SkyDossierV1


class SkyDigError(Exception):
    pass


def parse_args(args: list[str]) -> str:
    """``sky <ref>`` or ``sky corr <id>`` (same as ``sky corr:<id>``)."""
    if len(args) == 2 and args[0] == "corr":
        return f"corr:{args[1]}"
    if len(args) == 1:
        return args[0]
    raise SkyDigError("usage: sky <ref>   (experience:<id>, review_brief:<id>, rb:<pr>:<hex>, personality_choice:<id>, cite:<id>, corr:<id>, organ:<name>, "
                      "arc:<id>, service:<id>, link:<a>-><b>)   or: sky corr <correlation id>")


def open_ref(ref: str, runner: Any = None) -> SkyDossierV1:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql
    from orion.sky_trail import SkyRefError, SkyRefUnknown, resolve
    from orion.sky_trail.db import PsqlDb, SkyDbError

    try:
        return resolve(ref, PsqlDb(runner or ReadOnlyPsql(timeout_sec=60.0)))
    except (SkyRefError, SkyRefUnknown) as exc:
        raise SkyDigError(str(exc)) from exc
    except SkyDbError as exc:
        raise SkyDigError(f"database read failed: {exc}") from exc
