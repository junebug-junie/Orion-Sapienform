from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.settings import settings
from app.storage.ddl import MISSING_PRIVILEGES_SQL, privilege_pairs
from app.storage.pg import pg_conn

logger = logging.getLogger("orion-exo-exploration.health")

router = APIRouter(tags=["health"])


@router.get("/healthz")
def healthz():
    return {"ok": True, "service": settings.service_name, "version": settings.service_version}


@router.get("/readyz")
def readyz():
    try:
        with pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT current_user")
                (role,) = cur.fetchone()
                # D1 patch 2: a limited role that lost a grant (or a missing table) shows up here by name,
                # instead of only as a permission error deep in a crawl.
                cur.execute(MISSING_PRIVILEGES_SQL, privilege_pairs())
                missing = [f"{p} on {t}" for t, p in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001 -- readiness must report, never 500
        logger.warning("exo_exploration_readyz_pg_unreachable err=%s", exc)
        return JSONResponse(status_code=503, content={"ok": False, "postgres": "unreachable", "error": str(exc)[:200]})
    if missing:
        logger.warning("exo_exploration_readyz_missing_privileges role=%s missing=%s", role, missing)
        return JSONResponse(status_code=503, content={"ok": False, "postgres": "reachable", "role": role,
                                                      "missing_privileges": missing})
    return {"ok": True, "postgres": "reachable", "role": role}
