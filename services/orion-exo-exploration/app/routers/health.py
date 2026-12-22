from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.settings import settings
from app.storage.ddl import MISSING_OBJECTS_SQL, MISSING_PRIVILEGES_SQL, object_names, privilege_pairs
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
                cur.execute("SELECT current_user, (SELECT rolsuper FROM pg_roles WHERE rolname = current_user)")
                role, superuser = cur.fetchone()
                # D1 patch 2: a limited role that lost a grant (or a missing table) shows up here by name,
                # instead of only as a permission error deep in a crawl.
                cur.execute(MISSING_OBJECTS_SQL, (object_names(),))
                missing_objects = [r[0] for r in cur.fetchall()]
                cur.execute(MISSING_PRIVILEGES_SQL, privilege_pairs())
                missing_privileges = [f"{p} on {t}" for t, p in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001 -- readiness must report, never 500
        logger.warning("exo_exploration_readyz_pg_unreachable err=%s", exc)
        return JSONResponse(status_code=503, content={"ok": False, "postgres": "unreachable", "error": str(exc)[:200]})
    if superuser:
        # D1: this service must log in as orion_exo_exploration. A superuser login means the DSN was rolled back
        # (or never swapped); readyz is the durable place a smoke or Orion can read that, not a session sample.
        logger.warning("exo_exploration_readyz_superuser_login role=%s", role)
        return JSONResponse(status_code=503, content={"ok": False, "postgres": "reachable", "role": role,
                                                      "superuser": True,
                                                      "error": "logged in as a superuser, not orion_exo_exploration"})
    if missing_objects or missing_privileges:
        # Two different repairs: a missing table/index needs a migration (the role cannot create it);
        # a lost privilege needs the role SQL re-applied.
        logger.warning("exo_exploration_readyz_not_ready role=%s missing_objects=%s missing_privileges=%s",
                       role, missing_objects, missing_privileges)
        return JSONResponse(status_code=503, content={"ok": False, "postgres": "reachable", "role": role,
                                                      "missing_objects": missing_objects,
                                                      "missing_privileges": missing_privileges})
    return {"ok": True, "postgres": "reachable", "role": role}
