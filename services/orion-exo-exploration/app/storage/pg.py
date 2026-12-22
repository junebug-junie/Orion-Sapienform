from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator

import psycopg2

from app.settings import settings


logger = logging.getLogger("orion-exo-exploration.pg")

APPLICATION_NAME = "orion-exo-exploration"


@contextmanager
def pg_conn() -> Generator[psycopg2.extensions.connection, None, None]:
    dsn = settings.exo_exploration_pg_dsn.strip()
    if not dsn:
        # No superuser fallback (D1 patch 2): the service runs as orion_exo_exploration only.
        raise RuntimeError(
            "EXO_EXPLORATION_PG_DSN is not set. It must be "
            "postgresql://orion_exo_exploration:<password>@orion-athena-sql-db:5432/conjourney"
        )
    # application_name = the service directory name: pg_stat_activity then says which service a backend
    # belongs to, and scripts/check_postgres_live_drift.py checks that it logs in as the registry's
    # current_role (PR #4838, Orion round 2). A keyword argument, so it overrides any DSN value.
    conn = psycopg2.connect(dsn, application_name=APPLICATION_NAME)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
