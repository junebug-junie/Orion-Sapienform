"""Mind atlas batches replace one window, and path enrichment stamps bus_tract once."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from orion.schemas.mind_atlas import MIND_ATLAS_BATCH_KIND, MIND_ATLAS_CHANNEL  # noqa: E402

from app.models.bus_tract import BusTractSQL  # noqa: E402
from app.models.mind_atlas import MindAtlasConceptSQL, MindAtlasContactSQL, MindAtlasWindowSQL  # noqa: E402
from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402

MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_mind_atlas_reducer_v1.sql"
START = datetime(2026, 12, 11, 2, 0, tzinfo=timezone.utc)


def _window():
    return {
        "schema_version": "mind.atlas.window.v1",
        "window_start": START.isoformat(),
        "window_end": (START + timedelta(hours=1)).isoformat(),
        "grain": "1h",
        "partial": False,
        "unattributed_share": 0.0,
        "rail_share": {"model_tokens": 3},
        "dark_rails": [{"rail": "embeddings_chroma", "producer": "vector-host", "note": "no row"}],
        "measures": {"lens": "tokens", "contact_q": 0.4},
        "contacts": [{
            "bucket_start": START.isoformat(),
            "grain": "1h",
            "rail": "model_call",
            "src_kind": "organ",
            "src": "hub",
            "dst_kind": "model",
            "dst": "claude",
            "count": 1,
            "work_tokens": 3,
            "work_gpu_sec": 0,
            "latency_mean_sec": None,
        }],
        "concepts": [{
            "concept_id": "ma:1h:t:0",
            "level": 0,
            "name_terms": "hub",
            "name_from": "members",
            "members": {"hub": 1.0},
            "mass": 3,
            "parent_ids": [],
            "event": "born",
        }],
    }


def test_route_and_subscribe_include_the_batch_channel():
    assert DEFAULT_ROUTE_MAP[MIND_ATLAS_BATCH_KIND] == "MindAtlasWindowSQL"
    env_example = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    route_line = next(line for line in env_example.splitlines() if line.startswith("SQL_WRITER_ROUTE_MAP_JSON="))
    assert json.loads(route_line.split("=", 1)[1])[MIND_ATLAS_BATCH_KIND] == "MindAtlasWindowSQL"
    assert MIND_ATLAS_CHANNEL in Settings.model_fields["sql_writer_subscribe_channels"].default
    channels = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=["orion:chat:history:log"]).effective_subscribe_channels
    assert MIND_ATLAS_CHANNEL in channels
    text = MIGRATION.read_text()
    assert text.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    assert "mind_atlas_contact" in text and "mind_atlas_window" in text and "mind_atlas_concept" in text
    assert "ix_mind_atlas_concept_window" not in text


def test_window_replace_is_idempotent_and_enrichment_stamps_once(monkeypatch):
    import app.mind_atlas_persist as persist

    engine = create_engine("sqlite://")
    MindAtlasWindowSQL.__table__.create(bind=engine)
    MindAtlasConceptSQL.__table__.create(bind=engine)
    MindAtlasContactSQL.__table__.create(bind=engine)
    BusTractSQL.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(persist, "get_session", lambda: Session())
    monkeypatch.setattr(persist, "remove_session", lambda: None)

    sess = Session()
    sess.add(BusTractSQL(
        correlation_id="cid",
        segment_started_at=START,
        ended_at=START + timedelta(seconds=2),
        closed_by="idle",
        steps=[{"organ": "hub", "channel": "orion:a", "offset_ms": 0}],
        step_count=2,
        organ_count=2,
        truncated=False,
    ))
    sess.commit()
    sess.close()

    payload = {"schema_version": MIND_ATLAS_BATCH_KIND, "batch_id": "b1", "node": "athena", "window": _window()}
    assert persist.write_mind_atlas_batch(payload) >= 1
    assert persist.write_mind_atlas_batch(payload) >= 1
    check = Session()
    assert check.query(MindAtlasWindowSQL).count() == 1
    assert check.query(MindAtlasConceptSQL).count() == 1
    assert check.query(MindAtlasContactSQL).count() == 1
    check.close()

    enrich = {
        "schema_version": MIND_ATLAS_BATCH_KIND,
        "batch_id": "b2",
        "node": "athena",
        "enrichment": {
            "schema_version": "mind.atlas.tract_enrichment.v1",
            "updates": [{
                "correlation_id": "cid",
                "segment_started_at": START.isoformat(),
                "calls": [{"call_id": "c", "model": "claude", "prompt_tokens": 1, "completion_tokens": 2, "holder": "hub"}],
                "gpu": [],
            }],
        },
    }
    assert persist.write_mind_atlas_batch(enrich) == 1
    assert persist.write_mind_atlas_batch(enrich) == 0
    check = Session()
    row = check.query(BusTractSQL).one()
    assert row.enriched_at is not None
    assert row.calls[0]["model"] == "claude"
    check.close()
