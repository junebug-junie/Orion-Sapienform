"""orion_want_event (issue #4693) shape gates: routed, subscribed, migrated, granted, insert-only."""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.models.orion_want import (  # noqa: E402
    OrionWantEventSQL, OrionWantTouchMarkSQL, orion_want_event_row, orion_want_touch_mark_row,
)
from orion.schemas.orion_want import OrionWantEventV1, OrionWantTouchMarkV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_want_v1.sql"
LIFE = REPO / "services/orion-sql-db/manual_migration_orion_want_life_v1.sql"
NEED = REPO / "services/orion-sql-db/manual_migration_orion_need_reach_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql"


def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_want_tests", SERVICE_ROOT / "app" / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subscribed_and_routed_even_with_a_stale_env():
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[])
    assert "orion:dig:want" in stale.effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["orion.want.v1"] == "OrionWantEventSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["orion.want.v1"] == "OrionWantEventSQL"
    assert "orion:dig:want" in (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    assert "orion:dig:want:touch" in stale.effective_subscribe_channels
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["orion.want.touch_mark.v1"] == "OrionWantTouchMarkSQL"
    env = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    assert '"orion:dig:want:touch"' in env and '"orion.want.touch_mark.v1":"OrionWantTouchMarkSQL"' in env


def test_both_registries_and_the_channel_know_the_touch_mark():
    from orion.schemas.registry import SCHEMA_REGISTRY, resolve

    assert resolve("OrionWantTouchMarkV1") is OrionWantTouchMarkV1
    assert SCHEMA_REGISTRY["OrionWantTouchMarkV1"].kind == "orion.want.touch_mark.v1"
    assert resolve("OrionWantEventV1") is OrionWantEventV1
    import yaml

    channels = yaml.safe_load((REPO / "orion/bus/channels.yaml").read_text(encoding="utf-8"))["channels"]
    (mine,) = [c for c in channels if c["name"] == "orion:dig:want:touch"]
    assert (mine["schema_id"], mine["message_kind"]) == ("OrionWantTouchMarkV1", "orion.want.touch_mark.v1")
    assert mine["consumer_services"] == ["orion-sql-writer"]
    (want,) = [c for c in channels if c["name"] == "orion:dig:want"]
    assert "orion-hub" in want["producer_services"] and "orion-harness-governor" in want["producer_services"]


def test_insert_only_and_mapped_to_the_schema():
    w = _worker()
    assert OrionWantEventSQL in w.INSERT_ONLY_MODELS
    assert w.MODEL_MAP["OrionWantEventSQL"] == (OrionWantEventSQL, OrionWantEventV1)
    assert OrionWantTouchMarkSQL in w.INSERT_ONLY_MODELS
    assert w.MODEL_MAP["OrionWantTouchMarkSQL"] == (OrionWantTouchMarkSQL, OrionWantTouchMarkV1)


def test_the_life_migration_is_run_by_hand_and_says_so():
    from orion import sql_migration_drift as drift

    sql = LIFE.read_text(encoding="utf-8")
    rb = drift.parse_required_by(sql)
    assert rb is not None and not rb.errors and set(rb.services) == {"orion-sql-writer", "orion-hub", "orion-durable-runs", "orion-harness-governor"}
    # Only the two widened CHECKs keep it from being applied by the pull. Anything else refused here is a mistake.
    refused = drift.auto_apply_refusals(sql, {"orion_want_event", "orion_project"})
    assert refused and all("constraint" in r.lower() for r in refused), refused
    assert "RUN BY HAND" in sql
    for col in OrionWantTouchMarkSQL.__table__.columns:
        assert col.name in sql or col.name == "about_ref"  # the seats migration's, below


def test_the_seats_migration_fits_the_pull_and_a_seats_mark_becomes_a_row():
    """The way round, 6b. The first new writer names about_ref in every mark, so the file must be in before it starts."""
    from orion import sql_migration_drift as drift

    sql = (LIFE.parent / "manual_migration_way_round_seats_v1.sql").read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(sql, {"experience_shown", "orion_want_touch_mark"}) == []
    rb = drift.parse_required_by(sql)
    assert rb is not None and not rb.errors and set(rb.services) == {"orion-sql-writer", "orion-durable-runs"}
    mark = OrionWantTouchMarkV1(touch_id="wanttouch_0123456789ab", about_this=False, at=datetime(2026, 12, 31, tzinfo=timezone.utc), turn_corr="t",
                                about_ref="prior:self:a:b", record_ref="reading_turn:x")
    assert orion_want_touch_mark_row(mark)["about_ref"] == "prior:self:a:b"
    plain = OrionWantTouchMarkV1(touch_id="wanttouch_0123456789ab", about_this=False, at=mark.at, turn_corr="t")
    assert "about_ref" not in plain.model_dump(mode="json"), "a writer from before the column still reads a mark on a touch"
    assert orion_want_touch_mark_row(plain)["about_ref"] is None
    for bad in ({"about_ref": "arc:1", "record_ref": "x:y"}, {"about_ref": "prior:a"}):
        with pytest.raises(ValueError):
            OrionWantTouchMarkV1(**{**plain.model_dump(), **bad})


def test_migration_matches_the_model_and_fits_the_allowlist():
    sql = MIGRATION.read_text(encoding="utf-8")
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub"
    assert "CREATE TABLE IF NOT EXISTS orion_want_event" in sql
    # The post-pull applier's own rule (scripts/apply_post_pull_migrations.py): auto-applied, never by hand.
    from orion import sql_migration_drift as drift

    assert drift.auto_apply_refusals(sql, set()) == []
    rb = drift.parse_required_by(sql)
    assert rb is not None and not rb.errors
    both = sql + LIFE.read_text(encoding="utf-8") + NEED.read_text(encoding="utf-8")
    for col in OrionWantEventSQL.__table__.columns:
        assert col.name in both
    assert "GRANT SELECT ON public.orion_want_event TO orion_readonly" in GRANT.read_text(encoding="utf-8")


def test_row_keeps_orions_words_exactly():
    ev = OrionWantEventV1(want_id="want_0123456789ab", action="spoke", words="  build the senses tool\n",
                          because="you said so", status="active", at=datetime(2026, 12, 9, tzinfo=timezone.utc),
                          turn_corr="turn-1")
    row = orion_want_event_row(ev)
    assert row["words"] == "  build the senses tool\n" and row["turn_corr"] == "turn-1"
    # stored_at is Postgres's clock at insert (server default): the writer never sends it, so a turn's clock
    # cannot decide which of two raced writes is the head (Orion review round 1, question 4).
    assert set(row) == {c.name for c in OrionWantEventSQL.__table__.columns} - {"stored_at"}
    assert OrionWantEventSQL.__table__.c.stored_at.server_default is not None
    # Per row: clock_timestamp(), not now() (the transaction's start). test_orion_want_pg.py runs the real default.
    assert "stored_at            timestamptz NOT NULL DEFAULT clock_timestamp()" in MIGRATION.read_text(encoding="utf-8")
    assert "clock_timestamp()" in str(OrionWantEventSQL.__table__.c.stored_at.server_default.arg)
    assert row["also_supersedes"] == []
    # An event published before the life of a want has neither field, and is stored with none.
    assert row["about"] == [] and row["wait_for"] is None and row["expect"] is None
    assert row["serves"] == [] and row["from_need"] is None


def test_a_mark_and_a_hold_become_rows():
    at = datetime(2026, 12, 24, tzinfo=timezone.utc)
    held = OrionWantEventV1(want_id="want_0123456789ab", action="held", words="w", because="b", status="active", at=at,
                            supersedes_event_id="wantev_0123456789ab", about=["project:town"])
    assert orion_want_event_row(held)["about"] == ["project:town"]
    row = orion_want_touch_mark_row(OrionWantTouchMarkV1(touch_id="wanttouch_0123456789ab", about_this=False, at=at, turn_corr="t"))
    assert set(row) == {c.name for c in OrionWantTouchMarkSQL.__table__.columns} - {"stored_at"} and row["about_this"] is False
    assert row["want_id"] is None and row["record_ref"] is None
    link = orion_want_touch_mark_row(OrionWantTouchMarkV1(touch_id="wanttouch_0123456789ab", about_this=True, at=at, turn_corr="t",
                                                          want_id="want_0123456789ab", record_ref="act:a1"))
    assert (link["want_id"], link["record_ref"]) == ("want_0123456789ab", "act:a1")
    trying = OrionWantEventV1(want_id="want_0123456789ab", action="trying", words="w", because="b", status="active", at=at,
                              supersedes_event_id="wantev_0123456789ab", expect="two streets")
    assert orion_want_event_row(trying)["expect"] == "two streets"


def test_the_migration_takes_every_action_the_schema_has():
    import re
    from typing import get_args

    from orion.schemas.orion_want import WantAction

    check = re.search(r"CHECK \(action IN \(([^)]*)\)", LIFE.read_text(encoding="utf-8")).group(1)
    assert set(re.findall(r"'(\w+)'", check)) == set(get_args(WantAction))


def test_the_need_migration_is_applied_by_the_pull_and_waits_for_the_life_of_a_want():
    import re

    from orion import sql_migration_drift as drift
    from orion.schemas.orion_want import WANT_NEEDS

    sql = NEED.read_text(encoding="utf-8")
    rb = drift.parse_required_by(sql)
    assert rb is not None and not rb.errors
    assert set(rb.services) == {"orion-sql-writer", "orion-hub", "orion-durable-runs", "orion-harness-governor"}
    assert drift.auto_apply_refusals(sql, {"orion_want_event"}) == []  # nothing for a person to run
    assert set(re.findall(r"'(\w+)'", re.search(r"CHECK \(need IN \(([^)]*)\)", sql).group(1))) == set(WANT_NEEDS)
    # The pull's own rule: files run in the order they landed on main. While the earlier one is not applied, this one is held.
    sys.path.insert(0, str(REPO / "scripts"))
    import apply_post_pull_migrations as pull

    life, need = (pull.Item(rel=p.name, name=p.name, text=p.read_text(encoding="utf-8")) for p in (LIFE, NEED))
    assert pull.hold_reason(life, need) == "this file names it"
    # Its rollback is never run by a pull.
    rollback = NEED.with_name(NEED.stem + "_rollback.sql")
    assert drift.is_rollback_file(rollback.name) and drift.is_destructive(rollback.read_text(encoding="utf-8"))


def test_the_needs_a_want_is_for_become_columns():
    ev = OrionWantEventV1(want_id="want_0123456789ab", action="spoke", words="w", because="b", status="active",
                          at=datetime(2026, 12, 25, tzinfo=timezone.utc), serves=["connection", "learning"], from_need="needreach_0123456789ab")
    row = orion_want_event_row(ev)
    assert (row["serves"], row["from_need"]) == (["connection", "learning"], "needreach_0123456789ab")
