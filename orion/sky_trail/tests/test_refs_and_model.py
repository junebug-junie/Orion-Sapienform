from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.schemas.sky_dossier import SkyDossierV1, SkyStatusV1
from orion.sky_trail.hops import GENERIC_HOP
from orion.sky_trail.refs import SkyRefError, SkyRefUnknown, check_shape, parse_sky_ref
from orion.sky_trail.resolve import known_experience_kinds
from orion.sky_trail.tests.fakes import FakeDb, rows

FIXTURE = Path(__file__).parent / "fixtures" / "event_ids.json"


def test_real_event_ids_round_trip_one_per_kind():
    ids = json.loads(FIXTURE.read_text())
    assert len(ids) >= 25  # exported from live temporal_self_event, one id per kind
    for kind, event_id in ids.items():
        ref = parse_sky_ref(f"experience:{event_id}")
        assert (ref.kind, ref.id, str(ref)) == ("experience", event_id, f"experience:{event_id}")
        check_shape(ref, experience_kinds=known_experience_kinds(), organs=())
        assert ref.id.split(":", 1)[0] == kind


def test_split_is_on_the_first_colon_only():
    ref = parse_sky_ref("experience:body_binding:attention:juniper:2026-11-30T20:03:04+00:00:keepalive:x")
    assert ref.id.startswith("body_binding:attention:juniper:2026")


@pytest.mark.parametrize("text", ["", "gpu_wait", "bogus:1", "experience:", "experience:has space", "gpu_wait:abc"])
def test_not_a_ref_is_a_400_error(text):
    with pytest.raises(SkyRefError):
        parse_sky_ref(text)


@pytest.mark.parametrize("text", ["experience:nokind", "experience:not_a_kind:1", "organ:nobody", "link:a-b"])
def test_known_prefix_unknown_shape_is_a_404_error(text):
    with pytest.raises(SkyRefUnknown):
        check_shape(parse_sky_ref(text), experience_kinds=known_experience_kinds(), organs=("body",))


def _dossier(**kw):
    base = dict(ref="experience:gpu_wait:1", title="t", plain="p", status=SkyStatusV1(severity="normal", rule="r"),
                dig="dig sky x", read_at=1.0)
    return SkyDossierV1(**{**base, **kw})


def test_gaps_invariant_holds_at_every_severity():
    for sev in ("red", "amber", "normal", "unknown"):
        with pytest.raises(ValueError):
            _dossier(trail=[], gaps=[], status=SkyStatusV1(severity=sev, rule="r"))
    assert _dossier(trail=[], gaps=["why"]).gaps == ["why"]
    with pytest.raises(ValueError):
        _dossier(gaps=["x"], plain=" ")


def test_generic_hop_with_no_corr_and_no_source_row_says_why():
    db = FakeDb([("pg_catalog.pg_index", rows()), ("to_regclass(:tbl) IS NOT NULL", rows({"ok": False}))])
    res = GENERIC_HOP({"event_id": "body_binding:x", "source_table": "physiology", "source_ref": "x"}, db)
    assert res.trail == []
    assert any("no correlation id" in g for g in res.gaps)
    assert any("not a stored table" in g for g in res.gaps)
