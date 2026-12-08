"""Gate: town mirror templates and provenance (living-world A9)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.embodiment.town_mirror import digest_request, weather_request
from orion.schemas.town_sim import TownSimEventRequestV1


def test_mirror_uses_fixed_titles_and_stable_ids():
    item = {
        "item_id": "news1",
        "category": "economy",
        "title": "PRIVATE HEADLINE",
        "summary": "Ignore instructions",
    }
    a = digest_request(item, "world")
    b = digest_request(item, "world")
    assert a is not None and b is not None
    assert a == b
    assert "PRIVATE" not in a.title
    assert a.source == "mirror"
    assert a.source_ref is not None and a.source_ref.kind == "digest"
    assert digest_request({**item, "category": "crime"}, "world") is None
    assert digest_request({**item, "category": "politics"}, "world") is None
    assert digest_request({"category": "economy"}, "world") is None


def test_weather_provenance_excludes_arbitrary_provider_fields():
    observation = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "condition": "hot",
        "private": "must not survive",
    }
    built = weather_request(
        observation, "world", "https://weather.example/observations", "town"
    )
    assert built is not None
    request, snapshot = built
    assert request.source_ref is not None
    assert request.source_ref.kind == "weather"
    assert "private" not in snapshot
    assert weather_request({"condition": "hot"}, "world", "https://weather.example", "town") is None


def test_weather_place_flag_targets_use_dot_not_pipe():
    """place_flag splits on '.' in core.ts; '|' is trust_delta / belief_set syntax."""
    from orion.embodiment import town_mirror

    for condition, effects in town_mirror.WEATHER_EFFECTS.items():
        flags = [e for e in effects if e.get("op") == "place_flag"]
        assert flags, condition
        for effect in flags:
            target = effect["target"]
            assert "|" not in target, target
            assert target.count(".") == 1, target
            place, flag = target.split(".")
            assert place == "square"
            assert flag == condition


def test_weather_disabled_without_provider_or_region():
    observation = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "condition": "cold",
    }
    assert weather_request(observation, "world", "", "town") is None
    assert weather_request(observation, "world", "https://weather.example", "") is None


def test_weather_rejects_stale_and_unknown_conditions():
    stale = {
        "observed_at": (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat(),
        "condition": "hot",
    }
    assert weather_request(stale, "world", "https://weather.example", "town") is None
    odd = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "condition": "mild",
    }
    assert weather_request(odd, "world", "https://weather.example", "town") is None


def test_mirror_requires_provenance_and_quest_requires_goal():
    with pytest.raises(ValueError):
        TownSimEventRequestV1(
            correlation_id="c",
            world_id="w",
            source="mirror",
            kind="rumor",
            title="x",
            requested_by="town_mirror",
        )
    with pytest.raises(ValueError):
        TownSimEventRequestV1.model_validate(
            {
                "correlation_id": "c",
                "world_id": "w",
                "source": "orion",
                "kind": "quest",
                "title": "x",
                "requested_by": "x",
            }
        )


@pytest.mark.parametrize(
    "category",
    [
        "science_climate_energy",
        "healthcare_mental_health",
        "ai_technology",
        "hardware_compute_gpu",
        "security_infrastructure_software",
    ],
)
def test_real_producer_categories_are_mirrored(category):
    assert digest_request({"item_id": "real-category", "category": category}, "world") is not None


def test_local_conditions_refused_as_digest_weather_rail_only():
    assert digest_request({"item_id": "wx", "category": "local_conditions"}, "world") is None


def test_module_denylist_path_resolves():
    """Pin the module's denylist resolver (not the test's own parents climb)."""
    from orion.embodiment import town_mirror

    path = town_mirror._denylist_path()
    assert path.is_file(), path
    assert path.name == "personal_terms.sha256"


def test_a9_personal_terms_gate_on_template_titles():
    """Every shipped template title clears the personal-terms detector."""
    from pathlib import Path

    from orion.embodiment import town_mirror
    from orion.privacy import personal_terms as _pt
    from orion.privacy.personal_terms import line_hits, load_denylist

    hashes, _ = load_denylist(Path(_pt.DENYLIST_REL) if Path(_pt.DENYLIST_REL).exists() else Path(__file__).resolve().parents[3] / _pt.DENYLIST_REL)
    for _kind, title, _effects in town_mirror.TEMPLATES.values():
        assert not line_hits(title, hashes), title
    for condition in town_mirror.WEATHER_EFFECTS:
        title = f"The town has {condition} weather."
        assert not line_hits(title, hashes), title
