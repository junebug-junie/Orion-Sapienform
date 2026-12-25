"""options.py and kev.py: the options built from a scene, the Kev question, and the steer a choice maps to."""
from __future__ import annotations

import pytest

from orion.embodiment.roam import kev
from orion.embodiment.roam.options import Detection, build_options, names_target, third_of_box, thirds
from orion.schemas.physical_body_roam import PhysicalBodyRoamRequestV1

OPEN = [0.9, 0.8, 0.7, 0.6, 0.6, 0.6, 0.2, 0.1, 0.0]


def by_id(options):
    return {o.option_id: o for o in options}


def test_thirds_are_the_means_of_three_sectors_each():
    t = thirds(OPEN)
    assert t["left"] == pytest.approx(0.8) and t["ahead"] == pytest.approx(0.6) and t["right"] == pytest.approx(0.1)
    assert thirds(None) is None
    with pytest.raises(ValueError):
        thirds([0.5] * 3)


def test_box_centre_picks_the_third():
    assert third_of_box((0, 0, 100, 100), 640) == "left"       # centre 50
    assert third_of_box((200, 0, 400, 100), 640) == "ahead"    # centre 300
    assert third_of_box((500, 0, 640, 100), 640) == "right"    # centre 570
    assert third_of_box((113, 0, 313, 100), 640) == "left"     # centre 213 < 213.33
    assert third_of_box((114, 0, 314, 100), 640) == "ahead"    # centre 214


def test_target_is_a_label_whose_every_word_is_in_the_intent():
    assert names_target("door", "find the door")
    assert names_target("the door", "Find the DOOR, please")
    assert not names_target("chair", "find the door")
    assert not names_target("red door", "find the door")  # "red" is not in the intent
    assert not names_target("", "find the door")


def test_options_carry_free_floor_things_novelty_and_the_target():
    dets = [Detection("door", 0.8, (20, 100, 120, 400)), Detection("chair", 0.6, (280, 200, 360, 400)),
            Detection("chair", 0.4, (300, 200, 380, 400)), Detection("plant", 0.5, (560, 200, 630, 400))]
    opts = build_options(free=OPEN, detections=dets, image_width=640, novelty=0.9, place_visits=1,
                         intent="find the door")
    assert [o.option_id for o in opts] == ["left", "ahead", "right", "hold"]
    o = by_id(opts)
    assert o["left"].free == pytest.approx(0.8) and o["left"].things == ["door"] and o["left"].holds_target
    assert o["ahead"].things == ["chair"] and not o["ahead"].holds_target
    assert o["right"].free == pytest.approx(0.1) and o["right"].things == ["plant"]
    # Novelty is about the view ahead only. The sides are not scored.
    assert o["ahead"].novelty == 0.9 and o["left"].novelty is None and o["right"].novelty is None
    assert "what the intent names is here" in o["left"].summary and "free floor 80%" in o["left"].summary
    assert "this view is new" in o["ahead"].summary
    assert o["hold"].free is None and o["hold"].novelty is None


def test_a_known_view_says_how_often_it_was_seen():
    opts = build_options(free=OPEN, detections=[], image_width=640, novelty=0.05, place_visits=7, intent="explore")
    assert "this view was seen 7 times" in by_id(opts)["ahead"].summary


def test_turn_around_is_offered_only_when_boxed_in():
    boxed = build_options(free=[0.1] * 9, detections=[], image_width=640, novelty=None, place_visits=None,
                          intent="explore")
    assert [o.option_id for o in boxed] == ["left", "ahead", "right", "turn_around", "hold"]
    one_side_open = build_options(free=[0.5, 0.5, 0.5] + [0.1] * 6, detections=[], image_width=640, novelty=None,
                                  place_visits=None, intent="explore")
    assert "turn_around" not in by_id(one_side_open)


def test_unknown_floor_stays_unknown_and_is_not_called_blocked():
    opts = build_options(free=None, detections=[], image_width=640, novelty=None, place_visits=None,
                         intent="explore")
    o = by_id(opts)
    assert [x.option_id for x in opts] == ["left", "ahead", "right", "hold"]
    assert o["left"].free is None and "free floor not known" in o["left"].summary
    assert o["ahead"].novelty is None


def _opts(free=OPEN):
    return build_options(free=free, detections=[Detection("door", 0.8, (20, 100, 120, 400))], image_width=640,
                         novelty=0.9, place_visits=1, intent="find the door")


def test_kev_request_is_one_choice_question_over_the_real_state():
    opts = _opts()
    body = kev.build_kev_request(model="kev-test", intent="find the door", options=opts,
                                 caption="a hallway with a door", place_is_new=True, place_visits=1,
                                 recent_choices=["ahead"] * 7, seconds_roaming=42.04)
    assert body["model"] == "kev-test" and list(body["questions"]) == [kev.QUESTION_ID]
    q = body["questions"][kev.QUESTION_ID]
    assert q["type"] == "choice" and set(q["criteria"]) == {"left", "ahead", "right", "hold"}
    assert q["criteria"]["left"] == by_id(opts)["left"].summary
    s = body["state"]
    assert s["intent"] == "find the door" and s["view"] == "a hallway with a door" and s["seconds_roaming"] == 42.0
    assert s["recent_choices"] == ["ahead"] * 5 and s["place"] == {"is_new": True, "visits": 1}
    assert s["options"][0]["holds_target"] is True
    # No speed anywhere in what Kev sees.
    assert "speed" not in str(body).lower()


def test_missing_readings_go_to_kev_as_null():
    body = kev.build_kev_request(model="m", intent="explore", options=_opts(None), caption=None,
                                 place_is_new=None, place_visits=None, recent_choices=[], seconds_roaming=None)
    assert body["state"]["view"] is None and body["state"]["seconds_roaming"] is None
    assert body["state"]["place"] == {"is_new": None, "visits": None}


def test_kev_answer_must_be_one_of_the_offered_options():
    opts = _opts()
    ok = kev.parse_kev_answer({"answers": {kev.QUESTION_ID: {"choice": "left", "confidence": 0.7,
                                                             "probabilities": {"left": 0.7, "ahead": 0.3}}}}, opts)
    assert ok == kev.KevChoice("left", 0.7, {"left": 0.7, "ahead": 0.3})
    for bad in ({"answers": {kev.QUESTION_ID: {"choice": "turn_around"}}},  # not offered in this scene
                {"answers": {kev.QUESTION_ID: {"choice": "north"}}},
                {"answers": {kev.QUESTION_ID: {"choice": None}}},
                {"answers": {}}, {}, None, "left"):
        with pytest.raises(kev.KevOffContract):
            kev.parse_kev_answer(bad, opts)


def test_choice_maps_to_bias_and_a_pace_word():
    opts = _opts()  # left 0.8, ahead 0.6, right 0.1
    assert kev.steer_for("left", opts) == kev.Steer(-0.7, "cruise")
    assert kev.steer_for("ahead", opts) == kev.Steer(0.0, "cruise")       # 0.6: not wide open
    assert kev.steer_for("right", opts) == kev.Steer(0.7, "slow")         # 0.1: low floor
    assert kev.steer_for("hold", opts) == kev.Steer(0.0, "hold")
    wide = _opts([0.9] * 9)
    assert kev.steer_for("ahead", wide) == kev.Steer(0.0, "fast")
    assert kev.steer_for("left", wide) == kev.Steer(-0.7, "cruise")       # fast is only straight ahead
    boxed = build_options(free=[0.05] * 9, detections=[], image_width=640, novelty=None, place_visits=None,
                          intent="explore")
    assert kev.steer_for("turn_around", boxed) == kev.Steer(1.0, "slow")
    unknown = _opts(None)
    assert kev.steer_for("ahead", unknown) == kev.Steer(0.0, "slow")      # floor not known: slow
    with pytest.raises(ValueError):
        kev.steer_for("north", opts)


@pytest.mark.parametrize("choice", ["left", "ahead", "right", "hold"])
def test_every_steer_is_a_valid_planner_request(choice):
    s = kev.steer_for(choice, _opts())
    PhysicalBodyRoamRequestV1(request_id="r", correlation_id="c", op="steer", chooser="planner",
                              source_controller="orion-body-roam", roam_id="roam-1", bias=s.bias, pace=s.pace,
                              steer_ttl_s=6.0)
