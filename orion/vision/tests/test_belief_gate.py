from orion.vision.belief_gate import gate


def checks(n, cam="doorbell", clue="face", people=8, verdict="right", start=0):
    return [{"clue": clue, "stream_id": cam, "said_label": f"p{(start + i) % people}", "verdict": verdict} for i in range(n)]


def test_a_camera_passes_on_its_own_twenty_and_sixty_over_all():
    out = gate(checks(30) + checks(30, cam="walkway"))
    assert out[("face", "doorbell")].passed and out[("face", "walkway")].passed


def test_a_good_camera_never_carries_a_bad_or_a_thin_one():
    out = gate(checks(60) + checks(19, cam="walkway"))
    assert out[("face", "doorbell")].passed
    assert not out[("face", "walkway")].passed and "19 of 20" in out[("face", "walkway")].why
    bad = gate(checks(60) + checks(20, cam="walkway") + checks(2, cam="walkway", verdict="wrong"))
    assert not bad[("face", "walkway")].passed
    assert not bad[("face", "doorbell")].passed, "two wrong over all cameras stop the clue everywhere"


def test_one_regular_cannot_fill_the_count_but_every_wrong_one_counts():
    one = gate(checks(200, people=1))[("face", "doorbell")]
    assert not one.passed and one.checked == 10
    wrong = gate(checks(60) + checks(12, people=1) + checks(2, people=1, verdict="wrong"))[("face", "doorbell")]
    assert wrong.wrong == 2 and not wrong.passed


def test_unsure_counts_for_nothing_and_clues_are_apart():
    out = gate(checks(60, verdict="unsure") + checks(60) + checks(5, clue="face_enlarged"))
    assert out[("face", "doorbell")].checked == 60
    assert not out[("face_enlarged", "doorbell")].passed
    assert gate([]) == {}


def test_one_name_in_two_spellings_is_one_person():
    rows = [{**r, "said_label": r["said_label"].upper() + " " if i % 2 else r["said_label"]} for i, r in enumerate(checks(60, people=7))]
    assert gate(rows)[("face", "doorbell")].people == 7
