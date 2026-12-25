from orion.vision.belief_gate import gate, kept_names, under_kept_names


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


def test_two_names_she_merged_are_one_person():
    kept = kept_names([("a", "Ana", None), ("b", " Annie", "a"), ("c", "Anita", "b")])
    assert kept == {"annie": "Ana", "anita": "Ana"}
    rows = [{"clue": "face", "stream_id": "doorbell", "said_label": n, "verdict": "right"}
            for n in ("Ana", "ANNIE ", "p1", "p2", "p3", "p4", "p5", "p6") for _ in range(10)]
    assert gate(rows)[("face", "doorbell")].passed
    one = gate(under_kept_names(rows, kept))[("face", "doorbell")]
    assert not one.passed and (one.people, one.checked) == (7, 70)


def test_a_no_that_named_the_same_person_counts_for_nothing_after_the_merge():
    said_wrong = [{"clue": "face", "stream_id": "doorbell", "said_label": "Annie", "true_label": t, "verdict": "wrong"} for t in ("Ana", "ana ")]
    rows = checks(60) + said_wrong
    assert not gate(under_kept_names(rows, {}))[("face", "doorbell")].passed
    assert gate(under_kept_names(rows, {"annie": "Ana"}))[("face", "doorbell")].passed
    other = [{**r, "true_label": t} for r, t in zip(said_wrong, ("Bo", None))]
    assert len(under_kept_names(other, {"annie": "Ana"})) == 2


def test_a_merged_name_that_does_not_say_who_is_left_alone():
    two = [("a", "Ana", None), ("b", "Bo", None), ("c", "Sam", "a"), ("d", "sam", "b")]
    assert kept_names(two) == kept_names(two[::-1]) == {}
    assert kept_names([("a", "Ana", None), ("c", "Sam", "a"), ("d", "Sam", None)]) == {}, "somebody else still has that name"
    assert kept_names([("a", "Ana", "b"), ("b", "Bo", "a"), ("c", "Cy", "gone")]) == {}
