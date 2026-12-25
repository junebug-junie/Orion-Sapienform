import numpy as np
import pytest

from orion.memory.hunch import fit, judge, score


def test_flip_test_matches_the_count_by_hand():
    # Five stories, all better: only 1 of the 32 sign patterns is as good, so p is close to 1/32.
    got = score.cluster_test([1, 1, 1, 1, 1], list("abcde"))
    assert got["effect"] == 1 and got["p"] == pytest.approx(1 / 32, abs=0.005)


def test_probes_of_one_story_do_not_count_as_separate_evidence():
    many = score.cluster_test([1.0] * 50, ["a"] * 25 + ["b"] * 25)
    assert many["p"] == pytest.approx(0.25, abs=0.02) and many["clusters"] == 2


def test_no_difference_is_not_a_win():
    assert score.cluster_test([0.0] * 40, [str(i) for i in range(40)])["p"] == 1.0


def test_holm_by_hand():
    assert score.holm({"look": 0.03, "say": 0.04}) == {"look": 0.06, "say": 0.06}
    assert score.holm({"look": 0.01, "say": 0.04}) == {"look": 0.02, "say": 0.04}


def _scores(**means):
    n = 60
    base = {a: [0.0] * n for a in ("recall", "embed_bge", "embed_qwen", "say_blind", "look", "say")}
    for arm, share in means.items():
        base[arm] = [1.0] * int(n * share) + [0.0] * (n - int(n * share))
    return base, [f"s{i}" for i in range(n)]


def test_a_hunch_must_beat_every_rival():
    got = score.compare(*_scores(look=0.5, say=0.5, embed_qwen=0.5), "invented")
    assert got["wins"] == {"look": False, "say": False}
    assert score.compare(*_scores(look=0.5), "invented")["wins"] == {"look": True, "say": False}


def test_say_loses_when_the_model_does_as_well_with_no_memory():
    got = score.compare(*_scores(say=0.5, say_blind=0.5), "invented")
    assert got["wins"]["say"] is False


def test_a_sure_but_small_gain_is_not_a_win():
    # 5 of 60 better, none worse: p is about 0.03 before Holm's step, and 0.08 is under the 0.10 floor.
    scores, clusters = _scores(look=0.0999)
    tests = score.compare(scores, clusters, "invented")["tests"]["look"]
    assert tests["recall"]["p"] < 0.05 and tests["recall"]["effect"] < 0.10
    assert score.compare(scores, clusters, "invented")["wins"]["look"] is False


DONE = {"clusters": 60, "probes": 300, "dropped": 0, "unjudged": 0}
WIN = {"wins": {"look": True, "say": False}, **DONE}
LOSS = {"wins": {"look": False, "say": False}, **DONE}
OTHER = {"wins": {"look": False, "say": True}, **DONE}


@pytest.mark.parametrize("invented,real,port,rewrites,accuracy,want", [
    (WIN, WIN, True, True, 0.9, "BEATS_SEARCH"),
    (WIN, None, True, True, None, "RUN_REAL"),
    (LOSS, None, True, True, None, "STOP"),
    (WIN, LOSS, True, True, 0.9, "STOP"),
    (WIN, OTHER, True, True, 0.9, "STOP"),              # a different hunch won each part
    (LOSS, None, False, True, None, "VOID"),            # a broken port is not a loss
    (WIN, WIN, None, True, 0.9, "VOID"),
    (WIN, WIN, True, False, 0.9, "VOID"),
    (WIN, WIN, True, True, 0.7, "VOID"),
    (WIN, WIN, True, True, None, "VOID"),
    ({**WIN, "clusters": 5}, None, True, True, None, "VOID"),
    (WIN, {**WIN, "unjudged": 1}, True, True, 0.9, "VOID"),                     # judging stopped half way
    (WIN, {**WIN, "probes": 280, "dropped": 20}, True, True, 0.9, "VOID"),      # 6.7% unanswered
    (WIN, {**WIN, "probes": 290, "dropped": 10}, True, True, 0.9, "BEATS_SEARCH"),
])
def test_verdict(invented, real, port, rewrites, accuracy, want):
    got = score.verdict(invented, real, port_ok=port, rewrites_complete=rewrites, judge_accuracy=accuracy)
    assert got["verdict"] == want


def test_the_judge_never_sees_which_search_made_a_proposal():
    ranks = [{"probe": "p", "cluster": "d", "arms": {"look": ["a", "b", "c", "z"], "recall": ["a"]}}]
    assert sorted(judge.pooled_pairs(ranks)) == [("p", "a"), ("p", "b"), ("p", "c")]
    assert "recall" not in str(judge.body("new", "old")) and "look" not in str(judge.body("new", "old"))


@pytest.mark.parametrize("text,want", [("YES", True), ("No.", False), ("yes, clearly", True), ("", None),
                                       ("Perhaps", None), ("**NO**", False)])
def test_parse(text, want):
    assert judge.parse({"choices": [{"message": {"content": text}}]}) is want


def test_parse_reads_an_error_reply_as_no_answer():
    assert judge.parse({"error": "shed"}) is None


def test_judge_that_always_says_yes_scores_half():
    assert judge.accuracy([True, False] * 10, [True] * 20) == {"yes_right": 1, "no_right": 0, "balanced_accuracy": 0.5}
    assert judge.accuracy([True, False], [True, None])["no_right"] == 0


def test_the_wrong_answers_the_judge_is_tried_on_are_ones_a_search_really_proposed():
    ranks = [{"probe": "p", "arms": {"look": ["a", "c", "b", "too low"], "recall": []}},
             {"probe": "q", "arms": {"look": ["a"]}}, {"probe": "all right", "arms": {"look": ["a"]}}]
    probes = [{"id": "p", "gold": ["a", "b"]}, {"id": "q", "gold": []}, {"id": "all right", "gold": ["a"]}]
    pairs = judge.known_pairs(probes, ranks)
    assert ("p", "c", False) in pairs and len(pairs) == 2
    assert next(d for _, d, yes in pairs if yes) in ("a", "b")


def test_power_rises_with_the_gain_and_is_low_with_none():
    none, big = score.power(0.0, trials=60), score.power(0.25, trials=60)
    assert none <= 0.1 and big >= 0.9


def test_judged_scores_drop_a_probe_with_an_unanswered_pair_for_every_arm():
    ranks = [{"probe": "p", "cluster": "d1", "arms": {"look": ["a", "b"], "recall": ["c"]}},
             {"probe": "q", "cluster": "d2", "arms": {"look": ["a"], "recall": ["c"]}}]
    labels = {("p", "a"): True, ("p", "b"): True, ("p", "c"): False, ("q", "a"): True, ("q", "c"): None}
    scores, kept = judge.judged_scores(ranks, labels)
    assert kept == ["d1"] and scores["look"] == [pytest.approx(2 / 3)] and scores["recall"] == [0.0]


def test_sizes_match_the_published_files():
    assert fit.qwen3_params(fit.DECODER) * 2 == pytest.approx(16_381_517_336, rel=1e-4)
    assert fit.qwen3_params(fit.ENCODER) * 2 == pytest.approx(8_043_592_088, rel=1e-4)
    assert fit.memory_params(fit.MEMORY) * 2 == pytest.approx(388_258_057, rel=1e-4)
    got = fit.estimate()
    assert got["fits_one_card_on_paper"] and got["measured"] is False
    # 2048 tokens: 36 layers x (keys, values) x 8 heads x 128 x 2 bytes = 302 MB
    assert fit.kv_bytes(fit.DECODER, 2048, 1) == 36 * 2 * 8 * 128 * 2 * 2048
    assert np.isclose(got["steps_gib"]["say"], (16_381_517_336 + 2 * 388_258_057 + 301_989_888) / fit.GIB + 2.8, atol=0.1)
