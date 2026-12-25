import numpy as np

from orion.memory.hunch import search

DOCS = [{"id": "kettle", "at": "2031-01-01T00:00:00+00:00", "text": "The copper kettle sprang a leak."},
        {"id": "boat", "at": "2031-01-02T00:00:00+00:00", "text": "We painted the boat blue."},
        {"id": "hedge", "at": "2031-01-03T00:00:00+00:00", "text": "The hedge needs cutting before spring."}]
PROBE = {"id": "p", "at": "2031-01-05T00:00:00+00:00", "text": "Something is dripping on the stove."}
VECS = np.eye(3, dtype=np.float32)


def _overlap(query, docs):
    words = set(query.lower().replace(".", "").split())
    return [float(len(words & set(d.lower().replace(".", "").split()))) for d in docs]


def test_recall_code_is_the_services_own():
    lm = search.load_recall()
    assert lm.__file__.endswith("services/orion-recall/app/lived_memory.py") and lm.DENSE_TOP_K == 16


def test_a_question_about_the_past_is_always_searched_as_in_live_recall():
    ask = "Do you remember when I painted the boat?"
    assert search.recall_queries(ask, "NONE") and "boat" in search.recall_queries(ask, "NONE")[0]
    assert search.recall_queries("The kettle is on.", "NONE") == []
    assert search.recall_queries(ask, "blue boat paint") == ["blue boat paint"]


def test_a_tie_on_meaning_goes_to_the_better_exact_word_hit(monkeypatch):
    lm = search.load_recall()
    monkeypatch.setattr(lm, "MAX_RERANK", 1)
    monkeypatch.setattr(lm, "MAX_RERANK_STEP2", 1)
    monkeypatch.setattr(lm, "DENSE_TOP_K", 0)
    pool = []
    search.recall_rank(DOCS, {**PROBE, "text": "Blue boat, painted hedge."}, VECS, lambda _t: np.zeros(3),
                       lambda q, d: pool.extend(d) or [0.0] * len(d), [], 3)
    assert pool == ["We painted the boat blue."]


def test_cosine_rank_orders_and_breaks_ties_by_id():
    assert [i for i, _ in search.cosine_rank(["b", "a", "c"], VECS, np.array([0, 0, 1.0]))] == ["c", "a", "b"]


def test_a_rewrite_reaches_the_rerank_and_the_reranker_decides(monkeypatch):
    monkeypatch.setattr(search.load_recall(), "DENSE_TOP_K", 1)      # so only the rewrite can bring the kettle in
    embed = {PROBE["text"]: np.array([0, 1.0, 0]), "copper kettle leak": np.array([1.0, 0, 0])}.__getitem__
    seen = []

    def rerank(query, docs):
        seen.append(query)
        return _overlap(query, docs)

    got = search.recall_rank(DOCS, PROBE, VECS, embed, rerank, ["copper kettle leak"], 3)
    assert got[0][0] == "kettle" and "copper kettle leak" in seen[0]
    plain = search.recall_rank(DOCS, PROBE, VECS, embed, lambda q, d: [float("boat" in x) for x in d], [], 3)
    assert plain[0][0] == "boat"


def test_exact_words_can_bring_in_what_meaning_missed(monkeypatch):
    monkeypatch.setattr(search.load_recall(), "DENSE_TOP_K", 1)
    probe = {**PROBE, "text": "The hedge again."}
    pool = []
    search.recall_rank(DOCS, probe, VECS, lambda _t: np.array([1.0, 0, 0]),
                       lambda q, d: pool.extend(d) or [0.0] * len(d), [], 3)
    assert any("hedge" in d for d in pool) and any("kettle" in d for d in pool) and len(pool) == 2
