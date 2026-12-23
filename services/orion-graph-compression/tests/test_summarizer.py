from __future__ import annotations

from app.summarizer import structural_summary


def test_structural_line_names_the_cluster_its_size_and_three_sample_nodes():
    nodes = {
        "http://conjourney.net/orion/recall/falkor/Juniper",
        "http://conjourney.net/orion/recall/falkor/gpu-pool",
        "http://conjourney.net/orion/ns#tension",
        "turn-1",
    }
    assert structural_summary(scope="episodic", kind="community", nodes=nodes) == (
        "[structural] episodic community cluster: 4 nodes. Sample: tension, Juniper, gpu-pool."
    )


def test_names_the_falkor_federators_quote_read_as_plain_words():
    from app.federators.episodic_falkor import _to_iri

    nodes = {_to_iri(name) for name in ("a/b", "solar system", "the 'long' program")}
    line = structural_summary(scope="episodic", kind="community", nodes=nodes)
    assert line.endswith("Sample: a/b, solar system, the 'long' program.")
