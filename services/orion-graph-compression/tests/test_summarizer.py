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
