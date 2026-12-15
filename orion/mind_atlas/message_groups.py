"""Message clouds for the Mind Atlas card: who publishes what, and who talks to whom.

The stored concepts are a token partition, so an organ that calls no model is in none of
them. This groups the stored message contacts instead. It reads contacts that are already
stored. It writes nothing, and it is not a family tree.

One partition covers every window handed in, so a cloud keeps its place and colour while time
moves in one read. A later read holds more rows, so ids and ranks can differ between reads. Ids
are positions in this answer. Do not store them. The mass of a cloud in one window is its own
publish count in that window.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

from orion.body_atlas.organs import louvain_two_levels


def _words(channel: str) -> list[str]:
    parts = [part for part in channel.split(":") if part and part != "*"]
    return parts[1:] if len(parts) > 1 and parts[0] == "orion" else parts


def _names(groups: Mapping[int, Iterable[str]], mass: Mapping[str, float]) -> dict[int, str]:
    """The two channel words that set a group apart, weighted by its messages. No word list."""
    counts: dict[int, Counter] = {}
    for key, channels in groups.items():
        words: Counter = Counter()
        for channel in channels:
            for word in dict.fromkeys(_words(channel)):
                words[word] += mass.get(channel, 0.0)
        counts[key] = words
    seen_in: Counter = Counter(word for words in counts.values() for word in words)
    ranked = {
        key: sorted(words, key=lambda w: (-words[w] * math.log(1 + len(counts) / seen_in[w]), w))
        for key, words in counts.items()
    }
    size = {key: 2 for key in ranked}
    while True:
        out = {key: " · ".join(w.replace("_", " ") for w in ranked[key][: size[key]]) or "unnamed group" for key in ranked}
        used = Counter(out.values())
        same = [key for key in ranked if used[out[key]] > 1 and size[key] < len(ranked[key])]
        if not same:
            return out
        for key in same:  # two groups with one name each take one more word
            size[key] += 1


def message_groups(contacts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``{"clouds": [...], "concepts": [...]}``, heaviest cloud first.

    An edge is log1p(count): with raw counts the two heartbeat channels that every organ
    publishes to swallow the rest.
    """
    published: Counter = Counter()
    hops: Counter = Counter()
    for contact in contacts:
        count = int(contact.get("count") or 0)
        src, dst = str(contact.get("src") or ""), str(contact.get("dst") or "")
        if count <= 0 or not src or not dst:
            continue
        if contact.get("rail") == "bus_publish":
            published[(src, dst)] += count
        elif contact.get("rail") == "bus_hop" and src != dst:
            hops[(src, dst)] += count
    if not published:
        return {"clouds": [], "concepts": []}

    graph: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(lambda: defaultdict(float))
    for pairs, dst_kind in ((published, "channel"), (hops, "organ")):
        for (src, dst), count in pairs.items():
            a, b = ("organ", src), (dst_kind, dst)
            graph[a][b] += math.log1p(count)
            graph[b][a] += math.log1p(count)
    concept_of, cloud_of, _ = louvain_two_levels({node: dict(edges) for node, edges in graph.items()})

    mass: Counter = Counter()
    for (_, channel), count in published.items():
        mass[channel] += count
    channels: dict[int, list[str]] = defaultdict(list)
    organs: dict[int, list[str]] = defaultdict(list)
    for (kind, name), concept in concept_of.items():
        (channels if kind == "channel" else organs)[concept].append(name)

    def weight(concept: int) -> float:
        return sum(mass[channel] for channel in channels[concept])

    concept_ids = sorted(set(concept_of.values()), key=lambda c: (-weight(c), sorted(channels[c] + organs[c])))
    clouds: dict[int, list[int]] = defaultdict(list)
    for concept in concept_ids:
        clouds[cloud_of[concept]].append(concept)
    cloud_ids = sorted(clouds, key=lambda k: (-sum(weight(c) for c in clouds[k]), clouds[k]))
    concept_names = _names({c: channels[c] for c in concept_ids}, mass)
    cloud_names = _names({k: [ch for c in clouds[k] for ch in channels[c]] for k in cloud_ids}, mass)
    concept_key = {concept: f"mg:{i}" for i, concept in enumerate(concept_ids)}
    return {
        "clouds": [
            {"id": f"mc:{i}", "name": cloud_names[k], "concepts": [concept_key[c] for c in clouds[k]]}
            for i, k in enumerate(cloud_ids)
        ],
        "concepts": [
            {
                "id": concept_key[c],
                "name": concept_names[c] if channels[c] else " · ".join(sorted(organs[c])[:2]),
                "channels": sorted(channels[c], key=lambda ch: (-mass[ch], ch)),
                "organs": sorted(organs[c]),
            }
            for c in concept_ids
        ],
    }
