"""Deciding which nodes of a graph matter for a question."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


def rank_by_links(
    seeds: Mapping[str, float],
    links: Iterable[tuple[str, str]],
    *,
    restart: float = 0.35,
    rounds: int = 20,
) -> dict[str, float]:
    """Personalized PageRank: let importance flow from the seeds along the links.

    In each round, every node divides its importance equally among its neighbours, and a share
    of `restart` goes back to the seeds. Nodes near several seeds collect the most. A node with
    many links gives little to each, so things that are mentioned everywhere do not take over.
    A higher `restart` keeps the importance closer to the seeds.
    """
    pairs = {pair for a, b in links if a != b for pair in ((a, b), (b, a))}
    names = sorted({*seeds, *(name for pair in pairs for name in pair)})
    total = sum(seeds.values())
    if total <= 0:
        return {}
    position = {name: index for index, name in enumerate(names)}
    start = np.zeros(len(names))
    for name, weight in seeds.items():
        start[position[name]] = weight / total

    ordered = sorted(pairs)
    source = np.array([position[a] for a, _ in ordered], dtype=np.intp)
    target = np.array([position[b] for _, b in ordered], dtype=np.intp)
    degree = np.bincount(source, minlength=len(names))
    scores = start
    for _ in range(rounds):
        flow = scores[source] / degree[source]
        arrived = np.bincount(target, weights=flow, minlength=len(names))
        # What sits on nodes without links cannot flow on, so it returns to the seeds as well.
        stuck = scores[degree == 0].sum()
        scores = (1 - restart) * (arrived + stuck * start) + restart * start
    return {name: float(scores[index]) for name, index in position.items()}
