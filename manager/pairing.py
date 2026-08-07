"""Shortest-path utilities and constrained tournament pairing."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import heapq
import math
from typing import Hashable, Mapping, Sequence


class DirectedGraph:
    def __init__(self) -> None:
        self.adj: dict[Hashable, list[tuple[Hashable, float]]] = defaultdict(list)

    def add_edge(self, u: Hashable, v: Hashable, weight: float) -> None:
        self.adj[u].append((v, float(weight)))
        self.adj.setdefault(v, [])

    def nodes(self) -> list[Hashable]:
        return list(self.adj)


def dijkstra(
    graph: DirectedGraph, source: Hashable
) -> tuple[dict[Hashable, float], dict[Hashable, Hashable | None]]:
    """Find shortest paths from ``source`` when every edge is non-negative."""

    if any(weight < 0 for edges in graph.adj.values() for _, weight in edges):
        raise ValueError("Dijkstra requires non-negative edge weights")
    nodes = graph.nodes()
    if source not in graph.adj:
        nodes.append(source)
    distances = {node: math.inf for node in nodes}
    parent = {node: None for node in nodes}
    distances[source] = 0.0
    heap: list[tuple[float, int, Hashable]] = [(0.0, 0, source)]
    sequence = 1

    while heap:
        current_distance, _, u = heapq.heappop(heap)
        if current_distance != distances[u]:
            continue
        for v, weight in graph.adj[u]:
            candidate = current_distance + weight
            if candidate < distances[v]:
                distances[v] = candidate
                parent[v] = u
                heapq.heappush(heap, (candidate, sequence, v))
                sequence += 1
    return distances, parent


def bellman_ford(
    graph: DirectedGraph, source: Hashable
) -> tuple[dict[Hashable, float], dict[Hashable, Hashable | None]]:
    """Find shortest paths with negative edges and reject negative cycles."""

    nodes = graph.nodes()
    if source not in graph.adj:
        nodes.append(source)
    distances = {node: math.inf for node in nodes}
    parent = {node: None for node in nodes}
    distances[source] = 0.0

    for _ in range(max(len(nodes) - 1, 0)):
        changed = False
        for u in nodes:
            if math.isinf(distances[u]):
                continue
            for v, weight in graph.adj[u]:
                candidate = distances[u] + weight
                if candidate < distances[v]:
                    distances[v] = candidate
                    parent[v] = u
                    changed = True
        if not changed:
            break

    for u in nodes:
        if math.isinf(distances[u]):
            continue
        for v, weight in graph.adj[u]:
            if distances[u] + weight < distances[v]:
                raise ValueError("negative cycle detected")
    return distances, parent


def johnson_all_pairs_shortest_paths(
    graph: DirectedGraph,
) -> dict[Hashable, dict[Hashable, float]]:
    """Compute all-pairs distances for sparse graphs with negative edges."""

    nodes = graph.nodes()
    sentinel = object()
    augmented = DirectedGraph()
    for u in nodes:
        for v, weight in graph.adj[u]:
            augmented.add_edge(u, v, weight)
        augmented.add_edge(sentinel, u, 0.0)
    potentials, _ = bellman_ford(augmented, sentinel)

    reweighted = DirectedGraph()
    for u in nodes:
        reweighted.adj.setdefault(u, [])
        for v, weight in graph.adj[u]:
            adjusted = weight + potentials[u] - potentials[v]
            reweighted.add_edge(u, v, max(0.0, adjusted))

    all_distances: dict[Hashable, dict[Hashable, float]] = {}
    for source in nodes:
        adjusted_distances, _ = dijkstra(reweighted, source)
        all_distances[source] = {
            target: (
                distance - potentials[source] + potentials[target]
                if not math.isinf(distance)
                else math.inf
            )
            for target, distance in adjusted_distances.items()
        }
    return all_distances


class PairingOptimizer:
    """Exact minimum-cost pairing for small tournament fields.

    The objective balances rating distance with configurable penalties for
    rematches, same-club bouts, and byes. Dynamic programming gives the exact
    general matching for fields up to ``max_exact_fencers``.
    """

    def __init__(
        self,
        rating_weight: float = 1.0,
        rematch_penalty: float = 400.0,
        same_club_penalty: float = 250.0,
        bye_penalty: float = 500.0,
        max_exact_fencers: int = 20,
    ) -> None:
        self.rating_weight = float(rating_weight)
        self.rematch_penalty = float(rematch_penalty)
        self.same_club_penalty = float(same_club_penalty)
        self.bye_penalty = float(bye_penalty)
        self.max_exact_fencers = int(max_exact_fencers)

    def pair_cost(
        self,
        fencer_a: str | None,
        fencer_b: str | None,
        ratings: Mapping[str, float],
        previous_matches: set[frozenset[str]] | None = None,
        clubs: Mapping[str, str] | None = None,
    ) -> float:
        if fencer_a is None or fencer_b is None:
            return self.bye_penalty
        cost = abs(float(ratings[fencer_a]) - float(ratings[fencer_b])) * self.rating_weight
        if previous_matches and frozenset((fencer_a, fencer_b)) in previous_matches:
            cost += self.rematch_penalty
        if clubs and clubs.get(fencer_a) and clubs.get(fencer_a) == clubs.get(fencer_b):
            cost += self.same_club_penalty
        return cost

    def build_pairing_graph(
        self,
        fencers: Sequence[str],
        ratings: Mapping[str, float],
        previous_matches: set[frozenset[str]] | None = None,
        clubs: Mapping[str, str] | None = None,
    ) -> DirectedGraph:
        graph = DirectedGraph()
        for index, fencer_a in enumerate(fencers):
            graph.adj.setdefault(fencer_a, [])
            for fencer_b in fencers[index + 1 :]:
                cost = self.pair_cost(
                    fencer_a, fencer_b, ratings, previous_matches, clubs
                )
                graph.add_edge(fencer_a, fencer_b, cost)
                graph.add_edge(fencer_b, fencer_a, cost)
        return graph

    def optimize_pairings(
        self,
        fencers: Sequence[str],
        ratings: Mapping[str, float],
        previous_matches: set[frozenset[str]] | None = None,
        clubs: Mapping[str, str] | None = None,
    ) -> list[tuple[str, str | None]]:
        entrants: list[str | None] = list(fencers)
        if len(set(fencers)) != len(fencers):
            raise ValueError("fencer names must be unique")
        missing = [fencer for fencer in fencers if fencer not in ratings]
        if missing:
            raise ValueError(f"missing ratings for: {', '.join(missing)}")
        if len(entrants) > self.max_exact_fencers:
            raise ValueError(
                f"exact pairing is limited to {self.max_exact_fencers} fencers"
            )
        if len(entrants) % 2:
            entrants.append(None)

        @lru_cache(maxsize=None)
        def solve(remaining: tuple[int, ...]) -> tuple[float, tuple[tuple[int, int], ...]]:
            if not remaining:
                return 0.0, ()
            first = remaining[0]
            best_cost = math.inf
            best_pairs: tuple[tuple[int, int], ...] = ()
            for offset in range(1, len(remaining)):
                second = remaining[offset]
                rest = remaining[1:offset] + remaining[offset + 1 :]
                rest_cost, rest_pairs = solve(rest)
                cost = self.pair_cost(
                    entrants[first],
                    entrants[second],
                    ratings,
                    previous_matches,
                    clubs,
                ) + rest_cost
                if cost < best_cost:
                    best_cost = cost
                    best_pairs = ((first, second),) + rest_pairs
            return best_cost, best_pairs

        _, index_pairs = solve(tuple(range(len(entrants))))
        pairings: list[tuple[str, str | None]] = []
        for first, second in index_pairs:
            a, b = entrants[first], entrants[second]
            if a is None:
                a, b = b, None
            assert a is not None
            pairings.append((a, b))
        return pairings
