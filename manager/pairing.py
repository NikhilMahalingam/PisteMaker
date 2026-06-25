import heapq
import math
from collections import defaultdict


class DirectedGraph:
    def __init__(self):
        pass

    def add_edge(self, u, v, weight):
        pass

    def nodes(self):
        pass


def dijkstra(graph: DirectedGraph, source):
    """
    Dijkstra's shortest path algorithm.

    Assumes all edge weights are non-negative.
    """
    


def bellman_ford(graph: DirectedGraph, source):
    """
    Needed for Johnson's algorithm.

    Handles negative edges.
    Detects negative cycles.
    """
    


def johnson_all_pairs_shortest_paths(graph: DirectedGraph):
    """
    Johnson's algorithm.

    Steps:
    1. Add a fake source connected to every node with weight 0.
    2. Run Bellman-Ford from fake source to get potentials h[v].
    3. Reweight every edge:
          w'(u, v) = w(u, v) + h[u] - h[v]
       so all weights become non-negative.
    4. Run Dijkstra from every node.
    5. Convert distances back:
          d(u, v) = d'(u, v) - h[u] + h[v]
    """


class PairingOptimizer:
    """
    Tournament pairing optimizer.

    Possible objective:
    - pair fencers with similar ratings
    - avoid same-club matchups
    - avoid rematches
    - balance pool strength
    """

    def __init__(self):
        pass

    def pair_cost(self, fencer_a, fencer_b, ratings, previous_matches=None):
        """
        Lower cost means better pairing.
        """


    def build_pairing_graph(self, fencers, ratings, previous_matches=None):
        """
        Build graph representation for your optimizer.

        You can later use:
        - min-cost max-flow
        - shortest augmenting paths
        - Johnson's reweighting if negative costs appear
        """

    def optimize_pairings(self, fencers, ratings, previous_matches=None):
        """
        Return list of pairs:
            [(fencer_a, fencer_b), ...]
        """