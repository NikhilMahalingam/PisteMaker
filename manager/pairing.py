import heapq
import math
from collections import defaultdict


class DirectedGraph:
    def __init__(self):
        self.adj = defaultdict(list)

    def add_edge(self, u, v, weight: float):
        self.adj[u].append((v, weight))

    def nodes(self):
        out = set(self.adj.keys())

        for u in self.adj:
            for v, weight in self.adj[u]:
                out.add(v)
        return list(out)
    

def dijkstra(graph: DirectedGraph, source):
    """
    Dijkstra's shortest path algorithm on non-negative weights.

    Heap implementation for O((V + E)logV) complexity.
    """
    distances = {}
    parent = {} # Path reconstruction

    for node in graph.nodes():
        distances[node] = math.inf
        parent[node] = None

    distances[source] = 0

    minheap = [(0, source)]

    while minheap:
        curr_dist, u = heapq.heappop(minheap)

        if curr_dist != distances[u]:
            continue
    
        for v, weight in graph.adj[u]:
            new_dist = curr_dist + weight

            if new_dist < distances[v]:
                distances[v] = new_dist
                parent[v] = u
                heapq.heappush(minheap, (new_dist, v))
        return distances, parent

    


def bellman_ford(graph: DirectedGraph, source):
    """
    Needed for Johnson's algorithm.

    Handles negative edges.
    Detects negative cycles.
    """
    nodes = graph.nodes()
    distances = {}
    parent = {}

    for node in nodes:
        distances[node] = math.inf
        parent[node] = None
        distances[source] = 0

        for i in range(len(nodes) - 1):
            changed = False

            for u in nodes:
                for v, weight in graph.adj[u]:
                    if distances[u] + weight < distances[v]:
                        distances[v] = distances[u] + weight
                        parent[v] = u
                        changed = True
            
            if not changed:
                break
        
        for u in nodes:
            for v, weight in graph.adj[u]:
                if distances[u] + weight < distances[v]:
                    raise ValueError("Negative cycle detected")
        
        return distances, parent
    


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