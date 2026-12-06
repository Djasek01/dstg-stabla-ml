import itertools
import random

import networkx as nx
import pytest

from src.graph.clustering import klasteri_iz_mst, komponente
from src.graph.mst import UnionFind, kruskal, prim, tezina

# mali graf s poznatim MST-om (težina 7): 0-1 (1), 1-2 (2), 1-3 (4)
MALI = [(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (1, 3, 4.0), (2, 3, 5.0)]


def slucajni_potpuni(n, seed):
    rnd = random.Random(seed)
    return [(i, j, rnd.uniform(1, 100)) for i, j in itertools.combinations(range(n), 2)]


def nx_tezina(n, bridovi):
    G = nx.Graph()
    G.add_weighted_edges_from(bridovi)
    return nx.minimum_spanning_tree(G).size(weight="weight")


def test_union_find():
    uf = UnionFind(4)
    assert uf.union(0, 1) is True
    assert uf.union(1, 0) is False
    assert uf.find(0) == uf.find(1)
    assert uf.find(2) != uf.find(0)


@pytest.mark.parametrize("alg", [kruskal, prim])
def test_mali_graf(alg):
    T = alg(4, MALI)
    assert len(T) == 3                       # |E| = |V| - 1
    assert tezina(T) == pytest.approx(7.0)


@pytest.mark.parametrize("seed", range(5))
def test_kruskal_jednak_prim_i_networkx(seed):
    n = 20
    E = slucajni_potpuni(n, seed)
    assert tezina(kruskal(n, E)) == pytest.approx(nx_tezina(n, E))
    assert tezina(prim(n, E)) == pytest.approx(nx_tezina(n, E))


def test_komponente():
    oznake = komponente(5, [(0, 1, 1.0), (1, 2, 1.0), (3, 4, 1.0)])
    assert oznake[0] == oznake[1] == oznake[2]
    assert oznake[3] == oznake[4] != oznake[0]


def test_rezanje_mst_daje_k_skupina():
    n = 20
    T = kruskal(n, slucajni_potpuni(n, 1))
    for k in (1, 2, 3, 5):
        assert len(set(klasteri_iz_mst(n, T, k))) == k
