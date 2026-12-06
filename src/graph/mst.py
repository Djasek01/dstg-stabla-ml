"""Minimalno razapinjuće stablo: union-find, Kruskal, Prim.  [Dio A — David, issue #5 i #6]

Graf se predaje kao broj vrhova n (vrhovi 0..n-1) i lista bridova (u, v, w).
MST se vraća kao lista bridova (u, v, w) duljine n-1.
Ne koristiti networkx za računanje — samo u testovima za provjeru.
"""
from __future__ import annotations

Brid = tuple[int, int, float]


class UnionFind:
    """Disjunktni skupovi s kompresijom puta i unijom po rangu."""

    def __init__(self, n: int) -> None:
        self.roditelj = list(range(n))
        self.rang = [0] * n

    def find(self, x: int) -> int:
        """TODO: vrati predstavnika skupa kojem pripada x (s kompresijom puta)."""
        raise NotImplementedError

    def union(self, x: int, y: int) -> bool:
        """TODO: spoji skupove od x i y. Vrati False ako su već u istom skupu."""
        raise NotImplementedError


def kruskal(n: int, bridovi: list[Brid]) -> list[Brid]:
    """TODO: Kruskalov algoritam. Složenost O(|E| log |E|)."""
    raise NotImplementedError


def prim(n: int, bridovi: list[Brid], start: int = 0) -> list[Brid]:
    """TODO: Primov algoritam (s heapq). Mora dati istu ukupnu težinu kao kruskal."""
    raise NotImplementedError


def tezina(stablo: list[Brid]) -> float:
    return sum(w for _, _, w in stablo)
