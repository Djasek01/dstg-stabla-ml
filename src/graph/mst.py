"""Minimalno razapinjuće stablo: union-find, Kruskal, Prim.  [Dio A — David, issue #5 i #6]

Graf se predaje kao broj vrhova n (vrhovi 0..n-1) i lista bridova (u, v, w).
MST se vraća kao lista bridova (u, v, w) duljine n-1.
Ne koristiti networkx za računanje — samo u testovima za provjeru.

Napomena: implementacija izrađena uz pomoć AI asistenta Claude (Anthropic);
navedeno u poglavlju o metodologiji rada u završnoj dokumentaciji.
"""
from __future__ import annotations

import heapq

Brid = tuple[int, int, float]


class UnionFind:
    """Disjunktni skupovi s kompresijom puta i unijom po rangu.

    Svaki skup je korijensko stablo zapisano poljem roditelja; predstavnik skupa je korijen.
    Uz obje heuristike složenost niza od m operacija je O(m · α(n)), gdje je α inverzna
    Ackermannova funkcija (u praksi ≤ 4), tj. gotovo konstantno vrijeme po operaciji.
    """

    def __init__(self, n: int) -> None:
        self.roditelj = list(range(n))
        self.rang = [0] * n          # gornja ograda visine stabla s tim korijenom

    def find(self, x: int) -> int:
        """Vrati predstavnika (korijen) skupa kojem pripada x, uz kompresiju puta."""
        korijen = x
        while self.roditelj[korijen] != korijen:
            korijen = self.roditelj[korijen]
        # kompresija puta: svi vrhovi na putu pokazuju izravno na korijen
        while x != korijen:
            sljedeci = self.roditelj[x]
            self.roditelj[x] = korijen
            x = sljedeci
        return korijen

    def union(self, x: int, y: int) -> bool:
        """Spoji skupove od x i y. Vrati False ako su već u istom skupu (brid bi zatvorio ciklus)."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        # unija po rangu: pliće stablo objesi pod dublje, da visina ostane mala
        if self.rang[rx] < self.rang[ry]:
            rx, ry = ry, rx
        self.roditelj[ry] = rx
        if self.rang[rx] == self.rang[ry]:
            self.rang[rx] += 1
        return True


def kruskal(n: int, bridovi: list[Brid]) -> list[Brid]:
    """Kruskalov algoritam.

    Bridove obrađuje uzlazno po težini i dodaje brid ako ne zatvara ciklus (provjera union-findom).
    Ispravnost: po svojstvu reza najlakši brid koji spaja dvije različite komponente
    uvijek pripada nekom MST-u.
    Složenost: O(|E| log |E|) zbog sortiranja; union-find dio je gotovo linearan.
    """
    uf = UnionFind(n)
    stablo: list[Brid] = []
    for u, v, w in sorted(bridovi, key=lambda b: b[2]):
        if uf.union(u, v):
            stablo.append((u, v, w))
            if len(stablo) == n - 1:      # stablo s n vrhova ima n - 1 bridova
                break
    if len(stablo) != n - 1 and n > 0:
        raise ValueError("Graf nije povezan — razapinjuće stablo ne postoji.")
    return stablo


def prim(n: int, bridovi: list[Brid], start: int = 0) -> list[Brid]:
    """Primov algoritam s prioritetnim redom (binarna hrpa, heapq).

    Stablo raste iz početnog vrha; u svakom koraku dodaje se najlakši brid koji iz
    trenutnog stabla vodi u vrh izvan njega.
    Složenost: O(|E| log |V|).
    """
    if n == 0:
        return []
    susjedi: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    for u, v, w in bridovi:
        susjedi[u].append((w, v))
        susjedi[v].append((w, u))

    u_stablu = [False] * n
    u_stablu[start] = True
    hrpa = [(w, start, v) for w, v in susjedi[start]]
    heapq.heapify(hrpa)
    stablo: list[Brid] = []

    while hrpa and len(stablo) < n - 1:
        w, u, v = heapq.heappop(hrpa)
        if u_stablu[v]:
            continue                      # oba kraja već u stablu → brid bi zatvorio ciklus
        u_stablu[v] = True
        stablo.append((u, v, w))
        for w2, x in susjedi[v]:
            if not u_stablu[x]:
                heapq.heappush(hrpa, (w2, v, x))

    if len(stablo) != n - 1:
        raise ValueError("Graf nije povezan — razapinjuće stablo ne postoji.")
    return stablo


def tezina(stablo: list[Brid]) -> float:
    return sum(w for _, _, w in stablo)
