"""Cost-complexity podrezivanje: R_α(T) = R(T) + α · |listovi(T)|.  [Dio B — Rafael, issue #13]"""
from __future__ import annotations

import copy
import heapq
from itertools import count
from typing import Optional

import numpy as np

from src.tree.cart import Cvor, DecisionTree

MJERE = ("pogreska", "necistoca")


def rizik_vrha(cvor: Cvor, n_ukupno: int, mjera: str = "pogreska") -> float:
    if mjera == "pogreska":
        if cvor.broj_po_klasi is None:
            raise ValueError("regresijsko stablo nema udio pogrešaka: koristi mjera='necistoca'")
        return float(cvor.n_uzoraka - cvor.broj_po_klasi.max()) / n_ukupno
    if mjera == "necistoca":
        return cvor.necistoca * cvor.n_uzoraka / n_ukupno
    raise ValueError(f"mjera mora biti jedna od {MJERE}")


def f1_mjera(y: np.ndarray, y_hat: np.ndarray, pozitivna=1) -> float:
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    tp = np.sum((y == pozitivna) & (y_hat == pozitivna))
    fp = np.sum((y != pozitivna) & (y_hat == pozitivna))
    fn = np.sum((y == pozitivna) & (y_hat != pozitivna))
    if tp == 0:
        return 0.0
    return float(2 * tp / (2 * tp + fp + fn))


class _NajslabijaKarika:
    def __init__(self, model: DecisionTree, mjera: str) -> None:
        if model.korijen is None:
            raise RuntimeError("Model još nije naučen: prvo pozovi fit")
        if mjera not in MJERE:
            raise ValueError(f"mjera mora biti jedna od {MJERE}")
        self.stablo = copy.deepcopy(model)
        self.korijen = self.stablo.korijen
        self.n_ukupno = self.korijen.n_uzoraka

        redoslijed: list[Cvor] = []
        self.roditelj: dict[Cvor, Cvor] = {}
        stog = [self.korijen]
        while stog:
            v = stog.pop()
            redoslijed.append(v)
            if not v.je_list:
                self.roditelj[v.lijevo] = v
                self.roditelj[v.desno] = v
                stog.append(v.desno)
                stog.append(v.lijevo)

        self.indeks = {v: i for i, v in enumerate(redoslijed)}
        self.rizik_vrha = {v: rizik_vrha(v, 1, mjera) for v in redoslijed}
        self.rizik_grane: dict[Cvor, float] = {}
        self.listovi: dict[Cvor, int] = {}
        for v in reversed(redoslijed):
            if v.je_list:
                self.rizik_grane[v] = self.rizik_vrha[v]
                self.listovi[v] = 1
            else:
                self.rizik_grane[v] = self.rizik_grane[v.lijevo] + self.rizik_grane[v.desno]
                self.listovi[v] = self.listovi[v.lijevo] + self.listovi[v.desno]

        self.uklonjeni: set[Cvor] = set()
        self.brojac = count()
        self.hrpa: list = []
        for v in redoslijed:
            if not v.je_list:
                self._dodaj(v)

    def efektivni_alpha(self, v: Cvor) -> float:
        return (self.rizik_vrha[v] - self.rizik_grane[v]) / (self.listovi[v] - 1) / self.n_ukupno

    def _dodaj(self, v: Cvor) -> None:
        heapq.heappush(self.hrpa, (self.efektivni_alpha(v), self.indeks[v], next(self.brojac), v))

    def sljedeca(self) -> Optional[tuple[float, Cvor]]:
        while self.hrpa:
            g, _, _, v = self.hrpa[0]
            if v.je_list or v in self.uklonjeni or g != self.efektivni_alpha(v):
                heapq.heappop(self.hrpa)
                continue
            return g, v
        return None

    def podrezi(self, v: Cvor) -> None:
        porast_rizika = self.rizik_vrha[v] - self.rizik_grane[v]
        manje_listova = self.listovi[v] - 1
        stog = [v.lijevo, v.desno]
        while stog:
            u = stog.pop()
            self.uklonjeni.add(u)
            if not u.je_list:
                stog.extend((u.lijevo, u.desno))
        v.klasa = v.vecinska
        v.atribut = v.prag = v.lijevo = v.desno = None
        self.rizik_grane[v] = self.rizik_vrha[v]
        self.listovi[v] = 1
        a = self.roditelj.get(v)
        while a is not None:
            self.rizik_grane[a] += porast_rizika
            self.listovi[a] -= manje_listova
            self._dodaj(a)
            a = self.roditelj.get(a)

    def podrezi_do(self, alpha: float) -> None:
        while (karika := self.sljedeca()) is not None and karika[0] <= alpha:
            self.podrezi(karika[1])

    def rizik(self) -> float:
        return self.rizik_grane[self.korijen] / self.n_ukupno

    def broj_listova(self) -> int:
        return self.listovi[self.korijen]


def podrezi(model: DecisionTree, alpha: float, mjera: str = "pogreska") -> DecisionTree:
    if alpha < 0:
        raise ValueError("alpha mora biti >= 0")
    karika = _NajslabijaKarika(model, mjera)
    karika.podrezi_do(alpha)
    return karika.stablo


def putanja_podrezivanja(model: DecisionTree, mjera: str = "pogreska"
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    karika = _NajslabijaKarika(model, mjera)
    alphe, rizici, listovi = [0.0], [karika.rizik()], [karika.broj_listova()]
    while (sljedeca := karika.sljedeca()) is not None:
        karika.podrezi(sljedeca[1])
        alpha = max(alphe[-1], sljedeca[0])
        if alpha == alphe[-1]:
            alphe.pop()
            rizici.pop()
            listovi.pop()
        alphe.append(alpha)
        rizici.append(karika.rizik())
        listovi.append(karika.broj_listova())
    return np.array(alphe), np.array(rizici), np.array(listovi)


def ocijeni_alphe(model: DecisionTree, X: np.ndarray, y: np.ndarray, alphe,
                  mjera: str = "pogreska", pozitivna=1) -> tuple[np.ndarray, np.ndarray]:
    alphe = np.asarray(alphe, dtype=float)
    if np.any(alphe < 0):
        raise ValueError("alpha mora biti >= 0")
    karika = _NajslabijaKarika(model, mjera)
    listovi = np.empty(alphe.size, dtype=int)
    f1 = np.empty(alphe.size)
    for i in np.argsort(alphe, kind="stable"):
        karika.podrezi_do(alphe[i])
        listovi[i] = karika.broj_listova()
        f1[i] = f1_mjera(y, karika.stablo.predict(X), pozitivna)
    return listovi, f1


def odaberi_alpha(model: DecisionTree, X_val: np.ndarray, y_val: np.ndarray,
                  alphe: Optional[list[float]] = None, mjera: str = "pogreska", pozitivna=1) -> float:
    if alphe is None:
        alphe = putanja_podrezivanja(model, mjera)[0]
    alphe = np.asarray(alphe, dtype=float)
    if alphe.size == 0:
        raise ValueError("alphe ne smije biti prazno")
    _, f1 = ocijeni_alphe(model, X_val, y_val, alphe, mjera, pozitivna)
    najbolji = np.flatnonzero(f1 == f1.max())
    return float(alphe[najbolji].max())
