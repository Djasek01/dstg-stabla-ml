"""Stablo odlučivanja (CART) kao korijensko binarno stablo.  [Dio B — Rafael, issue #10–#12]

Sučelje je namjerno isto kao u scikit-learnu, da dio C može koristiti
sklearn.tree.DecisionTreeClassifier dok ovo nije gotovo, a poslije samo zamijeniti klasu.

    model = DecisionTree(max_depth=5, min_samples_split=20, criterion="gini")
    model.fit(X, y)          # X: np.ndarray (n, m), y: np.ndarray (n,) s vrijednostima 0/1
    y_hat = model.predict(X)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(eq=False)
class Cvor:
    """Vrh stabla. List ima klasa != None; unutarnji vrh ima atribut, prag, lijevo, desno."""
    atribut: Optional[int] = None
    prag: Optional[float] = None
    lijevo: Optional["Cvor"] = None
    desno: Optional["Cvor"] = None
    klasa: Optional[int] = None
    n_uzoraka: int = 0
    necistoca: float = 0.0
    vecinska: Optional[int] = None
    broj_po_klasi: Optional[np.ndarray] = None

    @property
    def je_list(self) -> bool:
        return self.klasa is not None


def udjeli_klasa(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.size == 0:
        return np.empty(0)
    _, broj = np.unique(y, return_counts=True)
    return broj / y.size


def gini_iz_udjela(p: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(np.asarray(p, dtype=float) ** 2, axis=-1)


def entropija_iz_udjela(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    obrnuto = np.divide(1.0, p, out=np.ones_like(p), where=p > 0)
    return np.sum(p * np.log2(obrnuto), axis=-1)


def gini(y: np.ndarray) -> float:
    p = udjeli_klasa(y)
    if p.size == 0:
        return 0.0
    return float(gini_iz_udjela(p))


def entropija(y: np.ndarray) -> float:
    return float(entropija_iz_udjela(udjeli_klasa(y)))


KRITERIJI = {"gini": gini, "entropy": entropija}
NECISTOCA_IZ_UDJELA = {gini: gini_iz_udjela, entropija: entropija_iz_udjela}


def dobitak(y: np.ndarray, maska_lijevo: np.ndarray, kriterij=gini) -> float:
    y = np.asarray(y)
    maska = np.asarray(maska_lijevo, dtype=bool)
    if maska.shape != y.shape:
        raise ValueError("maska_lijevo mora imati isti oblik kao y")
    n = y.size
    if n == 0:
        return 0.0
    lijevo, desno = y[maska], y[~maska]
    return float(kriterij(y)
                 - lijevo.size / n * kriterij(lijevo)
                 - desno.size / n * kriterij(desno))


def najbolja_podjela(X: np.ndarray, y: np.ndarray, kriterij=gini,
                     atributi: Optional[np.ndarray] = None) -> tuple[Optional[int], Optional[float], float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X mora biti oblika (n, m), a y oblika (n,)")
    if isinstance(kriterij, str):
        kriterij = KRITERIJI[kriterij]
    necistoca = NECISTOCA_IZ_UDJELA[kriterij]
    if atributi is None:
        atributi = range(X.shape[1])

    n = y.size
    if n < 2:
        return None, None, 0.0

    _, oznake = np.unique(y, return_inverse=True)
    jednovrucno = np.eye(oznake.max() + 1)[oznake]
    ukupno = jednovrucno.sum(axis=0)
    necistoca_s = necistoca(ukupno / n)
    n_lijevo = np.arange(1, n, dtype=float)
    n_desno = n - n_lijevo

    najbolja: tuple[Optional[int], Optional[float], float] = (None, None, 0.0)
    najbolji_dobitak = -np.inf
    for j in atributi:
        poredak = np.argsort(X[:, j], kind="stable")
        x = X[poredak, j]
        valjano = x[:-1] < x[1:]
        if not valjano.any():
            continue
        lijevo = np.cumsum(jednovrucno[poredak], axis=0)[:-1]
        desno = ukupno - lijevo
        d = (necistoca_s
             - n_lijevo / n * necistoca(lijevo / n_lijevo[:, None])
             - n_desno / n * necistoca(desno / n_desno[:, None]))
        d = np.where(valjano, d, -np.inf)
        i = int(np.argmax(d))
        if d[i] > najbolji_dobitak:
            najbolji_dobitak = d[i]
            prag = (x[i] + x[i + 1]) / 2.0
            if not x[i] <= prag < x[i + 1]:
                prag = x[i]
            najbolja = (int(j), float(prag), max(float(d[i]), 0.0))
    return najbolja


class DecisionTree:
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2,
                 criterion: str = "gini", max_features: Optional[int] = None,
                 random_state: Optional[int] = None) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features      # None = svi atributi; koristi slučajna šuma
        self.random_state = random_state
        self.korijen: Optional[Cvor] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or y.size == 0:
            raise ValueError("X mora biti oblika (n, m), a y oblika (n,), uz n > 0")
        if self.criterion not in KRITERIJI:
            raise ValueError(f"criterion mora biti jedan od {sorted(KRITERIJI)}")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth mora biti >= 0 ili None")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split mora biti >= 2")
        if self.max_features is not None and self.max_features < 1:
            raise ValueError("max_features mora biti >= 1 ili None")

        self.klase_, y_kod = np.unique(y, return_inverse=True)
        self.n_atributa_ = X.shape[1]
        self._kriterij = KRITERIJI[self.criterion]
        self._rng = np.random.default_rng(self.random_state)
        self.korijen = self._izgradi(X, y_kod, 0)
        return self

    def _izgradi(self, X: np.ndarray, y: np.ndarray, dubina: int) -> Cvor:
        n = y.size
        broj = np.bincount(y, minlength=self.klase_.size)
        cvor = Cvor(n_uzoraka=n,
                    necistoca=float(NECISTOCA_IZ_UDJELA[self._kriterij](broj / n)),
                    vecinska=self.klase_[np.argmax(broj)].item(),
                    broj_po_klasi=broj)

        cist = np.count_nonzero(broj) == 1
        preduboko = self.max_depth is not None and dubina >= self.max_depth
        if cist or preduboko or n < self.min_samples_split:
            cvor.klasa = cvor.vecinska
            return cvor

        atributi = None
        if self.max_features is not None and self.max_features < self.n_atributa_:
            atributi = self._rng.choice(self.n_atributa_, size=self.max_features, replace=False)
        j, prag, _ = najbolja_podjela(X, y, self._kriterij, atributi)
        if j is None:
            cvor.klasa = cvor.vecinska
            return cvor

        lijevo = X[:, j] <= prag
        cvor.atribut, cvor.prag = j, prag
        cvor.lijevo = self._izgradi(X[lijevo], y[lijevo], dubina + 1)
        cvor.desno = self._izgradi(X[~lijevo], y[~lijevo], dubina + 1)
        return cvor

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.korijen is None:
            raise RuntimeError("Model još nije naučen: prvo pozovi fit")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_atributa_:
            raise ValueError(f"X mora biti oblika (n, {self.n_atributa_})")
        izlaz = np.empty(X.shape[0], dtype=self.klase_.dtype)
        self._spusti(self.korijen, X, np.arange(X.shape[0]), izlaz)
        return izlaz

    def _spusti(self, cvor: Cvor, X: np.ndarray, indeksi: np.ndarray, izlaz: np.ndarray) -> None:
        if indeksi.size == 0:
            return
        if cvor.je_list:
            izlaz[indeksi] = cvor.klasa
            return
        lijevo = X[indeksi, cvor.atribut] <= cvor.prag
        self._spusti(cvor.lijevo, X, indeksi[lijevo], izlaz)
        self._spusti(cvor.desno, X, indeksi[~lijevo], izlaz)

    # --- svojstva stabla (teorija grafova) ---
    def visina(self) -> int:
        return self._visina(self._naucen_korijen())

    def broj_listova(self) -> int:
        return self._broj_listova(self._naucen_korijen())

    def _naucen_korijen(self) -> Cvor:
        if self.korijen is None:
            raise RuntimeError("Model još nije naučen: prvo pozovi fit")
        return self.korijen

    @staticmethod
    def _visina(cvor: Cvor) -> int:
        if cvor.je_list:
            return 0
        return 1 + max(DecisionTree._visina(cvor.lijevo), DecisionTree._visina(cvor.desno))

    @staticmethod
    def _broj_listova(cvor: Cvor) -> int:
        if cvor.je_list:
            return 1
        return DecisionTree._broj_listova(cvor.lijevo) + DecisionTree._broj_listova(cvor.desno)
