"""Slučajna šuma: B stabala na bootstrap uzorcima + većinsko glasanje.  [Dio C — Antonio, issue #20]

Koristi DecisionTree iz src/tree/cart.py s max_features = floor(sqrt(m)).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.tree.cart import DecisionTree


class RandomForest:
    def __init__(self, n_estimators: int = 50, max_depth: int = 10,
                 max_features: Optional[int] = None, random_state: Optional[int] = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.stabla: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        """Za b = 1..B: bootstrap uzorak (n izvlačenja s ponavljanjem), nauči stablo."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        n, m = X.shape
        k = self.max_features or max(1, int(np.sqrt(m)))
        rng = np.random.default_rng(self.random_state)
        self.klase_ = np.unique(y)
        self.stabla = []
        for _ in range(self.n_estimators):
            uzorak = rng.integers(0, n, size=n)
            # svako stablo dobiva svoj seed: slučajan izbor atributa u čvorovima je različit, ali ponovljiv
            stablo = DecisionTree(max_depth=self.max_depth, max_features=k,
                                  random_state=int(rng.integers(2**32)))
            self.stabla.append(stablo.fit(X[uzorak], y[uzorak]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Većinsko glasanje svih stabala (kod izjednačenja pobjeđuje manja oznaka klase)."""
        glasovi = np.stack([s.predict(X) for s in self.stabla])                  # (B, n)
        broj = (glasovi[None, :, :] == self.klase_[:, None, None]).sum(axis=1)   # (K, n)
        return self.klase_[broj.argmax(axis=0)]
