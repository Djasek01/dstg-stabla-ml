"""Slučajna šuma: B stabala na bootstrap uzorcima + većinsko glasanje.  [Dio C — Antonio, issue #20]

Koristi DecisionTree iz src/tree/cart.py s max_features = floor(sqrt(m)).
Dok Rafaelovo stablo nije gotovo, za razvoj se može privremeno koristiti
sklearn.tree.DecisionTreeClassifier (isto sučelje).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class RandomForest:
    def __init__(self, n_estimators: int = 50, max_depth: int = 10,
                 max_features: Optional[int] = None, random_state: Optional[int] = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.stabla: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        """TODO: za b = 1..B: bootstrap uzorak (n izvlačenja s ponavljanjem), nauči stablo."""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """TODO: većinsko glasanje svih stabala."""
        raise NotImplementedError
