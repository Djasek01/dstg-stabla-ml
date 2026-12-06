"""Cost-complexity podrezivanje: R_α(T) = R(T) + α · |listovi(T)|.  [Dio B — Rafael, issue #13]"""
from __future__ import annotations

import numpy as np

from src.tree.cart import DecisionTree


def podrezi(model: DecisionTree, alpha: float) -> DecisionTree:
    """TODO: vrati podrezano stablo za zadani α (weakest-link pruning)."""
    raise NotImplementedError


def odaberi_alpha(model: DecisionTree, X_val: np.ndarray, y_val: np.ndarray,
                  alphe: list[float]) -> float:
    """TODO: α s najboljim F1 na validacijskom skupu."""
    raise NotImplementedError
