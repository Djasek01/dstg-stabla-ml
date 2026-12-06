"""Crtanje stabla i važnost atributa.  [Dio B — Rafael, issue #14]"""
from __future__ import annotations

import numpy as np

from src.tree.cart import DecisionTree


def u_graphviz(model: DecisionTree, imena_atributa: list[str], max_razina: int = 4):
    """TODO: vrati graphviz.Digraph prvih max_razina razina stabla (za sliku u izvještaju)."""
    raise NotImplementedError


def vaznost_atributa(model: DecisionTree, m: int) -> np.ndarray:
    """TODO: zbroj (n_uzoraka · smanjenje nečistoće) po atributu, normaliziran na zbroj 1."""
    raise NotImplementedError
