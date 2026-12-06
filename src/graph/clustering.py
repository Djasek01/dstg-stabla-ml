"""Klimatsko grupiranje gradova rezanjem MST-a.  [Dio A — David, issue #7]

Tijek: profili_gradova.csv -> standardizacija -> potpuni težinski graf K_n
       -> MST (kruskal) -> ukloni k-1 najtežih bridova -> komponente povezanosti = skupine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.graph.mst import Brid


def potpuni_graf(Z: np.ndarray) -> list[Brid]:
    """Potpuni graf: brid (i, j, ||z_i - z_j||_2) za svaki par i < j."""
    n = len(Z)
    return [(i, j, float(np.linalg.norm(Z[i] - Z[j]))) for i in range(n) for j in range(i + 1, n)]


def standardiziraj(profili: pd.DataFrame, stupci: list[str]) -> np.ndarray:
    X = profili[stupci].to_numpy(dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def komponente(n: int, bridovi: list[Brid]) -> list[int]:
    """TODO: oznaka komponente za svaki vrh (BFS ili DFS). Vrati listu duljine n."""
    raise NotImplementedError


def klasteri_iz_mst(n: int, mst: list[Brid], k: int) -> list[int]:
    """TODO: ukloni k-1 najtežih bridova iz MST-a i vrati oznake komponenti."""
    raise NotImplementedError


def predlozi_k(mst: list[Brid], k_max: int = 6) -> int:
    """TODO: predloži k prema najvećem skoku u sortiranim težinama bridova MST-a
    (dodatno provjeriti siluetnim koeficijentom u bilježnici)."""
    raise NotImplementedError
