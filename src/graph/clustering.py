"""Klimatsko grupiranje gradova rezanjem MST-a.  [Dio A — David, issue #7]

Tijek: profili_gradova.csv -> standardizacija -> potpuni težinski graf K_n
       -> MST (kruskal) -> ukloni k-1 najtežih bridova -> komponente povezanosti = skupine.
Ovo je ekvivalentno hijerarhijskom single-linkage klasteriranju (Gower i Ross, 1969).

Napomena: implementacija izrađena uz pomoć AI asistenta Claude (Anthropic).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from src.graph.mst import Brid


def potpuni_graf(Z: np.ndarray) -> list[Brid]:
    """Potpuni graf: brid (i, j, ||z_i - z_j||_2) za svaki par i < j."""
    n = len(Z)
    return [(i, j, float(np.linalg.norm(Z[i] - Z[j]))) for i in range(n) for j in range(i + 1, n)]


def standardiziraj(profili: pd.DataFrame, stupci: list[str]) -> np.ndarray:
    """z-vrijednosti po stupcu. Konstantan stupac (std = 0) postaje 0, umjesto dijeljenja nulom (NaN)."""
    X = profili[stupci].to_numpy(dtype=float)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - X.mean(axis=0)) / std


def komponente(n: int, bridovi: list[Brid]) -> list[int]:
    """Oznaka komponente povezanosti za svaki vrh (BFS). Oznake su 0, 1, 2, ... redom otkrivanja."""
    susjedi: list[list[int]] = [[] for _ in range(n)]
    for u, v, _ in bridovi:
        susjedi[u].append(v)
        susjedi[v].append(u)

    oznaka = [-1] * n
    trenutna = 0
    for s in range(n):
        if oznaka[s] != -1:
            continue
        oznaka[s] = trenutna
        red = deque([s])
        while red:
            u = red.popleft()
            for v in susjedi[u]:
                if oznaka[v] == -1:
                    oznaka[v] = trenutna
                    red.append(v)
        trenutna += 1
    return oznaka


def klasteri_iz_mst(n: int, mst: list[Brid], k: int) -> list[int]:
    """Ukloni k-1 najtežih bridova iz MST-a; preostala šuma ima točno k komponenti (stabala)."""
    if not 1 <= k <= n:
        raise ValueError(f"k mora biti između 1 i {n}")
    zadrzani = sorted(mst, key=lambda b: b[2])[: len(mst) - (k - 1)]
    return komponente(n, zadrzani)


def predlozi_k(mst: list[Brid], k_max: int = 6) -> int:
    """Predloži k prema najvećem skoku u sortiranim težinama bridova MST-a.

    Ako uklonimo bridove teže od najvećeg skoka, režemo tamo gdje su skupine
    najjasnije razdvojene. Razmatra se k = 2..k_max.
    """
    w = sorted((b[2] for b in mst), reverse=True)     # najteži prvi
    if len(w) < 2:
        return 1
    najbolji_k, najveci_skok = 2, -1.0
    for k in range(2, min(k_max, len(w) + 1) + 1):
        # uklanjamo k-1 najtežih: skok između (k-1). uklonjenog i najtežeg zadržanog
        skok = w[k - 2] - w[k - 1] if k - 1 < len(w) else w[k - 2]
        if skok > najveci_skok:
            najveci_skok, najbolji_k = skok, k
    return najbolji_k
