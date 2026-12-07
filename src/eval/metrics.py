"""Vremenska podjela, bazni modeli i metrike.  [Dio C — Antonio, issue #17 i #18]

Podjela: učenje 2015–2022, validacija 2023, test 2024. NIKAD slučajno miješanje.
Metrike pišemo sami (provjera sa sklearn.metrics u testovima).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vremenska_podjela(df: pd.DataFrame, stupac_datuma: str = "datum"
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Vrati (train, val, test) prema godini datuma: ≤2022, 2023, 2024."""
    godina = pd.to_datetime(df[stupac_datuma]).dt.year
    return df[godina <= 2022], df[godina == 2023], df[godina == 2024]


def bazni_vecinska(y_train: np.ndarray, n: int) -> np.ndarray:
    """Uvijek predviđa najčešću klasu iz skupa za učenje."""
    klase, broj = np.unique(y_train, return_counts=True)
    return np.full(n, klase[broj.argmax()])


def bazni_persistencija(df: pd.DataFrame) -> np.ndarray:
    """'Sutra kao danas' — 1 ako je danas palo >= 1 mm kiše (atribut kisa_danas)."""
    return df["kisa_danas"].to_numpy(dtype=int)


def matrica_zabune(y: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """[[TN, FP], [FN, TP]]."""
    y, y_hat = np.asarray(y).astype(bool), np.asarray(y_hat).astype(bool)
    return np.array([[np.sum(~y & ~y_hat), np.sum(~y & y_hat)],
                     [np.sum(y & ~y_hat), np.sum(y & y_hat)]])


def _podijeli(a: float, b: float) -> float:
    # bazni model "nikad kiša" nema pozitivnih predviđanja -> preciznost 0/0; kao sklearn, vraćamo 0
    return float(a / b) if b else 0.0


def metrike(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    """Točnost, preciznost, odziv, F1 (pozitivna klasa = kiša)."""
    (tn, fp), (fn, tp) = matrica_zabune(y, y_hat)
    preciznost = _podijeli(tp, tp + fp)
    odziv = _podijeli(tp, tp + fn)
    return {
        "tocnost": _podijeli(tp + tn, tn + fp + fn + tp),
        "preciznost": preciznost,
        "odziv": odziv,
        "f1": _podijeli(2 * preciznost * odziv, preciznost + odziv),
    }
