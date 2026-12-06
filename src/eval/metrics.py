"""Vremenska podjela, bazni modeli i metrike.  [Dio C — Antonio, issue #17 i #18]

Podjela: učenje 2015–2022, validacija 2023, test 2024. NIKAD slučajno miješanje.
Metrike pišemo sami (provjera sa sklearn.metrics u testovima).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vremenska_podjela(df: pd.DataFrame, stupac_datuma: str = "datum"
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """TODO (issue #17): vrati (train, val, test) prema godini datuma."""
    raise NotImplementedError


def bazni_vecinska(y_train: np.ndarray, n: int) -> np.ndarray:
    """TODO (issue #18): uvijek predviđa najčešću klasu iz skupa za učenje."""
    raise NotImplementedError


def bazni_persistencija(df: pd.DataFrame) -> np.ndarray:
    """TODO (issue #18): 'sutra kao danas' — 1 ako je danas palo >= 1 mm kiše."""
    raise NotImplementedError


def matrica_zabune(y: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """TODO (issue #18): [[TN, FP], [FN, TP]]."""
    raise NotImplementedError


def metrike(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    """TODO (issue #18): točnost, preciznost, odziv, F1 (pozitivna klasa = kiša)."""
    raise NotImplementedError
