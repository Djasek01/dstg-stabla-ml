"""Eksperimenti E1–E4.  [Dio C — Antonio, issue #19 i #21]

E1  F1 / točnost u ovisnosti o max_depth (prije i nakon podrezivanja)
E2  Gini vs entropija; naše stablo vs sklearn
E3  jedno stablo vs slučajna šuma (B = 10, 50, 100)
E4  globalni model vs model po klimatskoj skupini (oznake iz dijela A)

Svaki eksperiment sprema tablicu u report/ i sliku u figures/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.eval.metrics import bazni_persistencija, bazni_vecinska, metrike, vremenska_podjela

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "processed" / "dataset.csv"
REPORT_DIR = ROOT / "report"
CILJ = "kisa_sutra"


def bazni_modeli() -> pd.DataFrame:
    """Metrike baznih modela na validacijskom skupu (2023) — donja granica za stablo i šumu."""
    train, val, _ = vremenska_podjela(pd.read_csv(DATASET, parse_dates=["datum"]))
    y_val = val[CILJ].to_numpy(dtype=int)
    tablica = pd.DataFrame({
        "vecinska_klasa": metrike(y_val, bazni_vecinska(train[CILJ].to_numpy(dtype=int), len(val))),
        "persistencija": metrike(y_val, bazni_persistencija(val)),
    }).T.round(4)
    tablica.to_csv(REPORT_DIR / "bazni_modeli.csv", index_label="model")
    print(tablica)
    return tablica


def e1_dubina():
    raise NotImplementedError


def e2_kriterij_i_sklearn():
    raise NotImplementedError


def e3_suma():
    raise NotImplementedError


def e4_globalno_vs_skupine():
    raise NotImplementedError


if __name__ == "__main__":
    for e in (bazni_modeli, e1_dubina, e2_kriterij_i_sklearn, e3_suma, e4_globalno_vs_skupine):
        try:
            e()
        except NotImplementedError:
            print(f"{e.__name__}: još nije implementirano")
