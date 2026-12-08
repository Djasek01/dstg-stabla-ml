"""Eksperimenti E1–E4.  [Dio C — Antonio, issue #19 i #21]

E1  F1 / točnost u ovisnosti o max_depth (prije i nakon podrezivanja)
E2  Gini vs entropija; naše stablo vs sklearn
E3  jedno stablo vs slučajna šuma (B = 10, 50, 100)
E4  globalni model vs model po klimatskoj skupini (oznake iz dijela A)

Svaki eksperiment sprema tablicu u report/ i sliku u figures/.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.data.features import NE_ATRIBUTI
from src.eval.metrics import bazni_persistencija, bazni_vecinska, metrike, vremenska_podjela
from src.tree.cart import DecisionTree
from src.tree.pruning import odaberi_alpha, podrezi

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "processed" / "dataset.csv"
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "figures"
CILJ = "kisa_sutra"

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def _podaci() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return vremenska_podjela(pd.read_csv(DATASET, parse_dates=["datum"]))


def _Xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    # NE_ATRIBUTI izbacuje ciljeve dana t+1 (npr. oborina_sutra_mm) — inače bi model "vidio" sutrašnju kišu
    atributi = [c for c in df.columns if c not in NE_ATRIBUTI]
    return df[atributi].to_numpy(dtype=float), df[CILJ].to_numpy(dtype=int)


def bazni_modeli() -> pd.DataFrame:
    """Metrike baznih modela na validacijskom skupu (2023) — donja granica za stablo i šumu."""
    train, val, _ = _podaci()
    y_val = val[CILJ].to_numpy(dtype=int)
    tablica = pd.DataFrame({
        "vecinska_klasa": metrike(y_val, bazni_vecinska(train[CILJ].to_numpy(dtype=int), len(val))),
        "persistencija": metrike(y_val, bazni_persistencija(val)),
    }).T.round(4)
    tablica.to_csv(REPORT_DIR / "bazni_modeli.csv", index_label="model")
    print(tablica)
    return tablica


def e1_dubina(dubine: range = range(1, 16)) -> pd.DataFrame:
    """F1 i točnost za max_depth 1..15 na učenju i validaciji, prije i nakon podrezivanja.

    Alpha za podrezivanje bira se na validaciji (2023), pa je F1 podrezanog stabla na validaciji
    malo optimističan; test (2024) ostaje netaknut za E3–E5.
    """
    train, val, _ = _podaci()
    (X_tr, y_tr), (X_val, y_val) = _Xy(train), _Xy(val)
    retci = []
    for d in dubine:
        stablo = DecisionTree(max_depth=d).fit(X_tr, y_tr)
        podrezano = podrezi(stablo, odaberi_alpha(stablo, X_val, y_val))
        for ime, model in (("bez podrezivanja", stablo), ("podrezano", podrezano)):
            m_tr, m_val = metrike(y_tr, model.predict(X_tr)), metrike(y_val, model.predict(X_val))
            retci.append({"max_depth": d, "model": ime, "listova": model.broj_listova(),
                          "f1_ucenje": m_tr["f1"], "f1_validacija": m_val["f1"],
                          "tocnost_ucenje": m_tr["tocnost"], "tocnost_validacija": m_val["tocnost"]})
        print(f"E1: dubina {d} gotova")
    tablica = pd.DataFrame(retci).round(4)
    tablica.to_csv(REPORT_DIR / "e1_dubina.csv", index=False)

    persistencija = metrike(y_val, bazni_persistencija(val))
    fig, osi = plt.subplots(1, 2, figsize=(11, 4))
    for os_, metrika, naslov in zip(osi, ("f1", "tocnost"), ("F1 (kiša)", "Točnost")):
        os_.axhline(persistencija[metrika], color="black", ls=":", lw=1, label="persistencija (validacija)")
        for ime, stil in (("bez podrezivanja", "-"), ("podrezano", "--")):
            t = tablica[tablica["model"] == ime]
            os_.plot(t["max_depth"], t[f"{metrika}_ucenje"], stil, color="#7f7f7f", label=f"učenje, {ime}")
            os_.plot(t["max_depth"], t[f"{metrika}_validacija"], stil, color="#d62728", label=f"validacija, {ime}")
        os_.set(xlabel="max_depth", ylabel=naslov, title=f"{naslov} u ovisnosti o dubini")
    osi[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e1_dubina.png")
    plt.close(fig)
    return tablica


def e2_kriterij_i_sklearn(dubine: tuple[int, ...] = (3, 6, 10)) -> pd.DataFrame:
    """Gini vs entropija i naše stablo vs sklearn na validaciji (2023).

    'podudarnost' = udio dana u kojima naše stablo i sklearn daju isto predviđanje (provjera ispravnosti).
    """
    train, val, _ = _podaci()
    (X_tr, y_tr), (X_val, y_val) = _Xy(train), _Xy(val)
    retci = []
    for d in dubine:
        for kriterij in ("gini", "entropy"):
            modeli = {"nase": DecisionTree(max_depth=d, criterion=kriterij),
                      "sklearn": DecisionTreeClassifier(max_depth=d, criterion=kriterij, random_state=42)}
            predvidanja, vremena = {}, {}
            for ime, model in modeli.items():
                t = time.perf_counter()
                model.fit(X_tr, y_tr)
                vremena[ime] = time.perf_counter() - t
                predvidanja[ime] = model.predict(X_val)
            podudarnost = float(np.mean(predvidanja["nase"] == predvidanja["sklearn"]))
            listova = {"nase": modeli["nase"].broj_listova(), "sklearn": modeli["sklearn"].get_n_leaves()}
            for ime in modeli:
                m = metrike(y_val, predvidanja[ime])
                retci.append({"max_depth": d, "kriterij": kriterij, "model": ime, "listova": listova[ime],
                              "f1_validacija": m["f1"], "tocnost_validacija": m["tocnost"],
                              "vrijeme_s": vremena[ime], "podudarnost": podudarnost})
    tablica = pd.DataFrame(retci).round(4)
    tablica.to_csv(REPORT_DIR / "e2_kriterij_i_sklearn.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    kombinacije = [("gini", "nase"), ("gini", "sklearn"), ("entropy", "nase"), ("entropy", "sklearn")]
    boje = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    sirina = 0.2
    x = np.arange(len(dubine))
    for i, ((kriterij, ime), boja) in enumerate(zip(kombinacije, boje)):
        t = tablica[(tablica["kriterij"] == kriterij) & (tablica["model"] == ime)]
        pomak = x + (i - 1.5) * sirina
        a1.bar(pomak, t["f1_validacija"], sirina, color=boja, label=f"{kriterij}, {ime}")
        a2.bar(pomak, t["vrijeme_s"], sirina, color=boja)
    for a in (a1, a2):
        a.set_xticks(x, [f"max_depth = {d}" for d in dubine])
    a1.set(ylabel="F1 (kiša), validacija 2023.", title="Gini vs entropija, naše vs sklearn", ylim=(0.4, 0.7))
    a2.set(ylabel="vrijeme učenja [s]", title="Vrijeme učenja")
    a1.legend(fontsize=8, ncols=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e2_kriterij_i_sklearn.png")
    plt.close(fig)
    return tablica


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
