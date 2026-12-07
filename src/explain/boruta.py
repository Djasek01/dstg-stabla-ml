"""Boruta: izbor važnih prediktora.  [Dio A — David, issue #39]

Pokretanje:  python -m src.explain.boruta
Rezultat:    report/boruta_<cilj>.csv            (odluka i važnost za svaki atribut)
             report/boruta_usporedba.csv         (svi atributi vs samo potvrđeni, validacija 2023)
             figures/boruta_<cilj>.png           (važnost atributa sa shadow pragom)

Algoritam (Kursa i Rudnicki, 2010):
  1. Svakom atributu doda se "sjena" (shadow): kopija stupca s nasumično permutiranim vrijednostima.
     Sjena ima istu distribuciju kao original, ali nikakvu vezu s ciljem.
  2. Slučajna šuma uči na [atributi | sjene]; prag je najveća važnost među sjenama.
  3. Atribut koji je važniji od praga dobiva "pogodak". Ponavlja se kroz više iteracija s novim
     permutacijama.
  4. Broj pogodaka ima binomnu razdiobu B(n, 1/2) ako atribut nije ništa bolji od slučajnog.
     Dvostrani test (uz Bonferronijevu korekciju) svrstava atribut u potvrđene (značajno mnogo
     pogodaka) ili odbačene (značajno malo pogodaka); ostali su neodlučeni.

Šume ovdje su scikit-learnove (BorutaPy traži feature_importances_ i brzinu za ~100 iteracija);
naše stablo i šuma (src.tree, src.ensemble) uspoređuju se sa sklearnom u eksperimentima E2/E3.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.data.features import NE_ATRIBUTI
from src.eval.metrics import metrike, vremenska_podjela

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "processed" / "dataset.csv"
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "figures"

CILJEVI = {"kisa_sutra": "klasifikacija", "temp_max_sutra": "regresija"}
ODLUKE = {1: "potvrđen", 0: "neodlučen", -1: "odbačen"}


class BorutaSaPragom(BorutaPy):
    """BorutaPy koji uz povijest važnosti pamti i prag sjena po iteraciji te konačnu odluku
    (BorutaPy ih drži samo kao lokalne varijable). Ostatak algoritma je nepromijenjen."""

    def _fit(self, X, y):
        self.prag_sjena_ = []
        self.odluka_ = None
        return super()._fit(X, y)

    def _add_shadows_get_imps(self, X, y, dec_reg):
        imp_real, imp_sha = super()._add_shadows_get_imps(X, y, dec_reg)
        self.prag_sjena_.append(float(np.percentile(imp_sha, self.perc)))
        return imp_real, imp_sha

    def _do_tests(self, dec_reg, hit_reg, _iter):
        self.odluka_ = super()._do_tests(dec_reg, hit_reg, _iter)
        return self.odluka_


def atributi(df: pd.DataFrame) -> list[str]:
    """Svi stupci osim cilja i identifikatora (NE_ATRIBUTI iz features.py)."""
    return [c for c in df.columns if c not in NE_ATRIBUTI]


def suma(zadatak: str, seed: int = 0, **kw):
    kw.setdefault("n_jobs", -1)
    if zadatak == "klasifikacija":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, **kw)
    return RandomForestRegressor(random_state=seed, **kw)


def pokreni_borutu(X: pd.DataFrame, y: np.ndarray, zadatak: str, max_iter: int = 60,
                   seed: int = 0) -> tuple[pd.DataFrame, BorutaSaPragom]:
    """Pokreni Borutu i vrati tablicu (atribut, odluka, medijan važnosti, udio pogodaka).

    Plitka stabla (max_depth=7) su preporuka autora BorutaPy: važnosti su stabilnije, a
    algoritam brži. Broj stabala ('auto') prilagođava se broju preostalih atributa.
    """
    b = BorutaSaPragom(suma(zadatak, seed, max_depth=7), n_estimators="auto",
                       max_iter=max_iter, random_state=seed)
    b.fit(X.to_numpy(dtype=float), np.asarray(y))
    povijest = b.importance_history_[1:]                       # prvi redak su nule
    prag = np.array(b.prag_sjena_)[:, None]
    with np.errstate(invalid="ignore"):
        pogoci = np.nanmean(np.where(np.isnan(povijest), np.nan, povijest > prag), axis=0)
    tablica = pd.DataFrame({
        "atribut": X.columns,
        "odluka": [ODLUKE[int(o)] for o in b.odluka_],
        "medijan_vaznosti": np.nanmedian(povijest, axis=0),
        "udio_pogodaka": pogoci,
        "rang": b.ranking_,
    }).sort_values(["rang", "medijan_vaznosti"], ascending=[True, False]).reset_index(drop=True)
    return tablica, b


def nacrtaj(b: BorutaSaPragom, imena: list[str], tablica: pd.DataFrame, naslov: str, put: Path) -> None:
    """Kutijasti dijagram važnosti kroz iteracije; crtkano = medijan praga sjena."""
    povijest = pd.DataFrame(b.importance_history_[1:], columns=imena)
    redoslijed = povijest.median().sort_values().index
    boja = {"potvrđen": "#2a9d8f", "neodlučen": "#e9c46a", "odbačen": "#e76f51"}
    odluka = tablica.set_index("atribut")["odluka"]

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(imena) + 1.5))
    podaci = [povijest[c].dropna().to_numpy() for c in redoslijed]
    vodoravno = ({"orientation": "horizontal"} if tuple(map(int, matplotlib.__version__.split(".")[:2])) >= (3, 10)
                 else {"vert": False})
    kutije = ax.boxplot(podaci, **vodoravno, patch_artist=True, widths=0.6,
                        medianprops={"color": "black"}, flierprops={"markersize": 2})
    for k, c in zip(kutije["boxes"], redoslijed):
        k.set_facecolor(boja[odluka[c]])
    ax.axvline(np.median(b.prag_sjena_), color="grey", ls="--", label="prag sjena (medijan)")
    ax.set_yticks(range(1, len(redoslijed) + 1), redoslijed)
    medijani = povijest.median().sort_values()
    if medijani.iloc[-1] > 20 * medijani.iloc[-2]:            # jedan atribut dominira -> log os
        ax.set_xscale("log")
    ax.set_xlabel("važnost (srednje smanjenje nečistoće)" + (", log os" if ax.get_xscale() == "log" else ""))
    ax.set_title(naslov)
    for o, c in boja.items():
        ax.barh([0], [0], color=c, label=o)
    ax.set_ylim(0.3, len(redoslijed) + 0.7)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(put, dpi=150)
    plt.close(fig)


def regresijske_metrike(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    ost = y - y_hat
    return {"rmse": float(np.sqrt(np.mean(ost ** 2))), "mae": float(np.mean(np.abs(ost))),
            "r2": float(1 - np.sum(ost ** 2) / np.sum((y - y.mean()) ** 2))}


def usporedi(train: pd.DataFrame, val: pd.DataFrame, cilj: str, skupovi: dict[str, list[str]],
             seed: int = 0) -> pd.DataFrame:
    """Ista šuma (200 stabala) na različitim skupovima atributa, mjereno na validaciji (2023)."""
    zadatak = CILJEVI[cilj]
    redci = {}
    for ime, stupci in skupovi.items():
        m = suma(zadatak, seed, n_estimators=200, min_samples_leaf=5)
        m.fit(train[stupci], train[cilj].to_numpy())
        y_hat = m.predict(val[stupci])
        rez = (metrike(val[cilj].to_numpy(dtype=int), y_hat) if zadatak == "klasifikacija"
               else regresijske_metrike(val[cilj], y_hat))
        redci[ime] = {"cilj": cilj, "broj_atributa": len(stupci), **rez}
    return pd.DataFrame(redci).T


def main(n_uzorak: int = 20_000, seed: int = 0) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATASET, parse_dates=["datum"])
    train, val, _ = vremenska_podjela(df)                       # test (2024) se ovdje ne dira
    stupci = atributi(df)
    # Boruta na slučajnom uzorku skupa za učenje (2015–2022): ~100 šuma na 58 000 redaka je sporo,
    # a 20 000 redaka je i dalje dovoljno za stabilne važnosti
    uzorak = train.sample(n=min(n_uzorak, len(train)), random_state=seed)

    usporedbe = []
    for cilj, zadatak in CILJEVI.items():
        tablica, b = pokreni_borutu(uzorak[stupci], uzorak[cilj].to_numpy(), zadatak, seed=seed)
        tablica.round(4).to_csv(REPORT_DIR / f"boruta_{cilj}.csv", index=False)
        nacrtaj(b, stupci, tablica, f"Boruta — {cilj} ({zadatak})", FIG_DIR / f"boruta_{cilj}.png")
        print(f"\n=== {cilj} ({zadatak}) ===")
        print(tablica.round(4).to_string(index=False))

        potvrdeni = tablica.loc[tablica["odluka"] == "potvrđen", "atribut"].tolist()
        usporedbe.append(usporedi(train, val, cilj, {"svi atributi": stupci, "potvrđeni": potvrdeni}, seed))

    usporedba = pd.concat(usporedbe).round(4)
    usporedba.to_csv(REPORT_DIR / "boruta_usporedba.csv", index_label="skup_atributa")
    print("\n=== svi atributi vs potvrđeni (validacija 2023) ===")
    print(usporedba.to_string())


if __name__ == "__main__":
    main()
