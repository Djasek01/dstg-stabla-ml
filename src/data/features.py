"""Čišćenje podataka, izvedeni atributi i klimatski profili gradova.  [Dio A — David, issue #3 i #4]

Pokretanje:  python -m src.data.features
Rezultat:    data/processed/dataset.csv          (grad × dan, atributi + cilj kisa_sutra)
             data/processed/profili_gradova.csv  (jedan redak po gradu, za MST)

VAŽNO: atributi za dan t smiju koristiti samo podatke iz dana t i ranije.
Jedino cilj (kisa_sutra) gleda u dan t+1.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
PRAG_KISE_MM = 1.0


def ucitaj_sirove() -> pd.DataFrame:
    datoteke = sorted(RAW_DIR.glob("*.csv"))
    if not datoteke:
        raise FileNotFoundError("Nema podataka u data/raw — prvo pokreni: python -m src.data.download")
    return pd.concat([pd.read_csv(f, parse_dates=["datum"]) for f in datoteke], ignore_index=True)


def dodaj_cilj(df: pd.DataFrame) -> pd.DataFrame:
    """kisa_sutra = 1 ako je oborina sljedeći dan >= 1 mm. Zadnji dan svakog grada se izbacuje."""
    df = df.sort_values(["grad", "datum"]).copy()
    sutra = df.groupby("grad")["precipitation_sum"].shift(-1)
    df["kisa_sutra"] = (sutra >= PRAG_KISE_MM).astype("Int64")
    df.loc[sutra.isna(), "kisa_sutra"] = pd.NA
    return df.dropna(subset=["kisa_sutra"])


def dodaj_izvedene_atribute(df: pd.DataFrame) -> pd.DataFrame:
    """TODO (issue #3): dodati izvedene atribute, npr.
    - promjena_tlaka   = pressure_msl_mean(t) - pressure_msl_mean(t-1)   (po gradu!)
    - raspon_temp      = temperature_2m_max - temperature_2m_min
    - oborine_jucer    = precipitation_sum(t-1)
    - mjesec_sin, mjesec_cos  (cikličko kodiranje mjeseca)
    - vjetar_u, vjetar_v      (komponente iz brzine i smjera)
    Zatim riješiti nedostajuće vrijednosti (prvi dan svakog grada nema 'jučer').
    """
    raise NotImplementedError


def klimatski_profili(df: pd.DataFrame) -> pd.DataFrame:
    """TODO (issue #4): jedan redak po gradu, npr.
    prosječna temperatura po godišnjim dobima (DJF, MAM, JJA, SON), ukupna godišnja oborina,
    broj kišnih dana godišnje, prosječna vlaga, prosječna brzina vjetra, godišnja amplituda temperature.
    Zadržati stupce grad, lat, lon (za kartu). Standardizacija se radi u src/graph/clustering.py.
    """
    raise NotImplementedError


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = ucitaj_sirove()
    profili = klimatski_profili(df)
    df = dodaj_izvedene_atribute(dodaj_cilj(df))
    df.to_csv(OUT_DIR / "dataset.csv", index=False)
    profili.to_csv(OUT_DIR / "profili_gradova.csv", index=False)
    print(f"dataset.csv: {len(df)} redaka, udio kišnih dana: {df['kisa_sutra'].mean():.2%}")
    print(f"profili_gradova.csv: {len(profili)} gradova")


if __name__ == "__main__":
    main()
