"""Čišćenje podataka, izvedeni atributi i klimatski profili gradova.  [Dio A — David, issue #3 i #4]

Pokretanje:  python -m src.data.features
Rezultat:    data/processed/dataset.csv          (grad × dan, atributi + cilj kisa_sutra)
             data/processed/profili_gradova.csv  (jedan redak po gradu, za MST)

VAŽNO: atributi za dan t smiju koristiti samo podatke iz dana t i ranije.
Jedino cilj (kisa_sutra) gleda u dan t+1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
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
    """Ciljne varijable za dan t+1 (po gradu). Zadnji dan svakog grada se izbacuje.

    - kisa_sutra       (klasifikacija): 1 ako je oborina sljedeći dan >= 1 mm
    - temp_max_sutra   (regresija):     maksimalna temperatura sljedeći dan (°C)
    - oborina_sutra_mm (regresija):     količina oborine sljedeći dan (mm)
    """
    df = df.sort_values(["grad", "datum"]).copy()
    po_gradu = df.groupby("grad")
    sutra = po_gradu["precipitation_sum"].shift(-1)
    df["kisa_sutra"] = (sutra >= PRAG_KISE_MM).astype("Int64")
    df.loc[sutra.isna(), "kisa_sutra"] = pd.NA
    df["oborina_sutra_mm"] = sutra
    df["temp_max_sutra"] = po_gradu["temperature_2m_max"].shift(-1)
    return df.dropna(subset=["kisa_sutra", "temp_max_sutra"])


# stupci koji su cilj ili identifikator i NE smiju ući među atribute modela
NE_ATRIBUTI = ["grad", "datum", "lat", "lon", "kisa_sutra", "temp_max_sutra", "oborina_sutra_mm"]


def dodaj_izvedene_atribute(df: pd.DataFrame) -> pd.DataFrame:
    """Izvedeni atributi za dan t (koriste samo dan t i ranije). Pomaci se računaju po gradu."""
    df = df.sort_values(["grad", "datum"]).copy()
    po_gradu = df.groupby("grad")

    df["promjena_tlaka"] = po_gradu["pressure_msl_mean"].diff()          # t minus t-1
    df["promjena_vlage"] = po_gradu["relative_humidity_2m_mean"].diff()
    df["promjena_temp"] = po_gradu["temperature_2m_mean"].diff()
    df["oborine_jucer"] = po_gradu["precipitation_sum"].shift(1)
    df["kisa_danas"] = (df["precipitation_sum"] >= PRAG_KISE_MM).astype(int)
    df["raspon_temp"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    mjesec = df["datum"].dt.month
    df["mjesec_sin"] = np.sin(2 * np.pi * mjesec / 12)                    # cikličko kodiranje:
    df["mjesec_cos"] = np.cos(2 * np.pi * mjesec / 12)                    # prosinac je blizu siječnja

    smjer = np.deg2rad(df["wind_direction_10m_dominant"])
    df["vjetar_u"] = df["wind_speed_10m_max"] * np.sin(smjer)             # istok-zapad
    df["vjetar_v"] = df["wind_speed_10m_max"] * np.cos(smjer)             # sjever-jug

    # prvi dan svakog grada nema "jučer" -> izbaci te retke (20 od ~73 000)
    df = df.dropna(subset=["promjena_tlaka", "promjena_vlage", "promjena_temp", "oborine_jucer"])
    return df.reset_index(drop=True)


SEZONE = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def klimatski_profili(df: pd.DataFrame) -> pd.DataFrame:
    """Jedan redak po gradu: klimatski vektor značajki za težinski graf (dio s MST-om)."""
    df = df.copy()
    df["godina"] = df["datum"].dt.year
    df["sezona"] = df["datum"].dt.month.map(SEZONE)
    n_god = df["godina"].nunique()

    osnovno = df.groupby("grad").agg(
        lat=("lat", "first"), lon=("lon", "first"),
        oborina_god_mm=("precipitation_sum", lambda s: s.sum() / n_god),
        kisni_dani_god=("precipitation_sum", lambda s: (s >= PRAG_KISE_MM).sum() / n_god),
        vlaga_sr=("relative_humidity_2m_mean", "mean"),
        naoblaka_sr=("cloud_cover_mean", "mean"),
        vjetar_max_sr=("wind_speed_10m_max", "mean"),
        raspon_temp_sr=("temperature_2m_max", "mean"),
    )
    osnovno["raspon_temp_sr"] -= df.groupby("grad")["temperature_2m_min"].mean()

    sezonski_T = df.pivot_table(index="grad", columns="sezona", values="temperature_2m_mean", aggfunc="mean")
    sezonski_T = sezonski_T[["DJF", "MAM", "JJA", "SON"]].add_prefix("T_")
    sezonska_obor = df.pivot_table(index="grad", columns="sezona", values="precipitation_sum", aggfunc="sum") / n_god
    sezonska_obor = sezonska_obor[["DJF", "JJA"]].add_prefix("obor_")

    prof = osnovno.join(sezonski_T).join(sezonska_obor)
    prof["amplituda_T"] = prof["T_JJA"] - prof["T_DJF"]                   # kontinentalnost
    return prof.round(3).reset_index()


# značajke koje ulaze u udaljenost između gradova (bez lat/lon, da grupiranje bude po klimi, ne po položaju)
ZNACAJKE_PROFILA = ["oborina_god_mm", "kisni_dani_god", "vlaga_sr", "naoblaka_sr", "vjetar_max_sr",
                    "raspon_temp_sr", "T_DJF", "T_MAM", "T_JJA", "T_SON", "obor_DJF", "obor_JJA", "amplituda_T"]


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
