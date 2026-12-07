"""Preuzimanje povijesnih vremenskih podataka za hrvatske gradove (Open-Meteo, ERA5).

Pokretanje:  python -m src.data.download
Rezultat:    data/raw/<grad>.csv  (jedan redak = jedan dan)

Izvor: Open-Meteo Historical Weather API, https://open-meteo.com/en/docs/historical-weather-api
Licenca podataka: CC BY 4.0 (navesti u referencama).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2015-01-01", "2024-12-31"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# (geografska širina, geografska dužina) — središta gradova
GRADOVI: dict[str, tuple[float, float]] = {
    "Zagreb": (45.815, 15.982),
    "Varazdin": (46.305, 16.336),
    "Cakovec": (46.384, 16.434),
    "Koprivnica": (46.163, 16.833),
    "Bjelovar": (45.898, 16.849),
    "Osijek": (45.554, 18.696),
    "Vukovar": (45.351, 19.002),
    "Slavonski_Brod": (45.160, 18.016),
    "Sisak": (45.466, 16.378),
    "Karlovac": (45.487, 15.548),
    "Ogulin": (45.266, 15.229),
    "Gospic": (44.546, 15.375),
    "Rijeka": (45.327, 14.442),
    "Pula": (44.867, 13.850),
    "Zadar": (44.119, 15.232),
    "Sibenik": (43.735, 15.890),
    "Knin": (44.041, 16.197),
    "Split": (43.508, 16.440),
    "Makarska": (43.297, 17.018),
    "Dubrovnik": (42.650, 18.094),
}

DAILY = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "precipitation_sum", "precipitation_hours",
    "wind_speed_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
]
# satne varijable koje agregiramo na dnevni prosjek
HOURLY = ["pressure_msl", "relative_humidity_2m", "cloud_cover"]


def preuzmi_grad(ime: str, lat: float, lon: float, pokusaji: int = 5) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": START, "end_date": END,
        "daily": ",".join(DAILY), "hourly": ",".join(HOURLY),
        "timezone": "Europe/Zagreb",
    }
    r = None
    for i in range(pokusaji):
        try:
            r = requests.get(URL, params=params, timeout=180)
        except requests.RequestException as e:   # timeout, prekid veze ... -> također ponovi
            cekaj = 10 * (i + 1)
            print(f"  {ime}: {type(e).__name__}, ponavljam za {cekaj} s ...")
            time.sleep(cekaj)
            continue
        if r.status_code == 200:
            break
        # 429 = previše zahtjeva (ograničenje po minuti/satu) -> pričekaj dulje
        cekaj = 65 if r.status_code == 429 else 10 * (i + 1)
        print(f"  {ime}: HTTP {r.status_code}, ponavljam za {cekaj} s ...")
        time.sleep(cekaj)
    if r is None:
        raise SystemExit(f"{ime}: nije uspjelo spajanje na Open-Meteo nakon {pokusaji} pokušaja.")
    if r.status_code == 429:
        raise SystemExit(
            "Dosegnuto ograničenje Open-Meteo API-ja (vjerojatno satno). Pričekaj ~1 sat i ponovno "
            "pokreni istu naredbu — već preuzeti gradovi se preskaču.")
    r.raise_for_status()
    js = r.json()

    dnevno = pd.DataFrame(js["daily"]).rename(columns={"time": "datum"})
    dnevno["datum"] = pd.to_datetime(dnevno["datum"])

    satno = pd.DataFrame(js["hourly"])
    satno["datum"] = pd.to_datetime(satno["time"]).dt.normalize()
    satno = (satno.drop(columns="time").groupby("datum").mean()
             .add_suffix("_mean").reset_index())

    df = dnevno.merge(satno, on="datum", how="left")
    df.insert(0, "grad", ime)
    df.insert(1, "lat", lat)
    df.insert(2, "lon", lon)
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ime, (lat, lon) in GRADOVI.items():
        izlaz = RAW_DIR / f"{ime}.csv"
        if izlaz.exists():
            print(f"{ime}: već postoji, preskačem")
            continue
        print(f"{ime}: preuzimam ...")
        df = preuzmi_grad(ime, lat, lon)
        df.to_csv(izlaz, index=False)
        print(f"  spremljeno {len(df)} dana -> {izlaz.name}")
        time.sleep(20)  # besplatni API ima ograničenje po minuti; 10 god. podataka = puno "jedinica" po zahtjevu
    print("Gotovo.")


if __name__ == "__main__":
    main()
