import numpy as np
import pandas as pd

from src.data.features import dodaj_cilj, dodaj_izvedene_atribute, klimatski_profili


def sinteticki(n=40):
    dani = pd.date_range("2020-01-01", periods=n, freq="D")
    redovi = []
    for g, pomak in [("A", 0.0), ("B", 100.0)]:
        for i, d in enumerate(dani):
            redovi.append({"grad": g, "lat": 45.0, "lon": 16.0, "datum": d,
                           "temperature_2m_max": 10 + i % 5 + pomak, "temperature_2m_min": 2 + pomak,
                           "temperature_2m_mean": 6 + pomak, "precipitation_sum": float(i % 3),
                           "precipitation_hours": 1.0, "wind_speed_10m_max": 10.0,
                           "wind_direction_10m_dominant": 90, "shortwave_radiation_sum": 5.0,
                           "pressure_msl_mean": 1010 + i + pomak, "relative_humidity_2m_mean": 70.0,
                           "cloud_cover_mean": 50.0})
    return pd.DataFrame(redovi)


def test_cilj_gleda_sutra_unutar_grada():
    df = dodaj_cilj(sinteticki())
    a = df[df.grad == "A"].reset_index(drop=True)
    assert (a["kisa_sutra"].iloc[:-1].values == (a["precipitation_sum"].iloc[1:].values >= 1)).all()
    assert len(df) == 2 * 39                     # zadnji dan svakog grada izbačen


def test_pomaci_ne_prelaze_iz_grada_u_grad():
    df = dodaj_izvedene_atribute(dodaj_cilj(sinteticki()))
    assert df["promjena_tlaka"].abs().max() < 2  # skok s grada A na B (~100 hPa) ne smije se pojaviti
    assert df.isna().sum().sum() == 0


def test_profil_po_gradu():
    p = klimatski_profili(sinteticki(400))   # treba cijela godina (sve sezone)
    assert len(p) == 2 and {"T_DJF", "amplituda_T", "oborina_god_mm"} <= set(p.columns)


def test_regresijski_ciljevi_gledaju_sutra():
    df = dodaj_cilj(sinteticki())
    a = df[df.grad == "A"].reset_index(drop=True)
    assert (a["temp_max_sutra"].iloc[:-1].values == a["temperature_2m_max"].iloc[1:].values).all()
    assert (a["oborina_sutra_mm"].iloc[:-1].values == a["precipitation_sum"].iloc[1:].values).all()
    assert ((a["oborina_sutra_mm"] >= 1) == (a["kisa_sutra"] == 1)).all()
