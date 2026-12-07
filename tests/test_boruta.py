import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.explain.boruta import atributi, pokreni_borutu, regresijske_metrike


def _sinteticki(zadatak: str, n: int = 600, seed: int = 0):
    """Dva informativna atributa (a, b) i tri čista šuma (s1, s2, s3)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=["a", "b", "s1", "s2", "s3"])
    signal = 2 * X["a"] - 1.5 * X["b"]
    y = (signal > 0).astype(int).to_numpy() if zadatak == "klasifikacija" else signal.to_numpy()
    return X, y


@pytest.mark.parametrize("zadatak", ["klasifikacija", "regresija"])
def test_boruta_potvrduje_signal_i_odbacuje_sum(zadatak):
    X, y = _sinteticki(zadatak)
    tablica, b = pokreni_borutu(X, y, zadatak, max_iter=30)
    odluka = tablica.set_index("atribut")["odluka"]
    assert odluka["a"] == "potvrđen" and odluka["b"] == "potvrđen"
    assert all(odluka[s] != "potvrđen" for s in ["s1", "s2", "s3"])
    # prag sjena zabilježen u svakoj iteraciji
    assert len(b.prag_sjena_) == len(b.importance_history_) - 1


def test_ponovljivost_uz_isti_seed():
    X, y = _sinteticki("klasifikacija", n=300)
    t1, _ = pokreni_borutu(X, y, "klasifikacija", max_iter=15, seed=3)
    t2, _ = pokreni_borutu(X, y, "klasifikacija", max_iter=15, seed=3)
    pd.testing.assert_frame_equal(t1, t2)


def test_atributi_izbacuju_ciljeve_i_identifikatore():
    df = pd.DataFrame(columns=["grad", "datum", "lat", "lon", "kisa_sutra", "temp_max_sutra",
                               "oborina_sutra_mm", "pressure_msl_mean", "kisa_danas"])
    assert atributi(df) == ["pressure_msl_mean", "kisa_danas"]


def test_regresijske_metrike_kao_sklearn():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    y_hat = y + rng.normal(scale=0.3, size=200)
    m = regresijske_metrike(y, y_hat)
    assert m["rmse"] == pytest.approx(np.sqrt(mean_squared_error(y, y_hat)))
    assert m["mae"] == pytest.approx(mean_absolute_error(y, y_hat))
    assert m["r2"] == pytest.approx(r2_score(y, y_hat))
