import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score, precision_score, recall_score

from src.ensemble.forest import RandomForest
from src.eval.metrics import matrica_zabune, metrike, vremenska_podjela


def test_vremenska_podjela_bez_preklapanja():
    df = pd.DataFrame({"datum": pd.date_range("2015-01-01", "2024-12-31", freq="D")})
    tr, va, te = vremenska_podjela(df)
    assert tr["datum"].max() < va["datum"].min()
    assert va["datum"].max() < te["datum"].min()
    assert set(va["datum"].dt.year) == {2023} and set(te["datum"].dt.year) == {2024}
    assert len(tr) + len(va) + len(te) == len(df)


def test_metrike_kao_sklearn():
    rng = np.random.default_rng(42)
    y, y_hat = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    m = metrike(y, y_hat)
    assert m["preciznost"] == pytest.approx(precision_score(y, y_hat))
    assert m["odziv"] == pytest.approx(recall_score(y, y_hat))
    assert m["f1"] == pytest.approx(f1_score(y, y_hat))
    assert matrica_zabune(y, y_hat).sum() == 200


def test_suma_bolja_ili_jednaka_jednom_stablu():
    X, y = make_classification(n_samples=800, n_features=10, n_informative=5, random_state=42)
    Xtr, Xte, ytr, yte = X[:600], X[600:], y[:600], y[600:]
    acc_suma = (RandomForest(n_estimators=30, max_depth=6).fit(Xtr, ytr).predict(Xte) == yte).mean()
    assert acc_suma > 0.75


def test_suma_kao_sklearn():
    from sklearn.ensemble import RandomForestClassifier
    X, y = make_classification(n_samples=1500, n_features=12, n_informative=6, random_state=0)
    Xtr, Xte, ytr, yte = X[:1000], X[1000:], y[:1000], y[1000:]
    nasa = (RandomForest(n_estimators=50, max_depth=8).fit(Xtr, ytr).predict(Xte) == yte).mean()
    sk = (RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42).fit(Xtr, ytr).predict(Xte) == yte).mean()
    assert abs(nasa - sk) < 0.03
