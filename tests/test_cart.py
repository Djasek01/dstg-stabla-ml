import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from src.tree.cart import DecisionTree, dobitak, entropija, gini, najbolja_podjela


def test_gini_i_entropija():
    assert gini(np.array([1, 1, 1, 1])) == pytest.approx(0.0)
    assert gini(np.array([0, 1, 0, 1])) == pytest.approx(0.5)
    assert entropija(np.array([0, 0, 0])) == pytest.approx(0.0)
    assert entropija(np.array([0, 1, 0, 1])) == pytest.approx(1.0)


def test_dobitak_savrsene_podjele():
    y = np.array([0, 0, 1, 1])
    assert dobitak(y, np.array([True, True, False, False])) == pytest.approx(0.5)


def test_prazan_skup_i_vise_klasa():
    assert gini(np.array([])) == 0.0
    assert entropija(np.array([])) == 0.0
    assert gini(np.array([0, 1, 2])) == pytest.approx(2 / 3)
    assert entropija(np.array([0, 1, 2, 3])) == pytest.approx(2.0)
    assert entropija(np.array([1, 1])) == 0.0


def test_dobitak_trivijalne_podjele_je_nula():
    y = np.array([0, 1, 1, 0, 1])
    assert dobitak(y, np.ones(5, dtype=bool)) == pytest.approx(0.0)
    assert dobitak(y, np.zeros(5, dtype=bool), kriterij=entropija) == pytest.approx(0.0)


def test_dobitak_entropija_savrsene_podjele():
    y = np.array([0, 0, 1, 1])
    assert dobitak(y, np.array([True, True, False, False]), kriterij=entropija) == pytest.approx(1.0)


@pytest.mark.parametrize("kriterij, funkcija", [("gini", gini), ("entropy", entropija)])
def test_necistoca_i_dobitak_kao_sklearn(kriterij, funkcija):
    X, y = make_classification(n_samples=300, n_features=4, random_state=42)
    t = DecisionTreeClassifier(max_depth=1, criterion=kriterij, random_state=42).fit(X, y).tree_
    assert funkcija(y) == pytest.approx(t.impurity[0])
    maska = X[:, t.feature[0]] <= t.threshold[0]
    n, nl, nr = t.weighted_n_node_samples[0], t.weighted_n_node_samples[1], t.weighted_n_node_samples[2]
    sk_dobitak = t.impurity[0] - nl / n * t.impurity[1] - nr / n * t.impurity[2]
    assert dobitak(y, maska, kriterij=funkcija) == pytest.approx(sk_dobitak)


def test_najbolja_podjela_jednostavno():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    j, theta, d = najbolja_podjela(X, y)
    assert j == 0 and 3.0 < theta < 10.0 and d > 0


def test_xor_treba_dubinu_2():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, dtype=float)
    y = np.array([0, 1, 1, 0] * 5)
    m = DecisionTree(max_depth=2).fit(X, y)
    assert (m.predict(X) == y).all()


def test_svojstva_binarnog_stabla():
    X, y = make_classification(n_samples=300, n_features=5, random_state=42)
    m = DecisionTree(max_depth=4).fit(X, y)
    assert m.visina() <= 4
    assert m.broj_listova() <= 2 ** m.visina()


@pytest.mark.parametrize("kriterij", ["gini", "entropy"])
def test_usporedivo_sa_sklearn(kriterij):
    X, y = make_classification(n_samples=600, n_features=6, random_state=42)
    Xtr, Xte, ytr, yte = X[:400], X[400:], y[:400], y[400:]
    nase = (DecisionTree(max_depth=5, criterion=kriterij).fit(Xtr, ytr).predict(Xte) == yte).mean()
    sk = (DecisionTreeClassifier(max_depth=5, criterion=kriterij, random_state=42)
          .fit(Xtr, ytr).predict(Xte) == yte).mean()
    assert abs(nase - sk) < 0.05
