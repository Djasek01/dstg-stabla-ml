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


def gruba_sila(X, y, kriterij):
    najbolji = -np.inf
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for theta in (v[:-1] + v[1:]) / 2:
            najbolji = max(najbolji, dobitak(y, X[:, j] <= theta, kriterij=kriterij))
    return najbolji


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("kriterij", [gini, entropija])
def test_najbolja_podjela_jednaka_grubom_pretrazivanju(seed, kriterij):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 8, size=(60, 3)).astype(float)
    y = rng.integers(0, 3, size=60)
    j, theta, d = najbolja_podjela(X, y, kriterij=kriterij)
    assert d == pytest.approx(gruba_sila(X, y, kriterij))
    assert dobitak(y, X[:, j] <= theta, kriterij=kriterij) == pytest.approx(d)


def test_najbolja_podjela_samo_zadani_atributi():
    X = np.array([[1.0, 5.0], [2.0, 1.0], [3.0, 6.0], [10.0, 2.0], [11.0, 7.0], [12.0, 3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert najbolja_podjela(X, y)[0] == 0
    assert najbolja_podjela(X, y, atributi=np.array([1]))[0] == 1


def test_najbolja_podjela_bez_moguce_podjele():
    assert najbolja_podjela(np.ones((5, 2)), np.array([0, 1, 0, 1, 1])) == (None, None, 0.0)
    assert najbolja_podjela(np.array([[3.0]]), np.array([1])) == (None, None, 0.0)
    assert najbolja_podjela(np.zeros((0, 2)), np.array([], dtype=int)) == (None, None, 0.0)
    X = np.array([[1.0], [2.0], [3.0]])
    assert najbolja_podjela(X, np.array([0, 1, 1]), atributi=np.array([], dtype=int)) == (None, None, 0.0)


def test_najbolja_podjela_xor_vraca_podjelu_s_nultim_dobitkom():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, dtype=float)
    y = np.array([0, 1, 1, 0] * 5)
    j, theta, d = najbolja_podjela(X, y)
    assert j is not None and 0.0 < theta < 1.0
    assert d == pytest.approx(0.0)


def test_najbolja_podjela_kriterij_kao_tekst():
    X, y = make_classification(n_samples=200, n_features=4, random_state=42)
    assert najbolja_podjela(X, y, kriterij="entropy") == najbolja_podjela(X, y, kriterij=entropija)
    assert najbolja_podjela(X, y, kriterij="gini") == najbolja_podjela(X, y)


@pytest.mark.parametrize("kriterij, funkcija", [("gini", gini), ("entropy", entropija)])
def test_najbolja_podjela_kao_sklearn_korijen(kriterij, funkcija):
    X, y = make_classification(n_samples=500, n_features=6, random_state=42)
    t = DecisionTreeClassifier(max_depth=1, criterion=kriterij, random_state=42).fit(X, y).tree_
    n, nl, nr = t.weighted_n_node_samples[:3]
    sk_dobitak = t.impurity[0] - nl / n * t.impurity[1] - nr / n * t.impurity[2]
    j, theta, d = najbolja_podjela(X, y, kriterij=funkcija)
    assert j == t.feature[0]
    assert theta == pytest.approx(t.threshold[0], abs=1e-5)
    assert d == pytest.approx(sk_dobitak, abs=1e-9)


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


def svi_vrhovi(cvor):
    yield cvor
    if not cvor.je_list:
        yield from svi_vrhovi(cvor.lijevo)
        yield from svi_vrhovi(cvor.desno)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kriterij", ["gini", "entropy"])
def test_ista_struktura_kao_sklearn_na_dubini_3(seed, kriterij):
    X, y = make_classification(n_samples=800, n_features=6, n_informative=4, random_state=seed)
    nase = DecisionTree(max_depth=3, criterion=kriterij).fit(X[:600], y[:600])
    sk = DecisionTreeClassifier(max_depth=3, criterion=kriterij, random_state=0).fit(X[:600], y[:600])
    assert nase.broj_listova() == sk.get_n_leaves()
    assert nase.visina() == sk.get_depth()
    assert (nase.predict(X[600:]) == sk.predict(X[600:])).all()


@pytest.mark.parametrize("dubina", [0, 1, 2, 5])
def test_max_depth_postovan(dubina):
    X, y = make_classification(n_samples=300, n_features=5, random_state=42)
    m = DecisionTree(max_depth=dubina).fit(X, y)
    assert m.visina() <= dubina
    if dubina == 0:
        assert m.broj_listova() == 1
        assert (m.predict(X) == np.bincount(y).argmax()).all()


def test_max_depth_none_raste_do_cistih_listova():
    X, y = make_classification(n_samples=300, n_features=5, random_state=42)
    m = DecisionTree(max_depth=None).fit(X, y)
    assert (m.predict(X) == y).all()
    assert all(v.necistoca == 0.0 for v in svi_vrhovi(m.korijen) if v.je_list)


def test_min_samples_split_postovan():
    X, y = make_classification(n_samples=300, n_features=5, random_state=42)
    m = DecisionTree(max_depth=None, min_samples_split=40).fit(X, y)
    assert all(v.n_uzoraka >= 40 for v in svi_vrhovi(m.korijen) if not v.je_list)
    assert DecisionTree(min_samples_split=301).fit(X, y).broj_listova() == 1


def test_max_features_ponovljivo_i_nasumicno():
    X, y = make_classification(n_samples=300, n_features=6, random_state=42)
    a = DecisionTree(max_depth=4, max_features=2, random_state=7).fit(X, y)
    b = DecisionTree(max_depth=4, max_features=2, random_state=7).fit(X, y)
    assert (a.predict(X) == b.predict(X)).all()
    assert [v.atribut for v in svi_vrhovi(a.korijen)] == [v.atribut for v in svi_vrhovi(b.korijen)]
    korijeni = {DecisionTree(max_depth=1, max_features=1, random_state=s).fit(X, y).korijen.atribut
                for s in range(20)}
    assert len(korijeni) > 1
    svi = DecisionTree(max_depth=4).fit(X, y)
    vise = DecisionTree(max_depth=4, max_features=10, random_state=1).fit(X, y)
    assert (svi.predict(X) == vise.predict(X)).all()


def test_svaki_vrh_pamti_broj_po_klasi_i_vecinsku_klasu():
    X, y = make_classification(n_samples=300, n_features=5, random_state=42)
    m = DecisionTree(max_depth=4).fit(X, y)
    assert m.korijen.n_uzoraka == len(y)
    for v in svi_vrhovi(m.korijen):
        assert v.broj_po_klasi.sum() == v.n_uzoraka
        assert v.vecinska == m.klase_[np.argmax(v.broj_po_klasi)]
        if v.je_list:
            assert v.klasa == v.vecinska
        else:
            assert v.lijevo.n_uzoraka + v.desno.n_uzoraka == v.n_uzoraka
            assert v.klasa is None


def test_oznake_klasa_koje_nisu_0_i_1():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array(["suho", "suho", "suho", "kisa", "kisa", "kisa"])
    assert (DecisionTree(max_depth=2).fit(X, y).predict(X) == y).all()
    assert (DecisionTree(max_depth=2).fit(X, np.array([3, 3, 3, 7, 7, 7])).predict([[0.0], [20.0]]) == [3, 7]).all()


def test_vise_klasa_usporedivo_sa_sklearn():
    X, y = make_classification(n_samples=900, n_features=8, n_informative=5, n_classes=3, random_state=42)
    nase = (DecisionTree(max_depth=6).fit(X[:600], y[:600]).predict(X[600:]) == y[600:]).mean()
    sk = (DecisionTreeClassifier(max_depth=6, random_state=42).fit(X[:600], y[:600]).predict(X[600:]) == y[600:]).mean()
    assert abs(nase - sk) < 0.05


def test_konstantni_atributi_daju_list_s_vecinskom_klasom():
    m = DecisionTree().fit(np.ones((5, 3)), np.array([0, 1, 1, 0, 1]))
    assert m.broj_listova() == 1 and m.visina() == 0
    assert (m.predict(np.zeros((2, 3))) == 1).all()


def test_neispravna_upotreba():
    with pytest.raises(RuntimeError):
        DecisionTree().predict(np.zeros((1, 2)))
    with pytest.raises(RuntimeError):
        DecisionTree().visina()
    m = DecisionTree().fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]))
    with pytest.raises(ValueError):
        m.predict(np.zeros((1, 3)))
    with pytest.raises(ValueError):
        DecisionTree(criterion="abc").fit(np.zeros((2, 1)), np.array([0, 1]))
    with pytest.raises(ValueError):
        DecisionTree().fit(np.zeros((3, 1)), np.array([0, 1]))
