import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src.tree.cart import DecisionTree
from src.tree.pruning import f1_mjera, ocijeni_alphe, odaberi_alpha, podrezi, putanja_podrezivanja


def podaci(seed=42, n=600, buka=0.0):
    return make_classification(n_samples=n, n_features=6, n_informative=4, flip_y=buka, random_state=seed)


def tocnost(model, X, y):
    return (model.predict(X) == y).mean()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kriterij", ["gini", "entropy"])
@pytest.mark.parametrize("dubina", [3, 4])
def test_putanja_i_podrezivanje_kao_sklearn(seed, kriterij, dubina):
    X, y = podaci(seed)
    m = DecisionTree(max_depth=dubina, criterion=kriterij).fit(X, y)
    sk = DecisionTreeClassifier(max_depth=dubina, criterion=kriterij, random_state=0)
    p = sk.cost_complexity_pruning_path(X, y)
    alphe, rizici, _ = putanja_podrezivanja(m, mjera="necistoca")
    assert alphe == pytest.approx(p.ccp_alphas, abs=1e-12)
    assert rizici == pytest.approx(p.impurities, abs=1e-12)
    for a in (alphe[:-1] + alphe[1:]) / 2:
        nase = podrezi(m, a, mjera="necistoca")
        njihovo = DecisionTreeClassifier(max_depth=dubina, criterion=kriterij, ccp_alpha=a, random_state=0).fit(X, y)
        assert nase.broj_listova() == njihovo.get_n_leaves()
        assert (nase.predict(X) == njihovo.predict(X)).all()


@pytest.mark.parametrize("mjera", ["pogreska", "necistoca"])
def test_svojstva_putanje(mjera):
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=None).fit(X, y)
    alphe, rizici, listovi = putanja_podrezivanja(m, mjera=mjera)
    assert alphe[0] == 0.0
    assert np.all(np.diff(alphe) > 0)
    assert np.all(np.diff(rizici) >= -1e-12)
    assert np.all(np.diff(listovi) < 0)
    assert listovi[-1] == 1
    assert listovi[0] <= m.broj_listova()


@pytest.mark.parametrize("mjera", ["pogreska", "necistoca"])
def test_podrezi_na_alphama_iz_putanje(mjera):
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=8).fit(X, y)
    alphe, _, listovi = putanja_podrezivanja(m, mjera=mjera)
    for a, L in zip(alphe, listovi):
        assert podrezi(m, a, mjera=mjera).broj_listova() == L


def test_vece_alpha_daje_manje_stablo():
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=None).fit(X, y)
    listovi = [podrezi(m, a).broj_listova() for a in np.linspace(0, 0.05, 30)]
    assert all(a >= b for a, b in zip(listovi, listovi[1:]))


def test_podrezi_ne_mijenja_original():
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=6).fit(X, y)
    prije = (m.broj_listova(), m.predict(X).copy())
    p = podrezi(m, 0.01)
    assert p is not m and p.broj_listova() < m.broj_listova()
    assert m.broj_listova() == prije[0]
    assert (m.predict(X) == prije[1]).all()


def test_velika_alpha_ostavlja_samo_korijen():
    X, y = podaci()
    p = podrezi(DecisionTree(max_depth=5).fit(X, y), 1e9)
    assert p.broj_listova() == 1 and p.visina() == 0
    assert (p.predict(X) == np.bincount(y).argmax()).all()


def test_alpha_0():
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=None, min_samples_split=10).fit(X, y)
    assert podrezi(m, 0.0, mjera="necistoca").broj_listova() == m.broj_listova()
    p = podrezi(m, 0.0, mjera="pogreska")
    assert p.broj_listova() <= m.broj_listova()
    assert tocnost(p, X, y) == tocnost(m, X, y)


def test_ocijeni_alphe_cuva_redoslijed():
    X, y = podaci(buka=0.2)
    m = DecisionTree(max_depth=6).fit(X[:400], y[:400])
    alphe = [0.02, 0.0, 0.005, 1.0]
    listovi, f1 = ocijeni_alphe(m, X[400:], y[400:], alphe)
    for a, L, f in zip(alphe, listovi, f1):
        p = podrezi(m, a)
        assert p.broj_listova() == L
        assert f1_mjera(y[400:], p.predict(X[400:])) == pytest.approx(f)


def test_odaberi_alpha_najbolji_f1_na_validaciji():
    X, y = podaci(buka=0.3, n=1500)
    Xtr, ytr, Xval, yval = X[:1000], y[:1000], X[1000:], y[1000:]
    m = DecisionTree(max_depth=None).fit(Xtr, ytr)
    alphe = putanja_podrezivanja(m)[0]
    a = odaberi_alpha(m, Xval, yval, alphe)
    assert a in alphe
    _, f1 = ocijeni_alphe(m, Xval, yval, alphe)
    assert f1_mjera(yval, podrezi(m, a).predict(Xval)) == pytest.approx(f1.max())
    assert f1.max() > f1[0]
    assert odaberi_alpha(m, Xval, yval) == a


def test_odaberi_alpha_kod_jednakog_f1_bira_vecu():
    X, y = podaci()
    m = DecisionTree(max_depth=4).fit(X, y)
    assert odaberi_alpha(m, X, y, [5.0, 1e6, 10.0]) == 1e6


def test_f1_mjera_kao_sklearn():
    rng = np.random.default_rng(42)
    y, y_hat = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    assert f1_mjera(y, y_hat) == pytest.approx(f1_score(y, y_hat))
    assert f1_mjera(y, y_hat, pozitivna=0) == pytest.approx(f1_score(y, y_hat, pos_label=0))
    assert f1_mjera(np.array([1, 0, 1]), np.array([0, 0, 0])) == 0.0


def test_neispravna_upotreba():
    X, y = podaci()
    m = DecisionTree(max_depth=3).fit(X, y)
    with pytest.raises(ValueError):
        podrezi(m, -0.1)
    with pytest.raises(ValueError):
        podrezi(m, 0.1, mjera="abc")
    with pytest.raises(ValueError):
        odaberi_alpha(m, X, y, [])
    with pytest.raises(RuntimeError):
        podrezi(DecisionTree(), 0.1)
