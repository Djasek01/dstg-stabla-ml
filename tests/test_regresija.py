import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor as SklearnRegresor

from src.tree.cart import (DecisionTree, DecisionTreeRegressor, dobitak, mse,
                           najbolja_podjela_regresija)
from src.tree.export import u_graphviz, vaznost_atributa
from src.tree.pruning import podrezi, putanja_podrezivanja


def podaci(seed=0, n=400, m=5, buka=10.0):
    X, y = make_regression(n_samples=n, n_features=m, n_informative=3, noise=buka, random_state=seed)
    return X.astype(np.float32).astype(float), y


def svi_vrhovi(cvor):
    yield cvor
    if not cvor.je_list:
        yield from svi_vrhovi(cvor.lijevo)
        yield from svi_vrhovi(cvor.desno)


def podjele(cvor):
    return [(v.atribut, v.prag) for v in svi_vrhovi(cvor) if not v.je_list]


def podjele_sklearn(sk):
    t = sk.tree_
    return [(int(t.feature[i]), float(t.threshold[i])) for i in range(t.node_count) if t.children_left[i] != -1]


def gruba_sila(X, y):
    najbolji = -np.inf
    for j in range(X.shape[1]):
        vrijednosti = np.unique(X[:, j])
        for prag in (vrijednosti[:-1] + vrijednosti[1:]) / 2:
            najbolji = max(najbolji, dobitak(y, X[:, j] <= prag, kriterij=mse))
    return najbolji


def test_mse():
    assert mse(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(1.25)
    assert mse(np.array([5, 5, 5])) == 0.0
    assert mse(np.array([])) == 0.0
    X, y = podaci()
    sk = SklearnRegresor(max_depth=1).fit(X, y)
    assert mse(y) == pytest.approx(sk.tree_.impurity[0])


def test_najbolja_podjela_regresija_jednostavno():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    j, prag, d = najbolja_podjela_regresija(X, y)
    assert j == 0 and prag == pytest.approx(6.5)
    assert d == pytest.approx(mse(y))


@pytest.mark.parametrize("seed", range(5))
def test_najbolja_podjela_regresija_jednaka_grubom_pretrazivanju(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 6, size=(60, 3)).astype(float)
    y = X[:, 0] * 2 - X[:, 2] + rng.normal(0, 1, 60)
    j, prag, d = najbolja_podjela_regresija(X, y)
    assert d == pytest.approx(gruba_sila(X, y), abs=1e-12)
    assert dobitak(y, X[:, j] <= prag, kriterij=mse) == pytest.approx(d, abs=1e-12)


def test_najbolja_podjela_regresija_bez_moguce_podjele():
    assert najbolja_podjela_regresija(np.ones((5, 2)), np.arange(5.0)) == (None, None, 0.0)
    assert najbolja_podjela_regresija(np.array([[1.0]]), np.array([3.0])) == (None, None, 0.0)
    with pytest.raises(ValueError):
        najbolja_podjela_regresija(np.ones((3, 2)), np.ones(4))


def test_najbolja_podjela_regresija_samo_zadani_atributi():
    X, y = podaci(m=4)
    j, _, _ = najbolja_podjela_regresija(X, y)
    drugi = [k for k in range(4) if k != j]
    j2, _, _ = najbolja_podjela_regresija(X, y, atributi=np.array(drugi))
    assert j2 in drugi


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dubina", [1, 2, 3])
def test_ista_struktura_kao_sklearn(seed, dubina):
    X, y = podaci(seed, n=600)
    nase = DecisionTreeRegressor(max_depth=dubina).fit(X[:400], y[:400])
    sk = SklearnRegresor(max_depth=dubina, random_state=0).fit(X[:400], y[:400])
    assert nase.broj_listova() == sk.get_n_leaves()
    assert nase.visina() == sk.get_depth()
    assert [a for a, _ in podjele(nase.korijen)] == [a for a, _ in podjele_sklearn(sk)]
    assert [p for _, p in podjele(nase.korijen)] == pytest.approx([p for _, p in podjele_sklearn(sk)], abs=1e-6)
    assert nase.predict(X[400:]) == pytest.approx(sk.predict(X[400:]), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_dublje_razlike_samo_kod_jednakih_dobitaka(seed):
    X, y = podaci(seed)
    nase = DecisionTreeRegressor(max_depth=6).fit(X, y)
    t = SklearnRegresor(max_depth=6, random_state=0).fit(X, y).tree_
    usporedeno = 0

    def usporedi(cvor, i, indeksi):
        nonlocal usporedeno
        assert cvor.je_list == (t.children_left[i] == -1)
        assert cvor.vrijednost == pytest.approx(t.value[i].item())
        if cvor.je_list:
            return
        nasa = X[indeksi, cvor.atribut] <= cvor.prag
        njihova = X[indeksi, t.feature[i]] <= t.threshold[i]
        assert dobitak(y[indeksi], nasa, mse) == pytest.approx(dobitak(y[indeksi], njihova, mse), rel=1e-9)
        if (nasa == njihova).all():
            usporedeno += 1
            usporedi(cvor.lijevo, t.children_left[i], indeksi[nasa])
            usporedi(cvor.desno, t.children_right[i], indeksi[~nasa])

    usporedi(nase.korijen, 0, np.arange(y.size))
    assert usporedeno >= 0.8 * (nase.broj_listova() - 1)


def test_potpuno_izraslo_stablo_kao_sklearn():
    X, y = podaci(n=200, buka=5.0)
    nase = DecisionTreeRegressor(max_depth=None).fit(X, y)
    sk = SklearnRegresor(random_state=0).fit(X, y)
    assert nase.broj_listova() == sk.get_n_leaves() == 200
    assert nase.visina() == sk.get_depth()
    assert nase.predict(X) == pytest.approx(y, abs=1e-9)


def test_list_je_prosjek_a_necistoca_mse():
    X, y = podaci(n=300)
    m = DecisionTreeRegressor(max_depth=4).fit(X, y)

    def provjeri(cvor, indeksi):
        assert cvor.n_uzoraka == indeksi.size
        assert cvor.vrijednost == pytest.approx(y[indeksi].mean())
        assert cvor.necistoca == pytest.approx(mse(y[indeksi]))
        assert cvor.klasa is None and cvor.broj_po_klasi is None
        if not cvor.je_list:
            lijevo = X[indeksi, cvor.atribut] <= cvor.prag
            provjeri(cvor.lijevo, indeksi[lijevo])
            provjeri(cvor.desno, indeksi[~lijevo])

    provjeri(m.korijen, np.arange(y.size))


def test_predvidanje_je_realni_broj():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    m = DecisionTreeRegressor(max_depth=1).fit(X, np.array([1, 2, 10, 11]))
    y_hat = m.predict(np.array([[0.5], [2.5]]))
    assert y_hat.dtype == float
    assert y_hat == pytest.approx([1.5, 10.5])


def test_konstantna_vrijednost_daje_jedan_list():
    X, _ = podaci(n=50)
    m = DecisionTreeRegressor(max_depth=None).fit(X, np.full(50, 7.0))
    assert m.broj_listova() == 1
    assert (m.predict(X) == 7.0).all()


@pytest.mark.parametrize("dubina", [0, 2, 6])
def test_max_depth_postovan(dubina):
    X, y = podaci()
    assert DecisionTreeRegressor(max_depth=dubina).fit(X, y).visina() <= dubina


def test_min_samples_split_postovan():
    X, y = podaci()
    m = DecisionTreeRegressor(max_depth=None, min_samples_split=40).fit(X, y)
    assert all(v.n_uzoraka >= 40 for v in svi_vrhovi(m.korijen) if not v.je_list)
    sk = SklearnRegresor(min_samples_split=40, random_state=0).fit(X, y)
    assert m.broj_listova() == sk.get_n_leaves()


def test_max_features_ponovljivo():
    X, y = podaci(m=8)
    a = DecisionTreeRegressor(max_depth=6, max_features=3, random_state=1).fit(X, y)
    b = DecisionTreeRegressor(max_depth=6, max_features=3, random_state=1).fit(X, y)
    assert (a.predict(X) == b.predict(X)).all()


@pytest.mark.parametrize("seed", range(3))
def test_vaznost_atributa_kao_sklearn(seed):
    X, y = podaci(seed)
    nase = DecisionTreeRegressor(max_depth=4).fit(X, y)
    sk = SklearnRegresor(max_depth=4, random_state=0).fit(X, y)
    assert vaznost_atributa(nase) == pytest.approx(sk.feature_importances_, abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_podrezivanje_kao_sklearn(seed):
    X, y = podaci(seed, n=300)
    m = DecisionTreeRegressor(max_depth=4).fit(X, y)
    p = SklearnRegresor(max_depth=4, random_state=0).cost_complexity_pruning_path(X, y)
    alphe, rizici, listovi = putanja_podrezivanja(m, mjera="necistoca")
    assert alphe == pytest.approx(p.ccp_alphas, rel=1e-9, abs=1e-9)
    assert rizici == pytest.approx(p.impurities, rel=1e-9)
    assert listovi[0] == m.broj_listova() and listovi[-1] == 1
    for a in (alphe[:-1] + alphe[1:]) / 2:
        nase = podrezi(m, a, mjera="necistoca")
        sk = SklearnRegresor(max_depth=4, ccp_alpha=a, random_state=0).fit(X, y)
        assert nase.broj_listova() == sk.get_n_leaves()
        assert nase.predict(X) == pytest.approx(sk.predict(X), rel=1e-9)


def test_podrezivanje_po_pogreskama_nije_za_regresiju():
    X, y = podaci()
    m = DecisionTreeRegressor(max_depth=3).fit(X, y)
    with pytest.raises(ValueError):
        podrezi(m, 0.1)
    with pytest.raises(ValueError):
        putanja_podrezivanja(m, mjera="pogreska")


def test_graphviz_regresijsko_stablo():
    pytest.importorskip("graphviz")
    X, y = podaci()
    m = DecisionTreeRegressor(max_depth=2).fit(X, y)
    g = u_graphviz(m, [f"a{j}" for j in range(5)], decimale=1)
    assert g.source.count("ŷ =") == 2 * m.broj_listova() - 1
    assert f"ŷ = {m.korijen.vrijednost:.1f}" in g.source
    assert "…" not in g.source


def test_neispravna_upotreba():
    X, y = podaci()
    with pytest.raises(ValueError):
        DecisionTreeRegressor(criterion="gini").fit(X, y)
    with pytest.raises(ValueError):
        DecisionTree(criterion="mse").fit(X, y > 0)
    with pytest.raises(ValueError):
        DecisionTreeRegressor().fit(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError):
        DecisionTreeRegressor(max_depth=-1).fit(X, y)
    with pytest.raises(RuntimeError):
        DecisionTreeRegressor().predict(X)
    m = DecisionTreeRegressor(max_depth=2).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :2])
    assert DecisionTreeRegressor(criterion="squared_error").fit(X, y).visina() >= 1
