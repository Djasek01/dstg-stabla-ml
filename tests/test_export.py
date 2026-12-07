import re
import shutil

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from src.tree.cart import DecisionTree
from src.tree.export import u_graphviz, vaznost_atributa

graphviz = pytest.importorskip("graphviz")


def podaci(seed=42, n=600, m=6):
    return make_classification(n_samples=n, n_features=m, n_informative=4, random_state=seed)


def vrhovi(g):
    return re.findall(r"^\s*(v\d+) \[", g.source, flags=re.M)


def bridovi(g):
    return re.findall(r"^\s*v\d+ -> v\d+", g.source, flags=re.M)


def oznake_bridova(g, oznaka):
    return len(re.findall(rf'label="?{oznaka}"?\]', g.source))


def podjele(cvor):
    if cvor.je_list:
        return []
    return [cvor.atribut] + podjele(cvor.lijevo) + podjele(cvor.desno)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kriterij", ["gini", "entropy"])
def test_vaznost_kao_sklearn(seed, kriterij):
    X, y = podaci(seed, n=800)
    X, y = X[:600], y[:600]
    nase = DecisionTree(max_depth=3, criterion=kriterij).fit(X, y)
    sk = DecisionTreeClassifier(max_depth=3, criterion=kriterij, random_state=0).fit(X, y)
    t = sk.tree_
    assert podjele(nase.korijen) == [int(t.feature[i]) for i in range(t.node_count) if t.children_left[i] != -1]
    assert vaznost_atributa(nase) == pytest.approx(sk.feature_importances_, abs=1e-12)


def test_svojstva_vaznosti():
    X, y = podaci()
    X = np.column_stack([X, np.zeros(len(y))])
    v = vaznost_atributa(DecisionTree(max_depth=5).fit(X, y))
    assert v.shape == (7,)
    assert v.sum() == pytest.approx(1.0)
    assert np.all(v >= -1e-12)
    assert v[6] == 0.0
    assert vaznost_atributa(DecisionTree(max_depth=5).fit(X, y), m=10).shape == (10,)


def test_vaznost_stabla_bez_podjele_je_nula():
    m = DecisionTree().fit(np.ones((4, 2)), np.array([0, 1, 0, 1]))
    assert (vaznost_atributa(m) == 0).all()


def test_graphviz_cijelo_malo_stablo():
    X, y = podaci()
    m = DecisionTree(max_depth=2).fit(X, y)
    imena = [f"a{j}" for j in range(6)]
    g = u_graphviz(m, imena, imena_klasa={0: "SUHO", 1: "KIŠA"})
    assert isinstance(g, graphviz.Digraph)
    assert len(vrhovi(g)) == 2 * m.broj_listova() - 1
    assert len(bridovi(g)) == len(vrhovi(g)) - 1
    assert "…" not in g.source
    korijen = m.korijen
    assert f"{imena[korijen.atribut]} ≤ {korijen.prag:.2f} ?" in g.source
    assert "SUHO" in g.source and "KIŠA" in g.source
    assert oznake_bridova(g, "da") == oznake_bridova(g, "ne") == m.broj_listova() - 1


@pytest.mark.parametrize("razine", [0, 1, 2, 3])
def test_graphviz_crta_samo_prve_razine(razine):
    X, y = podaci(n=1000)
    m = DecisionTree(max_depth=8).fit(X, y)
    g = u_graphviz(m, [f"a{j}" for j in range(6)], max_razina=razine)
    assert len(vrhovi(g)) <= 2 ** (razine + 1) - 1
    assert len(bridovi(g)) == len(vrhovi(g)) - 1
    assert ("…" in g.source) == (m.visina() > razine)


def test_graphviz_neispravna_upotreba():
    X, y = podaci()
    with pytest.raises(RuntimeError):
        u_graphviz(DecisionTree(), ["a"])
    m = DecisionTree(max_depth=2).fit(X, y)
    with pytest.raises(ValueError):
        u_graphviz(m, ["a", "b"])
    with pytest.raises(RuntimeError):
        vaznost_atributa(DecisionTree())


@pytest.mark.skipif(shutil.which("dot") is None, reason="program Graphviz (dot) nije instaliran")
def test_graphviz_iscrtava_sliku():
    X, y = podaci()
    m = DecisionTree(max_depth=3).fit(X, y)
    svg = u_graphviz(m, [f"a{j}" for j in range(6)]).pipe(format="svg")
    assert b"<svg" in svg
