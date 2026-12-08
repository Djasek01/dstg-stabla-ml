"""Crtanje stabla i važnost atributa.  [Dio B — Rafael, issue #14]"""
from __future__ import annotations

from itertools import count
from typing import Optional

import numpy as np

from src.tree.cart import Cvor, DecisionTree

BOJE_KLASA = ["#fde3b6", "#bcd8f2", "#c9e8c3", "#e3cdf0", "#f6c9c9"]
BOJE_REGRESIJE = ((0xbc, 0xd8, 0xf2), (0xf6, 0xc9, 0xc9))


def _korijen(model: DecisionTree) -> Cvor:
    if model.korijen is None:
        raise RuntimeError("Model još nije naučen: prvo pozovi fit")
    return model.korijen


def _listovi(korijen: Cvor) -> list[Cvor]:
    listovi, stog = [], [korijen]
    while stog:
        v = stog.pop()
        if v.je_list:
            listovi.append(v)
        else:
            stog.extend((v.lijevo, v.desno))
    return listovi


def _boja_vrijednosti(t: float) -> str:
    return "#" + "".join(f"{round(a + t * (b - a)):02x}" for a, b in zip(*BOJE_REGRESIJE))


def u_graphviz(model: DecisionTree, imena_atributa: list[str], max_razina: int = 4,
               imena_klasa: Optional[dict] = None, decimale: int = 2):
    import graphviz

    korijen = _korijen(model)
    if len(imena_atributa) != model.n_atributa_:
        raise ValueError(f"imena_atributa mora imati {model.n_atributa_} imena")
    if max_razina < 0:
        raise ValueError("max_razina mora biti >= 0")
    regresija = korijen.broj_po_klasi is None
    if regresija:
        vrijednosti = [v.vrijednost for v in _listovi(korijen)]
        najmanja, raspon = min(vrijednosti), max(vrijednosti) - min(vrijednosti)
    else:
        imena_klasa = imena_klasa or {}
        nazivi = [str(imena_klasa.get(k, k)) for k in model.klase_]

    g = graphviz.Digraph(
        graph_attr={"ranksep": "0.35", "nodesep": "0.2"},
        node_attr={"shape": "box", "style": "rounded,filled", "fontname": "Helvetica", "fontsize": "11"},
        edge_attr={"fontname": "Helvetica", "fontsize": "10", "color": "gray40"},
    )
    oznake = count()

    def dodaj(cvor: Cvor, razina: int) -> str:
        ime = f"v{next(oznake)}"
        if regresija:
            opis = f"n = {cvor.n_uzoraka}\nŷ = {cvor.vrijednost:.{decimale}f}"
            oznaka_lista = opis
            boja = _boja_vrijednosti((cvor.vrijednost - najmanja) / raspon if raspon > 0 else 0.5)
        else:
            k = int(np.argmax(cvor.broj_po_klasi))
            raspodjela = " · ".join(f"{naziv} {u:.0%}" for naziv, u in zip(nazivi, cvor.broj_po_klasi / cvor.n_uzoraka))
            opis = f"n = {cvor.n_uzoraka}\n{raspodjela}"
            oznaka_lista = f"{nazivi[k]}\n{opis}"
            boja = BOJE_KLASA[k % len(BOJE_KLASA)]
        if cvor.je_list:
            g.node(ime, oznaka_lista, fillcolor=boja)
        elif razina >= max_razina:
            g.node(ime, f"…\n{opis}", style="rounded,dashed", color="gray55", fontcolor="gray35")
        else:
            g.node(ime, f"{imena_atributa[cvor.atribut]} ≤ {cvor.prag:.{decimale}f} ?\n{opis}",
                   fillcolor="#f2f2f2")
            g.edge(ime, dodaj(cvor.lijevo, razina + 1), label="da")
            g.edge(ime, dodaj(cvor.desno, razina + 1), label="ne")
        return ime

    dodaj(korijen, 0)
    return g


def vaznost_atributa(model: DecisionTree, m: Optional[int] = None) -> np.ndarray:
    korijen = _korijen(model)
    vaznost = np.zeros(model.n_atributa_ if m is None else m)
    stog = [korijen]
    while stog:
        v = stog.pop()
        if v.je_list:
            continue
        vaznost[v.atribut] += (v.n_uzoraka * v.necistoca
                               - v.lijevo.n_uzoraka * v.lijevo.necistoca
                               - v.desno.n_uzoraka * v.desno.necistoca)
        stog.extend((v.lijevo, v.desno))
    zbroj = vaznost.sum()
    return vaznost / zbroj if zbroj > 0 else vaznost
