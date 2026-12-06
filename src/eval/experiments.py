"""Eksperimenti E1–E4.  [Dio C — Antonio, issue #19 i #21]

E1  F1 / točnost u ovisnosti o max_depth (prije i nakon podrezivanja)
E2  Gini vs entropija; naše stablo vs sklearn
E3  jedno stablo vs slučajna šuma (B = 10, 50, 100)
E4  globalni model vs model po klimatskoj skupini (oznake iz dijela A)

Svaki eksperiment sprema tablicu u report/ i sliku u figures/.
"""
from __future__ import annotations


def e1_dubina():
    raise NotImplementedError


def e2_kriterij_i_sklearn():
    raise NotImplementedError


def e3_suma():
    raise NotImplementedError


def e4_globalno_vs_skupine():
    raise NotImplementedError


if __name__ == "__main__":
    for e in (e1_dubina, e2_kriterij_i_sklearn, e3_suma, e4_globalno_vs_skupine):
        try:
            e()
        except NotImplementedError:
            print(f"{e.__name__}: još nije implementirano")
