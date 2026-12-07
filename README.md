# Stabla u strojnom učenju — DSTG projekt

**Predviđanje oborina i klimatsko grupiranje hrvatskih gradova pomoću stabala odlučivanja i minimalnog razapinjućeg stabla**

Tim: David Jasek · Rafael Bistričić · Antonio Borjan — FOI Varaždin, 2026./2027.

## O projektu

| Dio | Nositelj | Sadržaj |
|---|---|---|
| A — Podaci i graf | David | Preuzimanje i obrada podataka, klimatski profili, Kruskal / Prim, klasteriranje rezanjem MST-a |
| B — Stablo odlučivanja | Rafael | Vlastita implementacija CART-a (Gini / entropija), podrezivanje, crtanje stabla |
| C — Šuma i evaluacija | Antonio | Vremenska podjela, bazni modeli, metrike, slučajna šuma, eksperimenti E1–E4 |

Detaljan plan: `docs/plan_rada.pdf` · Popis zadataka: `docs/ISSUES.md` (i GitHub Issues).

## Postavljanje GitHuba

```powershell
winget install --id GitHub.cli          # zatim ponovno otvori PowerShell
gh auth login                            # GitHub.com -> HTTPS -> Login with a web browser
cd dstg-stabla-ml                        # raspakirana mapa
powershell -ExecutionPolicy Bypass -File scripts\setup_github.ps1 -Rafael <github-ime> -Antonio <github-ime>
```

Skripta stvara privatni repozitorij, šalje pozivnice, postavlja labele, milestoneove (rokove faza) i 25 issueja iz `scripts/issues.json`.
Kad Rafael i Antonio prihvate pozivnicu, ponovno pokreni isto s dodatkom `-SamoDodijeli` da im se issueji dodijele.

## Pokretanje (Windows / PowerShell)

```powershell
git clone https://github.com/<korisnik>/dstg-stabla-ml.git
cd dstg-stabla-ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.data.download        # preuzima sirove podatke u data/raw/
python -m src.data.features        # gradi data/processed/dataset.csv i profili_gradova.csv
pytest                             # testovi (neimplementirano = "skipped")
```

## Struktura

```
src/data/       preuzimanje (download.py) i obrada podataka (features.py)      → A
src/graph/      union-find, Kruskal, Prim (mst.py), klasteriranje (clustering.py) → A
src/tree/       DecisionTree (cart.py), podrezivanje, crtanje stabla            → B
src/ensemble/   slučajna šuma (forest.py)                                       → C
src/eval/       vremenska podjela, bazni modeli, metrike, eksperimenti          → C
tests/          pytest testovi — definiraju što svaka funkcija mora raditi
notebooks/      EDA i eksperimenti
figures/        slike za wiki i izvještaj
```

## Pravila rada

1. `main` je uvijek ispravan. Ne radi se direktno na `main`.
2. Za svaki issue nova grana: `git checkout -b feature/<broj>-<kratki-opis>` (npr. `feature/5-kruskal`).
3. Commit poruke na hrvatskom, kratko i jasno. U poruci ili PR-u napiši `Closes #5` da se issue sam zatvori.
4. Pull Request pregledava **barem jedan** drugi član prije spajanja.
5. Testovi moraju prolaziti (GitHub Actions ih pokreće automatski).
6. `random_state = 42` svugdje gdje ima nasumičnosti.
7. Algoritme (Kruskal, Prim, CART, bagging) pišemo **sami**. scikit-learn i networkx služe samo za provjeru i crtanje.

## Podaci

Open-Meteo Historical Weather API (ERA5 reanaliza), CC BY 4.0 — https://open-meteo.com
Sirovi (`data/raw/`, 20 gradova) i obrađeni podaci (`data/processed/dataset.csv`, `profili_gradova.csv`, `skupine.csv`) nalaze se u repozitoriju, pa nakon `git pull` nije potrebno ništa preuzimati. Skripte `src.data.download` i `src.data.features` služe za ponovno generiranje.
