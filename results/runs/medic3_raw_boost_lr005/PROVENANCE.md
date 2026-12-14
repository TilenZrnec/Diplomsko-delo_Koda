# medic3_raw_boost_lr005 — stopnja učenja 0,05 za XGBoost in LightGBM na Medic3 (220 razredov), 2026-12-11

Dodatni poskus po mentorjevih pripombah k prvemu osnutku (CLAUDE.md, What is next,
korak 9): štiri vnaprej določene različice (stopnja učenja 0,05 z 200 oziroma 500
drevesi, vse drugo privzeto) in privzeta XGBoost in LightGBM kot preverba. To ni
uglaševanje; poročamo vse štiri. Mesto v diplomi še ni določeno (odločitev z mentorjem).

## Identifikacija (iz manifest.json in results.csv)

| Postavka | Vrednost |
|---|---|
| Repo commit | `96a3d6d` (vseh 90 vrstic), čisto delovno drevo |
| SLURM job ID | `22446819`, en task na algoritem |
| Vozlišča | šest različnih, le CPU, 8 jeder; časi algoritmov zato **niso** primerjava na istem vozlišču |
| Okolje | micromamba `~/envs/tabular3.5`, Python 3.12.13 |

## Izid in preverbe

- `merge_results.py`: **90 vrstic (6 × 15), 0 z napako.**
- Privzeti XGBoost je v vseh 15 foldih **enak** `medic3_raw_v2/combined` (Δ ROC-AUC = 0).
- Privzeti LightGBM se razlikuje za največ 0,011, kar je pričakovano: propade v obeh
  zagonih, propadli LightGBM pa ni ponovljiv do zadnje števke (CLAUDE.md, Datasets).
- `compute_metrics.py` (2026-12-13): vseh 90 učenj ima datoteko; opozorilo zaradi 14
  učenj različic LightGBM, pri katerih se ROC-AUC iz datoteke razlikuje za več kot 0,001
  (največ 0,0025; verjetnosti tik ob 0 in 1 se v float32 izenačijo). Velja `results.csv`.
  Pri različicah XGBoost je razlika 0.

## Rezultat (povprečje 15 foldov)

| Algoritem | točnost | ROC-AUC | log. izguba |
|---|---|---|---|
| xgboost (privzeti) | 0.4600 | 0.9306 | 2.4889 |
| **xgboost_lr005_n200** | 0.4813 | **0.9458** | **2.1224** |
| **xgboost_lr005_n500** | **0.4867** | 0.9453 | 2.1879 |
| lightgbm (privzeti) | 0.0514 | 0.5005 | 34.19 |
| lightgbm_lr005_n200 | 0.0886 | 0.5161 | 32.85 |
| lightgbm_lr005_n500 | 0.0734 | 0.5100 | 33.40 |
| *catboost (`medic3_raw_v2/combined`)* | 0.4824 | 0.9551 | 2.0452 |
| *tabicl (isto)* | 0.4670 | 0.9499 | 2.1438 |

Popravljeni t-test za ponovljeno prečno preverjanje; Holm čez 10 parov petih algoritmov,
v katerih različica zamenja privzeti XGBoost.

- Obe različici XGBoost sta boljši od privzetega v vseh 15 foldih pri vseh treh merah.
- **Mentorjeva vrednost 48,37 % (200 dreves, 0,05, globina 6): naša ista nastavitev da
  48,13 %**, po foldih od 47,84 do 48,41 %.
- Točnost proti CatBoost: 200 dreves ni značilno različno (p = 0,25), **500 dreves je
  značilno boljše** (+0,0043, 15/15 foldov, p = 0,0006).
- ROC-AUC in log. izguba: CatBoost ostane značilno boljši od obeh. Po ROC-AUC je
  boljši tudi TabICL; po log. izgubi je TabICL slabši od 200 in boljši od 500 dreves.
- 500 proti 200 drevesom: višja točnost (15/15), slabša log. izguba (15/15), ROC-AUC
  brez značilne razlike (p = 0,12).
- LightGBM propade tudi z obema različicama.

## Izvor številk

Številke izpiše `scripts/analyze_boost_lr005.py` (2026-12-14) v `summary/boost_report.txt` in
`summary/boost_*.csv`, z istimi testi kot v diplomi (`src/stats.py`). Prva analiza
(2026-12-13) je bila narejena z začasnim skriptom; skript jo ponovi brez razlik. Privzeti
LightGBM je v tabeli zgoraj iz tega zagona, v `boost_overall.csv` pa iz reference (številka
v diplomi); ker propade, se malenkost razlikujeta.

## Napovedi

`predictions/` (90 datotek `.npz`) ni v gitu in ne sme biti (zaupno). Kopiji ob nastanku
te datoteke: Arnes in prenosnik (število datotek preverjeno). Na USB-ključ in Kremen jih
kopira uporabnik.

## Opravila SLURM

| Task | Algoritem | Trajanje | MaxRSS | Vozlišče | Izid |
|---|---|---|---|---|---|
| 22446819_0 | xgboost | 01:14:20 | 2,2 GiB | wn030 | COMPLETED |
| 22446819_1 | xgboost_lr005_n200 | 02:04:33 | 2,5 GiB | wn037 | COMPLETED |
| 22446819_2 | xgboost_lr005_n500 | 05:26:02 | 3,3 GiB | wn022 | COMPLETED |
| 22446819_3 | lightgbm | 00:24:59 | 2,2 GiB | wn024 | COMPLETED |
| 22446819_4 | lightgbm_lr005_n200 | 00:44:15 | 2,1 GiB | wn169 | COMPLETED |
| 22446819_5 | lightgbm_lr005_n500 | 01:20:40 | 2,1 GiB | wn039 | COMPLETED |

Brez ponovnih oddaj. Celotni izpis: `sacct.txt`.
