# medic3_160_boost_lr005 — stopnja učenja 0,05 za XGBoost in LightGBM na Medic3 (160 razredov), 2026-12-11

Dodatni poskus po mentorjevih pripombah k prvemu osnutku (CLAUDE.md, What is next,
korak 9): štiri vnaprej določene različice (stopnja učenja 0,05 z 200 oziroma 500
drevesi, vse drugo privzeto) in privzeta XGBoost in LightGBM kot preverba. To ni
uglaševanje; poročamo vse štiri. Mesto v diplomi še ni določeno (odločitev z mentorjem).

## Identifikacija (iz manifest.json in results.csv)

| Postavka | Vrednost |
|---|---|
| Repo commit | `96a3d6d` (vseh 90 vrstic), čisto delovno drevo |
| SLURM job ID | `22446820`, en task na algoritem |
| Vozlišča | šest različnih, le CPU, 8 jeder; časi algoritmov zato **niso** primerjava na istem vozlišču |
| Okolje | micromamba `~/envs/tabular3.5`, Python 3.12.13 |

## Izid in preverbe

- `merge_results.py`: **90 vrstic (6 × 15), 0 z napako.**
- Privzeti XGBoost je v vseh 15 foldih **enak** `medic3_160_v2/combined` (Δ ROC-AUC = 0).
- Privzeti LightGBM se razlikuje za največ 0,016, kar je pričakovano: propade v obeh
  zagonih, propadli LightGBM pa ni ponovljiv do zadnje števke (CLAUDE.md, Datasets).
- `compute_metrics.py` (2026-12-13): vseh 90 učenj ima datoteko; opozorilo zaradi 10
  učenj različic LightGBM, pri katerih se ROC-AUC iz datoteke razlikuje za več kot 0,001
  (največ 0,0020; verjetnosti tik ob 0 in 1 se v float32 izenačijo). Velja `results.csv`.
  Pri različicah XGBoost je razlika 0.

## Rezultat (povprečje 15 foldov)

| Algoritem | točnost | ROC-AUC | log. izguba |
|---|---|---|---|
| xgboost (privzeti) | 0.4761 | 0.9400 | 2.3138 |
| **xgboost_lr005_n200** | 0.4972 | **0.9536** | **1.9783** |
| **xgboost_lr005_n500** | **0.5029** | 0.9534 | 2.0224 |
| lightgbm (privzeti) | 0.0602 | 0.5030 | 33.88 |
| lightgbm_lr005_n200 | 0.0747 | 0.5113 | 33.35 |
| lightgbm_lr005_n500 | 0.0710 | 0.5096 | 33.48 |
| *catboost (`medic3_160_v2/combined`)* | 0.4991 | 0.9599 | 1.9135 |
| *tabpfn (isto)* | 0.4961 | 0.9614 | 1.9281 |
| *tabicl (isto)* | 0.4806 | 0.9543 | 2.0216 |

Popravljeni t-test za ponovljeno prečno preverjanje; Holm čez 15 parov šestih algoritmov,
v katerih različica zamenja privzeti XGBoost.

- Obe različici XGBoost sta boljši od privzetega v vseh 15 foldih pri vseh treh merah.
- Točnost, 200 dreves: ni značilno različno od CatBoost (p = 0,25) in TabPFN-3.5 (p = 0,54).
- **Točnost, 500 dreves: značilno boljše od CatBoost (+0,0038, 14/15 foldov, p = 0,025)
  in TabPFN-3.5 (+0,0068, 15/15, p = 0,0014).**
- ROC-AUC in log. izguba: TabPFN-3.5 in CatBoost ostaneta značilno boljša od obeh.
- Proti TabICL razlika v ROC-AUC ni več značilna (p = 0,18 in 0,11); po log. izgubi je
  200 dreves značilno boljše od TabICL, pri 500 razlika ni značilna (p = 0,80).
- 500 proti 200 drevesom: višja točnost (15/15), slabša log. izguba (15/15), ROC-AUC
  brez značilne razlike (p = 0,33).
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
| 22446820_0 | xgboost | 01:04:21 | 2,0 GiB | wn040 | COMPLETED |
| 22446820_1 | xgboost_lr005_n200 | 01:51:53 | 2,2 GiB | wn168 | COMPLETED |
| 22446820_2 | xgboost_lr005_n500 | 04:38:00 | 2,5 GiB | wn036 | COMPLETED |
| 22446820_3 | lightgbm | 00:22:04 | 2,0 GiB | wn032 | COMPLETED |
| 22446820_4 | lightgbm_lr005_n200 | 00:53:48 | 1,9 GiB | wn033 | COMPLETED |
| 22446820_5 | lightgbm_lr005_n500 | 01:14:27 | 2,0 GiB | wn030 | COMPLETED |

Brez ponovnih oddaj. Celotni izpis: `sacct.txt`.
