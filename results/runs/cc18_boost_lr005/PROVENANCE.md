# cc18_boost_lr005 — stopnja učenja 0,05 za XGBoost in LightGBM na CC18, 2026-12-11/12

Dodatni poskus po mentorjevih pripombah k prvemu osnutku (CLAUDE.md, What is next,
korak 9). Štiri vnaprej določene različice (stopnja učenja 0,05 z 200 oziroma 500
drevesi, vse drugo privzeto) in v istem zagonu še privzeta XGBoost in LightGBM. To ni
uglaševanje: nič ni izbrano na podatkih, poročamo vse štiri. Mesto v diplomi še ni
določeno (odločitev z mentorjem).

## Identifikacija (iz manifest.json in results.csv)

| Postavka | Vrednost |
|---|---|
| Repo commit | `96a3d6d` (vseh 6480 vrstic), čisto delovno drevo |
| SLURM job ID | `22446817` (68 navadnih naborov, en task na nabor), `22446818` (4 veliki nabori slik, en task na nabor in algoritem, particija `long`) |
| Vozlišča | 14 različnih, le CPU, 8 jeder (`sacct.txt`) |
| Okolje | micromamba `~/envs/tabular3.5`, Python 3.12.13 |
| Vrstice zapisane | 2026-12-11 14:52 do 2026-12-12 19:50 |

## Izid in preverbe

- `merge_results.py`: **6480 vrstic (72 × 6 × 15), 0 z napako**, brez podvojenih in brez `.partial`.
- Privzeta XGBoost in LightGBM sta na vseh 2160 učenjih **enaka** `cc18_v4/combined` (Δ ROC-AUC = 0).
- `compute_metrics.py` (2026-12-13, prenosnik): vseh 6480 učenj ima datoteko z napovedmi.
  Skript se je končal z opozorilom: pri **2 učenjih** (`lightgbm_lr005_n500` na
  `climate-model-simulation-crashes`) se ROC-AUC iz datoteke od `results.csv` razlikuje
  za več kot 0,001 (največ 0,0084). Vzrok: verjetnosti so tik ob 1 in se po
  zaokrožitvi na float32 izenačijo. Velja vrednost v `results.csv`; povprečje nabora
  se premakne za največ 3,3e-4. Pri vseh različicah XGBoost je razlika 0.

## Rezultat

Različica proti svojemu privzetemu algoritmu, povprečja po naborih (n = 72); pozitivna
razlika pomeni, da je različica boljša (pri log. izgubi je predznak obrnjen).
Wilcoxonov test predznačenih rangov, Holm čez štiri različice.

| Mera | Različica | povp. Δ | mediana Δ | boljša / slabša | p (Holm) |
|---|---|---|---|---|---|
| ROC-AUC | XGBoost 200 | +0.0018 | −0.0000 | 34 / 38 | 0.45 |
| ROC-AUC | XGBoost 500 | +0.0015 | +0.0002 | 47 / 25 | **0.0021** |
| ROC-AUC | LightGBM 200 | +0.0005 | +0.0001 | 53 / 19 | **0.0003** |
| ROC-AUC | LightGBM 500 | −0.0012 | +0.0000 | 41 / 31 | 0.81 |
| točnost | XGBoost 200 | −0.0025 | −0.0017 | 28 / 43 | 0.062 |
| točnost | XGBoost 500 | +0.0012 | +0.0004 | 40 / 32 | 0.11 |
| točnost | LightGBM 200 | +0.0004 | +0.0001 | 40 / 30 | 0.22 |
| točnost | LightGBM 500 | +0.0026 | +0.0011 | 49 / 23 | **0.012** |
| log. izguba | XGBoost 200 | +0.0326 | +0.0066 | 42 / 30 | **0.017** |
| log. izguba | XGBoost 500 | +0.0156 | +0.0079 | 54 / 18 | **3.4e-7** |
| log. izguba | LightGBM 200 | +0.0027 | +0.0011 | 54 / 18 | **1.4e-5** |
| log. izguba | LightGBM 500 | **−0.0906** | −0.0396 | 20 / 52 | **6.5e-6** (slabša) |

Proti ostalim algoritmom iz `cc18_v4/combined`:

- **TabPFN-3.5 in TabICL sta značilno boljša od vseh štirih različic pri vseh treh
  merah** (p ≤ 4,3e-11 brez popravka). Različica je boljša od TabPFN-3.5 na največ 3
  in od TabICL na največ 6 od 72 naborov.
- CatBoost je značilno boljši od vseh štirih po ROC-AUC in log. izgubi; po točnosti
  od treh, proti LightGBM 500 pa razlika ni značilna (p_Holm = 0,51).
- Če različici z istim številom dreves zamenjata oba privzeta algoritma, je vrstni red po
  povprečnem rangu pri ROC-AUC in log. izgubi enak kot v diplomi; pri točnosti z 200
  drevesi naključni gozd prehiti XGBoost, s 500 drevesi je vrstni red enak.

Raziskovalno (ni bilo v načrtu):

- Na 37 nenasičenih naborih je dobiček XGBoosta po ROC-AUC večji: +0,0048 (200, boljši na
  28) in +0,0031 (500, boljši na 29). Zaostanek za TabPFN-3.5 se s tem zmanjša z 0,0361
  na 0,0313 oziroma 0,0331.
- Na 17 naborih z vsaj 10 razredi je XGBoost z 200 drevesi po točnosti slabši od
  privzetega na 15, s 500 drevesi boljši na 9 in slabši na 8. Trinajst od teh 17 naborov je
  nasičenih.
- Na 68 skupnih naborih stalna nastavitev prinese +0,0021 (200) oziroma +0,0015 (500)
  ROC-AUC, uglaševanje (`cc18_xgb_tuned`) +0,0083.

## Časi: uporabne so le mediane

Razmerje časa učenja proti privzetemu (mediana po naborih): XGBoost 2,1× (200) in
4,7× (500), LightGBM 1,9× in 4,0×.

**Opozorilo:** 220 od 6480 učenj na 64 naborih je trajalo več kot desetkrat dlje od
najhitrejšega učenja istega algoritma na istem naboru in hkrati več kot 1 s (do 1087 s;
v `cc18_v4/combined` je takih 14 od 2160 učenj XGBoosta in LightGBM). Vsa so nastala 2026-12-11 med 14:52
in 16:17. Vzroka nismo raziskali. Posledici: povprečij in vsot časov tega zagona ne
uporabljamo, pri `ilpd` in `climate-model-simulation-crashes` pa je pokvarjena tudi
mediana privzetega XGBoosta (57 s in 28 s namesto 0,03 s). Rezultatov to ne spremeni.
Nabori `mnist_784`, `Devnagari-Script` in `CIFAR_10` so po algoritmih tekli na različnih
vozliščih, zato njihovi časi niso primerjava na istem vozlišču.

## Izvor številk

Številke izpiše `scripts/analyze_boost_lr005.py` (2026-12-14) v `summary/boost_report.txt` in
`summary/boost_*.csv`, z istimi testi kot v diplomi (`src/stats.py`). Prva analiza
(2026-12-13) je bila narejena z začasnim skriptom; skript jo ponovi, popravljeni so bili
dve p-vrednosti pri točnosti (en izenačen nabor, zdaj kot v diplomi `zsplit`), stavek o
vrstnem redu in opis zastalih učenj.

## Napovedi

`predictions/` (6480 datotek `.npz`) ni v gitu. Kopiji ob nastanku te datoteke: Arnes in
prenosnik (število datotek preverjeno). Na USB-ključ in Kremen jih kopira uporabnik.

## Opravila SLURM

Vseh 92 taskov (68 + 24) COMPLETED, brez ponovnih oddaj; celotni izpis v `sacct.txt`.
Najdaljši: Devnagari-Script z `xgboost_lr005_n500` 28 h 33 min (wn016); največ pomnilnika
6,2 GiB (CIFAR_10). Najdaljši navadni nabor 1 h 26 min.
