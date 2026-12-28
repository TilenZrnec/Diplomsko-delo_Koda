# cc18_leakage_ext — razširitev testa uhajanja podatkov, 2026-12-21/22

Razširitev tretjega poskusa diplome na preostalih 30 naborov CC18 s številskim
atributom (29 nasičenih + CIFAR_10). Zasnova in analiza sta v `DESIGN.md`, ki je
bil commitan **pred** zagonom (`5e822e9`). Dopolnitev `scripts/analyze_leakage.py`
(velikost učinka, združevanje zagonov, skupini B in C) je bila napisana in
preizkušena na izvirnem zagonu `cc18_leakage` 2026-12-21, preden je kdorkoli
pogledal rezultat razširitve, in commitana kot `7c9e5f7` (avtorski datum pred
branjem rezultatov; commit je bil po `git pull --rebase` postavljen za commit z
Arnesa `9b4cf88`, ki prinaša surove rezultate). Izvirni test (`cc18_leakage`,
skupina A) in njegova analiza sta nespremenjena.

## Identifikacija (iz manifest.json, results.csv in sacct.txt)

| Postavka | Vrednost |
|---|---|
| Repo commit | `5e822e9` (vseh 1350 vrstic), čisto delovno drevo (`git_dirty: false`) |
| Oddaja | 2026-12-21, tri oddaje z ukazi iz `DESIGN.md` |
| SLURM job ID | `22819833` (`--array=0-25%4`, 26 običajnih naborov, 64G), `22819837` (`--array=26-28`, mnist_784, Devnagari-Script, Fashion-MNIST, `--mem=240G --time=3-00:00:00`), `22819838` (`--array=29`, CIFAR_10, `--constraint=sxm --mem=480G --time=1-00:00:00`); particija `gpu`, `--constraint=h100`, 8 jeder |
| Vozlišča | `gwn08` (H100 80GB HBM3, 11 naborov, med njimi mnist_784 in Fashion-MNIST), `gwn04` (H100 PCIe, 7), `gwn10` (HBM3, 6), `gwn09` (HBM3, 5, med njimi CIFAR_10), `gwn06` (H100 PCIe, Devnagari-Script); vse tri različice posameznega nabora na istem vozlišču in istem GPU (preverjeno: en `hostname` na nabor) |
| Okolje | micromamba `~/envs/tabular3.5`; uteži `tabpfn-v3.5-20260909.safetensors`, `tabicl-classifier-v2-20260212.ckpt` (manifest) |
| Čas | prvo učenje 2026-12-21 14:12, zadnje 2026-12-22 11:58 (lokalni čas); vseh 30 taskov COMPLETED, skupaj 42,4 h; Devnagari-Script 20 h 58 min (ocena v DESIGN.md ~30 h), CIFAR_10 10 h 49 min (ocena 10,6 h), Fashion-MNIST 3 h 32 min, mnist_784 2 h 40 min, isolet 1 h 43 min; ostali ≤ 42 min |
| Pomnilnik (MaxRSS) | CIFAR_10 398 GiB (TabICL; zahtevanih 480G na vozlišču SXM), Devnagari-Script 177 GiB, Fashion-MNIST 140 GiB, mnist_784 134 GiB; običajni nabori ≤ 6,0 GiB |

## Izid

`merge_results.py cc18_leakage_ext` (na Arnesu, commit `9b4cf88`): **1350 vrstic
(30 naborov × 3 različice × 3 algoritmi × 5 foldov), 0 z napako, 0 `raw_error`,
brez podvojenih.** Vsi trije modeli so tekli na vseh 30 naborih, tudi TabICL na
CIFAR_10. Mediani časov na učenje: CatBoost 11,1 s, TabPFN-3.5 0,2 + 0,8 s, TabICL
0,5 + 0,4 s (učenje + napoved); CatBoost na Devnagari-Script 4863 s, na CIFAR_10
2103 s.

## Preverbe (niso del testa)

- **Izvirna različica proti diplomskim rezultatom** (`cc18_v4/combined`, foldi 0–4,
  150 učenj na algoritem): CatBoost enak v 150/150; TabPFN-3.5 največ 8,6e-7;
  TabICL največ 6,1e-5 (sick, segment, wilt; drugi tip GPU kot v diplomskem zagonu).
- **Kontrola:** padec CatBoosta pri monotoni preslikavi je na 30 naborih mediana 0,
  največ 1,0e-4 (segment).
- **Napovedi:** 1350 datotek `.npz` (90 map, 215 MB), kopirane na Kremen 2026-12-28;
  `scripts/compute_metrics.py cc18_leakage_ext`: vsako učenje ima datoteko, ROC-AUC
  iz datotek se z `results.csv` ujema do 2,5e-8 → `metrics.csv` (točnost, log.
  izguba).
- Preverba podatkov pred zagonom: `diagnostics/perturbation_check.csv` (30/30).

## Rezultat — vnaprej določena analiza

Statistika je ista kot v izvirnem testu: Δ = padec ROC-AUC temeljnega modela minus
padec CatBoosta (povprečje 5 foldov); enostranski Wilcoxonov test čez nabore, Holm
znotraj modela; referenca Medic3-160 (`medic3_160_leakage`): enostranski popravljeni
t-test, ali je Δ na Medic3 manjši od mediane Δ na CC18. Velikost učinka: Cohenov
d_z (Lakens 2013), povprečje in IQR Δ, prednost pred CatBoostom.

**Skupina B — 29 nasičenih** (`summary/leakage_saturated_*`):
`python scripts/analyze_leakage.py cc18_leakage_ext --reference medic3_160_leakage --only saturated --tag saturated`

| Model | Različica | mediana Δ | Δ > 0 | p (Holm) | d_z | povpr. Δ [IQR] | prednost pred CatBoostom | Sklep po pravilu |
|---|---|---|---|---|---|---|---|---|
| TabPFN-3.5 | monotona | +0,0000 | 16/29 | 0,10 | +0,13 | +0,0000 [−0,0000; +0,0001] | +0,0048 → +0,0048 | ni značilen |
| TabPFN-3.5 | s šumom | −0,0001 | 9/29 | 0,96 | −0,09 | −0,0002 [−0,0009; +0,0000] | +0,0048 → +0,0051 | ni značilen |
| TabICL | monotona | +0,0000 | 22/29 | 0,0011 | +0,31 | +0,0003 [+0,0000; +0,0001] | +0,0038 → +0,0035 | skladno s pomnjenjem (ni dokaz) |
| TabICL | s šumom | −0,0001 | 11/29 | 0,78 | +0,09 | +0,0002 [−0,0008; +0,0003] | +0,0038 → +0,0036 | ni značilen |

Pri skupini B delež izgubljene prednosti po zasnovi ne poročamo. Vnaprej znana
omejitev: na nasičenih naborih je padec navzgor omejen z 1 − ROC-AUC, zato so Δ
pričakovano majhni.

**Skupina C — vseh 64** (34 iz `cc18_leakage` + 30; `summary/leakage_all_*`):
`python scripts/analyze_leakage.py cc18_leakage_ext --also cc18_leakage --reference medic3_160_leakage --tag all`

| Model | Različica | mediana Δ | Δ > 0 | p (Holm) | d_z | povpr. Δ [IQR] | prednost pred CatBoostom | Sklep po pravilu |
|---|---|---|---|---|---|---|---|---|
| TabPFN-3.5 | monotona | +0,0001 | 46/64 | 1,3e-6 | +0,60 | +0,0020 [+0,0000; +0,0031] | +0,0141 → +0,0120 (−14 %) | skladno s pomnjenjem (ni dokaz) |
| TabPFN-3.5 | s šumom | +0,0000 | 33/64 | 0,075 | +0,28 | +0,0030 [−0,0012; +0,0040] | +0,0141 → +0,0110 (−22 %) | ni značilen |
| TabICL | monotona | +0,0002 | 50/64 | 4,0e-7 | +0,51 | +0,0020 [+0,0000; +0,0020] | +0,0116 → +0,0096 (−17 %) | skladno s pomnjenjem (ni dokaz) |
| TabICL | s šumom | +0,0000 | 35/64 | 0,023 | +0,28 | +0,0027 [−0,0008; +0,0058] | +0,0116 → +0,0088 (−24 %) | ne moremo ločiti od splošne občutljivosti |

Referenca (Medic3-160) je ista kot v izvirnem testu: Δ TabPFN −0,0002 / −0,0004,
TabICL −0,0012 / +0,0059; spremeni se le mediana CC18, s katero jo primerjamo
(p(referenca < mediana) za TabPFN 0,031 / 0,17, za TabICL 0,006 / 0,9998).

**Skupina A** (izvirni test, nespremenjen; `cc18_leakage/summary/leakage_tests.csv`)
z velikostjo učinka: TabPFN-3.5 d_z +0,95 (monotona) / +0,42 (s šumom), izgubljeno
16 % / 26 % prednosti; TabICL +0,68 / +0,36, 17 % / 25 %.

**Povzetek.** Na 29 nasičenih naborih TabPFN-3.5 ne izgubi več kot CatBoost
(d_z +0,13 / −0,09, Δ ≈ 0); TabICL pri monotoni preslikavi značilno, a zelo malo
(povprečni Δ +0,0003). Na vseh 64 naborih ostane sklep izvirnega testa za monotono
preslikavo (skladno s pomnjenjem, ni dokaz; d_z srednje velik, +0,60 oz. +0,51),
preslikava s šumom pri TabPFN-3.5 ni več značilna (p_Holm 0,075). Učinek izvira iz
nenasičenih naborov; zaradi stropa pri nasičenih naborih iz skupine B ne moremo
sklepati, da pomnjenja tam ni.

## Raziskovalno (post hoc, NI del vnaprej določenega testa)

- CIFAR_10 (edini nenasičeni nabor razširitve, le v skupini C): Δ TabPFN-3.5
  +0,0034 (monotona) / +0,0017 (s šumom), TabICL +0,0116 / +0,0096 (padec TabICL
  0,0116 / 0,0129); CatBoost se pri monotoni preslikavi ne spremeni (padec 0).

## Kopije napovedi

Arnes (`results/runs/cc18_leakage_ext/predictions/`), Kremen (2026-12-28, preverjeno),
USB disk (uporabnik, 2026-12-28); prenosnik: še kopirati (uporabnik).
