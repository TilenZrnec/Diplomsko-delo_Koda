# cc18_leakage_ext — razširitev testa uhajanja podatkov: vnaprej določena zasnova

Razširitev tretjega poskusa diplome (`results/runs/cc18_leakage/DESIGN.md`,
CLAUDE.md, What is next, korak 8). Zapisana je 2026-12-21, **po** rezultatih
izvirnega testa na 34 nenasičenih naborih, a **pred** vsakim zagonom modela na
naborih te razširitve. Pred zapisom je tekla le preverba podatkov brez modelov
(`scripts/gen_leakage_ids.py --check-ext`, `diagnostics/perturbation_check.csv`:
30 naborov, vse preverbe uspele). Izvirni test (`cc18_leakage`) in njegova
analiza ostaneta nespremenjena in sta še naprej vnaprej določeni glavni rezultat.

## Zakaj razširitev

Mentorjeve pripombe k prvemu osnutku (PDF s pripombami, 2026-12-01) in sestanek
(december 2026):

- izločitev nasičenih naborov: »Ravno tu bi se lahko pokazala razlika!« in v
  sklepu »Problem: ni nasičenih«;
- izločitev CIFAR_10 zaradi računske zahtevnosti (obkroženo; pri poskusu
  uglaševanja: »saj bi lahko počakali!«);
- sestanek: »test je ok«, dodati pa je treba velikost učinka (Cohenov d) in jo
  poročati ne glede na izid.

Zato test z enako zasnovo poženemo še na vseh ostalih naborih zbirke, na katere
preslikava sploh vpliva, in obema analizama dodamo velikost učinka.

## Zasnova (enaka izvirni, razen naborov)

| Element | Odločitev |
|---|---|
| Nabori | vsi nabori zbirke CC18 (`scripts/cc18_ids.json`), ki niso bili kandidati izvirnega testa, in imajo vsaj en številski atribut → **30 naborov**: 29 nasičenih (najboljši povprečni ROC-AUC v `cc18_v4/combined` ≥ 0,995, enako kot v diplomi) in CIFAR_10 (nenasičen). Izpadejo nasičeni nabori brez številskega atributa: kr-vs-kp, splice, tic-tac-toe, PhishingWebsites, dna, car (preslikava jih ne spremeni). Seznam: `scripts/cc18_leakage_ext.json` (indeksi 0–25 običajni, 26 mnist_784, 27 Devnagari-Script, 28 Fashion-MNIST, 29 CIFAR_10) |
| Modeli | CatBoost (kontrola), TabPFN-3.5 (glavna hipoteza), TabICL (drugotni rezultat), privzete nastavitve, ista koda kot v izvirnem testu |
| Različice, šum, semena, foldi | enaki kot v izvirnem testu (`config.yaml`, razdelek `leakage`): `original`, `monotone` = cbrt(z), `monotone_noise` = cbrt(z + ε), ε ~ N(0; 0,1²), seme 42; foldi 0–4 (ponovitev 0) diplomskih zagonov, seme modela 42; vse tri različice nabora v istem opravilu na istem vozlišču |
| Referenca | obstoječi zagon `medic3_160_leakage` (Medic3-160 v istih treh različicah); ne poganjamo ga znova |
| Izločitev | nabor, kjer katerikoli model v katerikoli različici ne uspe na vseh 5 foldih, je izločen in naveden (enako kot v izvirnem testu) |

## Analiza (določena pred rezultati)

Statistika je ista kot v izvirnem testu: za vsak nabor padec = ROC-AUC(original)
− ROC-AUC(različica) (povprečje 5 foldov), Δ = padec(model) − padec(CatBoost);
enostranski Wilcoxonov test predznačenih rangov (H1: Δ > 0, ničle `zsplit`),
Holmov popravek čez obe spremenjeni različici znotraj modela, α = 0,05;
referenčno pravilo z enostranskim popravljenim t-testom na Medic3-160.

Skupine, za vsako ločeno in vse poročane ne glede na izid:

- **A — izvirni test** (34 nenasičenih, `cc18_leakage`): nespremenjen, glavni rezultat.
- **B — nasičeni** (29 naborov te razširitve brez CIFAR_10).
- **C — vsi** (34 + 30 = 64 naborov).

**Velikost učinka** (za A, B in C, pri vsakem modelu in različici):

- Cohenov d_z = povprečje Δ / standardni odklon Δ (vzorčni, N − 1) čez nabore —
  standardizirana povprečna razlika, kjer je enota analize razlika
  (Lakens 2013, enačba 6, razdelek »Cohen's d in one-sample or correlated
  samples comparisons«; Frontiers in Psychology 4:863,
  doi:10.3389/fpsyg.2013.00863, prebrano 2026-12-21). Cohenove meje 0,2/0,5/0,8
  navedemo le kot dogovor: Lakens piše, da so »arbitrary and should not be
  interpreted rigidly« (razdelek »Interpreting Cohen's d«), zato o pomenu
  učinka sklepamo iz absolutnih vrednosti spodaj.
- absolutno: povprečje, mediana in medkvartilni razmik (IQR) Δ v točkah ROC-AUC;
- prednost temeljnega modela pred CatBoostom na izvirni in na vsaki spremenjeni
  različici (povprečje čez nabore) ter delež izgubljene prednosti
  1 − prednost(različica) / prednost(original) — le kjer je povprečna izvirna
  prednost pozitivna; pri skupini B poročamo le absolutne vrednosti, ker je
  prednost na nasičenih naborih majhna in bi delež postal nestabilen.

Vnaprej znana omejitev: na nasičenih naborih je ROC-AUC blizu 1, zato je padec
navzgor omejen z 1 − ROC-AUC in so Δ pričakovano majhni. To je lastnost
nasičenih naborov in jo v nalogi navedemo; pravila zaradi nje ne spreminjamo.

`scripts/analyze_leakage.py` dobi za to analizo velikost učinka in možnost
združitve dveh zagonov (skupina C); dopolnitev bo narejena in preizkušena na
izvirnem zagonu, preden preberemo katerikoli rezultat razširitve.

## Oddaja na Arnesu

Strošek (časi ponovitve 0 iz `cc18_v4/combined`, H100 in 8 jeder, 3 različice):
26 običajnih naborov skupaj ~4,7 h (CatBoost 4,1 h, TabPFN 0,3 h, TabICL 0,3 h;
najdaljši isolet ~2,7 h); mnist_784 ~2,5 h; Fashion-MNIST ~3,6 h;
Devnagari-Script ~30 h (CatBoost ~28 h); CIFAR_10 ~10,6 h, TabICL pa potrebuje
~394 GiB RAM (`results/runs/cc18_v3/PROVENANCE.md`), zato vozlišče SXM z 512 GB.

Iz korena repozitorija na Arnesu, po `git pull`:

    ALLOW_SPARSE_ARRAY=1 DATASET_SET=cc18_leakage_ext RUN_ID=cc18_leakage_ext sbatch --array=0-25%4 scripts/run_leakage.sh
    ALLOW_SPARSE_ARRAY=1 DATASET_SET=cc18_leakage_ext RUN_ID=cc18_leakage_ext sbatch --array=26-28 --mem=240G --time=3-00:00:00 scripts/run_leakage.sh
    ALLOW_SPARSE_ARRAY=1 DATASET_SET=cc18_leakage_ext RUN_ID=cc18_leakage_ext sbatch --array=29 --constraint=sxm --mem=480G --time=1-00:00:00 scripts/run_leakage.sh

`ALLOW_SPARSE_ARRAY=1` je potreben, ker prva dva arraya ne končata pri zadnjem indeksu (29).
Pričakovanih vrstic: 30 naborov × 3 različice × 3 modeli × 5 foldov = 1350.
