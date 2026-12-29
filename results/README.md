# Rezultati

Vsak zagon živi v svoji mapi pod `runs/`. Hranimo samo zagone, ki jih diploma
trenutno uporablja; nadomeščene zbrišemo v ločenem commitu, ostanejo pa v git
zgodovini. Nič v tej mapi se ne ureja na roko, vse nastane iz zagona.

## Kaj je zdaj tukaj

Deli imen: `cc18` = 72 naborov OpenML-CC18; `medic3_raw` = zaupni Medic3 z vsemi
220 razredi; `medic3_160` = Medic3, omejen na 160 najpogostejših razredov (meja
TabPFN); `subset` = trije majhni nabori (credit-g, diabetes, sick) za hitre
preverbe; `_v2`/`_v3`/`_v4` = različica tega nabora rezultatov (nova zamrznitev
knjižnic ali popravek protokola); `_local` = zagon na Kremnu namesto na Arnesu;
**`combined/`** = celotna tabela vseh šestih algoritmov, ki jo
`scripts/combine_runs.py` sestavi iz delnega ponovnega zagona in prejšnjega
zagona (`sources.json` pove, od kod je kateri algoritem).

**Rezultati diplome**

| Mapa | Kaj je |
|---|---|
| `cc18_boost_lr005/combined/` | CC18, vseh šest algoritmov glavnega protokola: XGBoost in LightGBM s stopnjo učenja 0,05 in 200 drevesi iz `cc18_boost_lr005`, ostali štirje s privzetimi nastavitvami iz `cc18_v4/combined` |
| `medic3_raw_boost_lr005/combined/` | isto za Medic3 (220 razredov); ostali štirje iz `medic3_raw_v2/combined` |
| `medic3_160_boost_lr005/combined/` | isto za Medic3 (160 razredov); ostali štirje iz `medic3_160_v2/combined` |

Glavni protokol od 2026-12-29: privzete oziroma priporočene nastavitve. V teh treh
tabelah se različici `xgboost_lr005_n200` in `lightgbm_lr005_n200` imenujeta
`xgboost` in `lightgbm`; izvirno ime je v stolpcu `source_algorithm`.

**Vseh šest algoritmov s privzetimi nastavitvami** (glavni rezultati do
2026-12-29; zdaj privzeta XGBoost in LightGBM v tabeli občutljivosti na nastavitve
ter kontrola in časovno izhodišče poskusa uglaševanja)

| Mapa | Kaj je |
|---|---|
| `cc18_v4/combined/` | CC18: RandomForest in XGBoost iz `cc18_v4`, ostali štirje iz `cc18_v3` |
| `medic3_raw_v2/combined/` | Medic3 (220 razredov): RandomForest in XGBoost iz `medic3_raw_v2`, ostali iz `medic3_raw` |
| `medic3_160_v2/combined/` | Medic3 (160 razredov): RandomForest in XGBoost iz `medic3_160_v2`, ostali iz `medic3_160` |

**Zagoni, iz katerih so sestavljeni**

| `run_id` | Kaj je | Vloga | Okolje |
|---|---|---|---|
| `cc18_v4` | CC18, **le RandomForest + XGBoost**, ponovljena po popravku "kot iz škatle" (2026-10-14/15), 2160 vrstic | vir RF in XGBoost | Arnes `~/envs/tabular3.5`, H100 (le CPU) |
| `cc18_v3` | CC18, vseh šest, zamrznitev 2026-10-05 (TabPFN-3.5), 6480 vrstic | vir LightGBM, CatBoost, TabPFN, TabICL; **njegove vrstice RF in XGBoost so nadomeščene** (stara predobdelava) | Arnes `~/envs/tabular3.5`, H100 |
| `medic3_raw_v2` | Medic3 (220), RandomForest (popravljen) + XGBoost (preverba, enak kot prej), 30 vrstic | vir RF in XGBoost | Arnes, H100 (le CPU) |
| `medic3_raw` | Medic3 (220), vseh šest, 90 vrstic (TabPFN-3.5: 15 × meja 160 razredov; LightGBM propade) | vir LightGBM, CatBoost, TabPFN, TabICL; RF nadomeščen; `diagnostics/` = analiza propada LightGBM | Arnes, H100 |
| `medic3_160_v2` | Medic3 (160), RandomForest (popravljen) + XGBoost (preverba), 30 vrstic | vir RF in XGBoost | Arnes, H100 (le CPU) |
| `medic3_160` | Medic3 (160), vseh šest, 90 vrstic | vir LightGBM, CatBoost, TabPFN-3.5, TabICL; RF nadomeščen; `diagnostics/` = analiza propada LightGBM | Arnes, H100 |

**Poskus uglaševanja (poskus 4)**

| `run_id` | Kaj je | Okolje |
|---|---|---|
| `cc18_xgb_tuned` | le `xgboost_tuned` (XGBoost, uglašen z iskanjem po mreži in gnezdenim prečnim preverjanjem) na 68 naborih `cc18_tuning`: del 1 = 36 nenasičenih (končan 2026-10-15, job `20494570`, 540 vrstic), del 2 = 32 nasičenih (končan 2026-10-20, jobi `20511472`, `20511665`, `20652997`); skupaj 1020 vrstic, preverjeno 2026-10-21 (`PROVENANCE.md`); `tuning/` = vseh 128 notranjih rezultatov na fold; `metrics.csv` = točnost in log. izguba iz napovedi; primerja se z glavnim protokolom (`cc18_boost_lr005/combined`), s privzetim XGBoost iz `cc18_v4/combined` pa za kontrolo in ceno | Arnes `~/envs/tabular3.5`, le CPU |

**Test uhajanja podatkov (poskus 3) — zasnova določena 2026-10-21, zagon 2026-10-21/22**

| `run_id` | Kaj je | Okolje |
|---|---|---|
| `cc18_leakage` | test uhajanja na 34 nenasičenih naborih CC18 (36 brez dveh brez številskega atributa), vsak v treh različicah (izvirni, monotona preslikava, preslikava s šumom) × CatBoost, TabPFN-3.5, TabICL × foldi 0–4; 1530 vrstic, brez napak (job `20724058`); **`DESIGN.md` = vnaprej določena zasnova z viri**, `PROVENANCE.md` = potrdila, preverbe in rezultat, `summary/leakage_*` = vnaprej določena analiza, `diagnostics/perturbation_check.csv` = preverba preslikav (le podatki); analiza `scripts/analyze_leakage.py` | Arnes `~/envs/tabular3.5`, H100 |
| `medic3_160_leakage` | referenca testa uhajanja: Medic3-160 v istih treh različicah, 45 vrstic, brez napak (joba `20724059`, `20724060`; temeljna modela na GPU, CatBoost na CPU particiji) | Arnes, H100 + CPU |
| `cc18_leakage_ext` | **razširitev testa uhajanja** (2026-12-21, mentor): ista zasnova na 30 ostalih naborih CC18 s številskim atributom (29 nasičenih + CIFAR_10) × 3 različice × CatBoost, TabPFN-3.5, TabICL × foldi 0–4 = 1350 vrstic, 0 napak; `DESIGN.md` = vnaprej določena zasnova in analiza (skupine: A izvirnih 34, B nasičenih 29, C vseh 64; velikost učinka); `PROVENANCE.md` = potrdila, preverbe, rezultat; `summary/leakage_saturated_*` (B), `summary/leakage_all_*` (C); `diagnostics/perturbation_check.csv` = preverba podatkov; `metrics.csv` | Arnes, H100 (CIFAR_10 SXM), 2026-12-21/22 pri `5e822e9`: posli `22819833` (nabori 0–25), `22819837` (26–28), `22819838` (29, CIFAR_10); združeno na Arnesu `9b4cf88` |

**Dodatni poskus po mentorjevih pripombah: stopnja učenja 0,05 — zagon 2026-12-11/12, brez napak**

Mentor je k prvemu osnutku (2026-12-01) zapisal, da so rezultati drevesnih
modelov sumljivo slabi in da se za veliko razredov priporoča stopnja učenja 0,05
z 200 do 500 drevesi; z XGBoost (0,05, 200 dreves, globina 6) na Medic3 doseže
48,37 % točnosti, naš privzeti XGBoost 46,00 %. Štiri stalne nastavitve
(`config.yaml`, ključ `boost_lr005`; to ni uglaševanje), v istem zagonu še
privzeta XGBoost in LightGBM kot preverba in časovna primerjava na istem
vozlišču. Zasnova in razlogi: `CLAUDE.md`, What is next, korak 9; potrdila, preverbe
in rezultati: `PROVENANCE.md` vsakega zagona; `metrics.csv` = točnost in log. izguba;
`summary/boost_report.txt` = vse številke analize (`scripts/analyze_boost_lr005.py`).
V diplomi je različica z 200 drevesi glavni protokol (`combined/` teh zagonov),
privzete nastavitve in 500 dreves pa preverba občutljivosti.

| `run_id` | Kaj je | Okolje |
|---|---|---|
| `cc18_boost_lr005` | CC18: privzeta XGBoost in LightGBM + `xgboost_lr005_n200`, `xgboost_lr005_n500`, `lightgbm_lr005_n200`, `lightgbm_lr005_n500`; 6480 vrstic (joba `22446817`, `22446818`) | Arnes `~/envs/tabular3.5`, le CPU |
| `medic3_raw_boost_lr005` | isto na Medic3 (220 razredov); 90 vrstic (job `22446819`) | Arnes, le CPU |
| `medic3_160_boost_lr005` | isto na Medic3 (160 razredov); 90 vrstic (job `22446820`) | Arnes, le CPU |

**Le preverbe (niso rezultati diplome)**

| `run_id` | Kaj je | Okolje |
|---|---|---|
| `subset_boost_lr005_local` | pilot dodatnega poskusa (stopnja učenja 0,05) na trojici pred zagonom na Arnesu: privzeta XGBoost in LightGBM + štiri različice | Kremen `tabular3.5` |
| `subset_v4_local` | RandomForest in XGBoost po popravku "kot iz škatle" na trojici; `diagnostics/audit_defaults.txt` = izpis revizije vseh šestih algoritmov | Kremen `tabular3.5`, RTX 3060 |
| `subset_xgb_tuned_local` | pilot poskusa uglaševanja (`xgboost_tuned`) na trojici pred zagonom na Arnesu | Kremen `tabular3.5` |
| `leakage_smoke_local` | tehnični preizkus kode testa uhajanja na naboru sick (nasičen, zato ni v testu): 3 različice × CatBoost, TabPFN-3.5, TabICL × 5 foldov, 45 vrstic, brez napak, iz commita `6444529` | Kremen `tabular3.5`, RTX 3060 |
| `subset_v3_local` | vseh šest na trojici: deluje zamrznitev 2026-10-05 | Kremen `tabular3.5`, RTX 3060 |
| `subset_v3` | ista preverba na gruči | Arnes `~/envs/tabular3.5`, H100 |

`cc18_v2` (zamrznitev 2026-09-09, TabPFN-3) je bil po `cc18_v3` zbrisan
2026-10-08; v gitu je zadnjič v commitu `5a14045`, npr.
`git show 5a14045:results/runs/cc18_v2/results.csv`.

Starejši zagoni (`check_refactor_oldenv`, `subset_v2_local`, `subset_v2`) in arhiv
`arnes/cc18/` iz avgusta 2026 so bili zbrisani 2026-10-05. Zadnjič so v commitu
`b1b9120`; vrneš jih npr. z `git checkout b1b9120 -- results/arnes` ali pogledaš z
`git show b1b9120:results/runs/subset_v2/results.csv`.

## `runs/<run_id>/` — vsak zagon svoja mapa

| Datoteka | Kaj je | V gitu? |
|---|---|---|
| `manifest.json` | git commit, stroj, GPU, Python, torch/CUDA, celoten `config.yaml`, `pip freeze` in od 2026-10-05 tudi `model_checkpoints` (datoteka z utežmi vsakega temeljnega modela, ki je `pip freeze` ne pove) | da |
| `per_dataset/<id>.csv` | dokončan nabor, ena vrstica na (algoritem, fold); pri Medic3, ki teče po algoritmih, `<id>__<algoritem>.csv` | da |
| `per_dataset/<id>.csv.partial` | nedokončan nabor (kontrolna točka); ob ponovnem zagonu z istim `run_id` se nadaljuje | ne |
| `predictions/<id>/<algoritem>_r<rep>_f<fold>.npz` | `predict_proba`, `y_test`, `test_idx`, `classes`, `proba_classes` vsakega učenja — za poljubno metriko brez ponovnega zagona; po zagonu na Arnesu jih prekopiraj domov (`rsync`, glej `razlaga_repozitorija/razlaga.md`) | ne (velike) |
| `results.csv` | združeni `per_dataset/*.csv` (`scripts/merge_results.py` ali samodejno lokalno) | da |
| `summary/` | tabele (CSV + LaTeX), diagram kritične razdalje, `friedman.csv` (chi2_F in Iman-Davenportova F_F), `razlicice.tex`; pri zagonu z enim naborom namesto testov čez nabore `corrected_ttest_holm.csv/.tex` — iz `src/summary.py`, `src/stats.py`, `scripts/gen_version_table.py` | da |
| `metrics.csv`, `metrics_info.json` | dodatni metriki (točnost, logaritemska izguba) vsakega učenja, izračunani iz `predictions/` brez ponovnega zagona, s kontrolo ROC-AUC iz datotek — iz `scripts/compute_metrics.py`; pri sestavljenem naboru v `combined/` | da |
| `summary/<metrika>/` | iste tabele in testi za dodatno metriko (`accuracy`, `log_loss`) — `src/summary.py` in `src/stats.py` z `--metric`; nasičenost vedno po ROC-AUC | da |
| `summary/tuning_*`, `summary/leakage_exploratory*`, `summary/properties_*`, `summary/log_loss/logloss_split*` | analize za besedilo diplome (2026-10-28): poskus uglaševanja (`scripts/analyze_tuning.py`, v `cc18_xgb_tuned`), raziskovalni del testa uhajanja (`scripts/explore_leakage.py`, post hoc, v `cc18_leakage`), prednost temeljnih modelov proti lastnostim naborov (`scripts/analyze_properties.py`, v `cc18_boost_lr005/combined`), razčlenitev logaritemske izgube (`scripts/analyze_logloss.py`, v `cc18_boost_lr005/combined` in `medic3_160_boost_lr005/combined`) | da |
| `summary/boost_*` | analiza dodatnega poskusa s stopnjo učenja 0,05 (2026-12-14): vsaka različica proti svojemu privzetemu in proti ostalim algoritmom, s testi kot v diplomi (`scripts/analyze_boost_lr005.py`, v vseh treh zagonih `*_boost_lr005`); raziskovalni deli so v izpisu tako označeni | da |
| `summary/literature_*` | primerjava z objavljenimi rezultati (2026-11-06): naši rezultati na 49 množicah CC18, ki jih objavlja tudi članek o TabPFN v2, skupno in po domenah (`scripts/compare_literature.py`, v `cc18_boost_lr005/combined`; vir v `literature/README.md`) | da |
| `diagnostics/` | dodatne preverbe posameznega zagona, ki jih naredi skript (ne zagon sam), npr. `lightgbm_<različica>_*.csv/.json` iz `scripts/diagnose_lightgbm_medic3.py` — le metrike, nobenih podatkov | da |
| `PROVENANCE.md`, `sacct.txt` | ročni zapis tega, česar skript ne ve: SLURM opravila, ponovne oddaje, težave | da |

## `datasets/` — lastnosti podatkovnih množic

`datasets/<nabor>.csv` (`cc18`, `medic3`, `medic3_160`) iz
`scripts/describe_datasets.py`: ena vrstica na nabor (primeri, atributi,
kategorični atributi, razredi in njihove velikosti, neuravnoteženost, delež
manjkajočih vrednosti), izračunano iz podatkov, kot jih naloži benchmark. Pri
zaupnem Medic3 le zbirne številke, ki jih objavi tudi diploma.

`datasets/cc18_domains.csv` (2026-11-06) je **ročna** razvrstitev vseh 72 množic
CC18 v šest podatkovnih domen po izvoru podatkov, kot ga navaja opis množice na
OpenML; stolpec `basis` v eni vrstici pove, od kod je razvrstitev. Oznake OpenML
so preveč neenotne, objavljene razvrstitve CC18 po domenah nismo našli.

## `literature/` — objavljeni rezultati

Rezultati drugih avtorjev za primerjavo, izluščeni s skriptom; vir, kontrolna
vsota in protokol avtorjev so v `literature/README.md`.

Stolpci `results.csv`: `run_id, dataset, dataset_id, algorithm, repeat, fold,
n_train, n_test, n_features, n_categorical, n_classes, roc_auc, train_time_s,
inference_time_s, warmup_s, device, preprocessing, raw_error, error,
git_commit, hostname, timestamp, n_classes_scored`. Dnevnik predobdelave je torej
del vsake vrstice (`preprocessing`, `raw_error`), ne ločena datoteka.
`n_classes_scored` (od 2026-09-22) pove, po koliko razredih je bilo povprečeno
makro ROC-AUC; `cc18_v2` tega stolpca še nima.

Oznaka zagona (`run_id`) je privzeto `<datum-čas>_<nabor>_<stroj>`; na Arnesu jo
poda `RUN_ID=... sbatch ...`. Nov `run_id` = nov zagon od začetka, stari se ne
prepiše. Zagoni, ki se ne obdržijo (poskusi, preverjanja), se preprosto
zbrišejo, preden gredo v commit.
