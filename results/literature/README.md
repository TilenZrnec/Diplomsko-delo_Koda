# `literature/` — objavljeni rezultati za primerjavo

Rezultati drugih avtorjev, s katerimi primerjamo naše rezultate na OpenML-CC18
(diploma, razdelek »Skladnost z objavljenimi rezultati« v poglavju Materiali).
Datoteke so izluščene iz objavljenega gradiva s skriptom; ročno jih ne urejamo.

## `hollmann2025_tabzilla.csv`

- **Vir:** Hollmann in sod., »Accurate predictions on small data with a tabular
  foundation model«, *Nature* 637, 319–326 (2025),
  doi [10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6),
  Supplementary Information, datoteka `41586_2024_8328_MOESM1_ESM.pdf`
  ([povezava](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_MOESM1_ESM.pdf)),
  prenesena 2026-11-06, sha256
  `c36dd246e81880cd0ee24f5f96033d082f75a1c27714847abf4c31be5c6089a8`.
  PDF ni v repozitoriju.
- **Kaj:** Supplementary Table 4, »Raw Performance Scores per Dataset for the
  TabZilla Benchmark«: povprečni ROC-AUC (± standardni odklon) čez delitve za
  102 klasifikacijski množici in 11 metod, »after one hour«. Stolpci: `name`
  (kot v tabeli, brez ločil), `task_id` (naloga OpenML), `dataset_id`, nato za
  vsako metodo povprečje in `<metoda>_std`. `linear` je stolpec »Linear
  Regression« (pri klasifikaciji logistična regresija).
- **Protokol avtorjev** (članek, Methods): ROC-AUC v različici One-vs-Rest;
  uglaševanje z naključnim iskanjem in petkratnim prečnim preverjanjem po ROC-AUC,
  prvi kandidat je privzeta nastavitev; delitve določajo naloge OpenML. Vseh 49
  nalog, ki so v zbirki OpenML-CC18, je nalog zbirke (preverjeno 2026-11-06 proti
  `api/v1/json/study/99`), te pa imajo desetkratno stratificirano prečno
  preverjanje. Različic knjižnic članek ne navaja.
- **Kako:** `python scripts/extract_hollmann2025.py <pot do PDF>` (`pdftotext
  -layout`, poppler-utils); skript se ustavi, če katera vrstica nima 11 vrednosti
  ali tabela nima 102 različnih množic.

Primerjavo z našimi rezultati naredi `scripts/compare_literature.py`
(izhod v `runs/cc18_v4/combined/summary/literature_*`); razvrstitev množic po
domenah je v `datasets/cc18_domains.csv`.
