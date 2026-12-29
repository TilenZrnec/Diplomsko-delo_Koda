"""Ali so naši rezultati na OpenML-CC18 skladni z objavljenimi?

Primerjava za diplomo (poglavje Materiali, razdelek »Skladnost z objavljenimi
rezultati«; mentor 2026-11-06: skupno in po podatkovnih domenah). Naš povprečni
ROC-AUC čez 15 učenj (cc18_boost_lr005/combined, summary/pivot.csv; uglašeni XGBoost iz
cc18_xgb_tuned, summary/tuning_per_dataset.csv) primerjamo s povprečnim ROC-AUC,
ki ga za iste množice objavljajo avtorji modela TabPFN v2 (Hollmann in sod. 2025,
Supplementary Table 4, zbirka TabZilla: results/literature/hollmann2025_tabzilla.csv,
scripts/extract_hollmann2025.py). Množice povežemo po identifikatorju OpenML
(results/datasets/cc18.csv), domene so iz results/datasets/cc18_domains.csv.

Pari: naši neuglašeni CatBoost, LightGBM, XGBoost in naključni gozd (nastavitve
glavnega protokola) ter naš uglašeni XGBoost proti njihovim uglašenim istim algoritmom; naš TabPFN-3.5 proti njihovemu
TabPFN v2 (privzeti, ne PHE). Za vsak par: povprečje in mediana razlike (naš -
objavljeni), Pearsonov in Spearmanov koeficient čez množice, število množic, kjer
je naš višji ali nižji za več kot MARGIN; isto po domenah.

Značilnost in velikost učinka (dodano 2026-12-21 na mentorjevo vprašanje k tabeli
po domenah): za vsak par dvostranski Wilcoxonov test predznačenih rangov na
parnih razlikah po množicah (zsplit, kot src/stats.py), Holmov popravek čez šest
parov znotraj iste skupine (skupaj oz. ena domena), ter porazdelitev razlik
(kvartila, sd) in Cohenov d_z = povprečje / sd razlik (src.stats.paired_effect,
Lakens 2013). Pri manj kot MIN_TEST množicah testa ne naredimo (p prazen). Branje:
protokola se razlikujeta (objavljeni ansambli so uglašeni, delitve so druge), zato
enakosti ne pričakujemo; značilna razlika pove le, da je odmik sistematičen, o
skladnosti pa odločata njegova velikost (absolutna razlika, d_z) in korelacija.
Po domenah je množic malo (4 do 16), zato imajo testi tam majhno moč.

Zagon (iz korena repozitorija):
    python scripts/compare_literature.py
Izhod: <zagon>/summary/literature_per_dataset.csv, literature_overall.csv,
literature_by_domain.csv, literature_report.txt.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.config import load_config  # noqa: E402
from src.stats import holm, paired_effect  # noqa: E402
from src.summary import resolve_results  # noqa: E402

# (naš algoritem, stolpec v objavljeni tabeli)
PAIRS = [("catboost", "catboost"), ("lightgbm", "lightgbm"), ("xgboost", "xgboost"),
         ("xgboost_tuned", "xgboost"), ("random_forest", "random_forest"), ("tabpfn", "tabpfn")]
DEFAULT_TREES = ["catboost", "lightgbm", "xgboost", "random_forest"]
# Vrstni red domen v izpisu in tabelah (results/datasets/cc18_domains.csv).
DOMAINS = ["Medicina in biologija", "Slike in signali", "Računalništvo in besedila",
           "Poslovanje in družba", "Naravoslovje in tehnika", "Igre in umetni podatki"]
MARGIN = 0.01
MIN_TEST = 5     # najmanj množic za Wilcoxonov test (kot src/stats.py)
ALL = "Skupaj"


class Report:
    """Izpis na zaslon in hkrati v literature_report.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


def load_ours(run_dir, tuned_dir):
    pivot = pd.read_csv(os.path.join(run_dir, "summary", "pivot.csv"),
                        float_precision="round_trip").set_index("dataset")
    tuned = pd.read_csv(os.path.join(tuned_dir, "summary", "tuning_per_dataset.csv"),
                        float_precision="round_trip").set_index("dataset")
    # Kontrola: privzeti algoritmi v tabeli uglaševanja so iz istega zagona kot pivot.
    common = tuned.index.intersection(pivot.index)
    worst = (tuned.loc[common, DEFAULT_TREES] - pivot.loc[common, DEFAULT_TREES]).abs().max().max()
    if worst > 1e-12:
        raise SystemExit(f"tuning_per_dataset.csv se ne ujema s pivot.csv (do {worst})")
    pivot["xgboost_tuned"] = tuned["xgboost_tuned"]
    return pivot


def per_dataset_table(ours, published, datasets, domains):
    props = datasets.set_index("dataset")
    ours = ours.join(props[["dataset_id", "n_rows"]])
    ours["dataset_id"] = ours["dataset_id"].astype(int)
    pub = published.set_index("dataset_id")
    shared = ours[ours["dataset_id"].isin(pub.index)].copy()
    dom = domains.set_index("dataset_id")["domain"]
    missing = sorted(set(shared["dataset_id"]) - set(dom.index))
    if missing:
        raise SystemExit(f"Množice brez domene: {missing}")
    out = pd.DataFrame({"dataset": shared.index, "dataset_id": shared["dataset_id"].values,
                        "published_name": pub.loc[shared["dataset_id"], "name"].values,
                        "domain": dom.loc[shared["dataset_id"]].values,
                        "n_rows": shared["n_rows"].values})
    for algo, col in PAIRS:
        out[algo] = shared[algo].values
        out[algo + "_published"] = pub.loc[shared["dataset_id"], col].values
        out[algo + "_diff"] = out[algo] - out[algo + "_published"]
    if out[[a for a, _ in PAIRS]].isna().any().any():
        raise SystemExit("Pri kateri od skupnih množic manjka naš rezultat")
    return out


def wilcoxon(ours, published):
    """Dvostranski Wilcoxonov test (zsplit); NaN, če je množic premalo."""
    d = ours - published
    if len(d) < MIN_TEST:
        return np.nan
    return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(ours, published, zero_method="zsplit").pvalue)


def summarise(table, label, alpha):
    rows = []
    for algo, col in PAIRS:
        o, p, d = table[algo], table[algo + "_published"], table[algo + "_diff"]
        e = paired_effect(d)
        rows.append({
            "group": label, "algorithm": algo, "published": col, "n": int(len(table)),
            "ours_mean": o.mean(), "published_mean": p.mean(), "diff_mean": d.mean(),
            "diff_median": d.median(), "diff_min": d.min(), "diff_max": d.max(),
            "pearson": stats.pearsonr(o, p).statistic if len(table) > 2 else np.nan,
            "spearman": stats.spearmanr(o, p).statistic if len(table) > 2 else np.nan,
            "n_above": int((d > MARGIN).sum()), "n_below": int((d < -MARGIN).sum()),
            "diff_q1": e["q1_diff"], "diff_q3": e["q3_diff"], "diff_sd": e["sd_diff"], "d_z": e["d_z"],
            "p": wilcoxon(o, p),
        })
    tested = [r for r in rows if not np.isnan(r["p"])]
    for r, ph in zip(tested, holm([r["p"] for r in tested])):
        r["p_holm"] = float(ph)
    for r in rows:
        r.setdefault("p_holm", np.nan)
        r["significant"] = bool(r["p_holm"] < alpha)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="cc18_boost_lr005/combined", help="Zagon z rezultati CC18")
    parser.add_argument("--tuned", default="cc18_xgb_tuned", help="Zagon poskusa uglaševanja")
    parser.add_argument("--published", default="results/literature/hollmann2025_tabzilla.csv")
    parser.add_argument("--datasets", default="results/datasets/cc18.csv")
    parser.add_argument("--domains", default="results/datasets/cc18_domains.csv")
    args = parser.parse_args()

    config = load_config()
    _, run_dir = resolve_results(args.run, config)
    _, tuned_dir = resolve_results(args.tuned, config)
    ours = load_ours(run_dir, tuned_dir)
    published = pd.read_csv(os.path.join(REPO_ROOT, args.published))
    datasets = pd.read_csv(os.path.join(REPO_ROOT, args.datasets))
    domains = pd.read_csv(os.path.join(REPO_ROOT, args.domains))
    if set(domains["dataset_id"]) != set(datasets["dataset_id"]):
        raise SystemExit("cc18_domains.csv in cc18.csv nimata istih množic")
    unknown = sorted(set(domains["domain"]) - set(DOMAINS))
    if unknown:
        raise SystemExit(f"Neznane domene: {unknown}")

    table = per_dataset_table(ours, published, datasets, domains)
    alpha = config["alpha"]
    overall = pd.DataFrame(summarise(table, ALL, alpha))
    by_domain = pd.DataFrame([r for dom in DOMAINS if (table["domain"] == dom).any()
                              for r in summarise(table[table["domain"] == dom], dom, alpha)])

    report = Report()
    report(f"Skladnost z objavljenimi rezultati: {os.path.relpath(run_dir, REPO_ROOT)} "
           f"(+ xgboost_tuned iz {os.path.relpath(tuned_dir, REPO_ROOT)}) proti {args.published}")
    report(f"  objavljenih množic {len(published)}, od tega v CC18 {len(table)} "
           f"(povezano po dataset_id); naših množic {len(datasets)}")
    report()
    report("Skupno (naš / objavljeni, razlika naš - objavljeni):")
    for _, r in overall.iterrows():
        report(f"  {r['algorithm']:14} / {r['published']:13} n={r['n']:2d}  {r['ours_mean']:.4f} / "
               f"{r['published_mean']:.4f}  razlika {r['diff_mean']:+.5f}  mediana {r['diff_median']:+.4f}  "
               f"[{r['diff_min']:+.4f}, {r['diff_max']:+.4f}]  Pearson {r['pearson']:.4f}  "
               f"Spearman {r['spearman']:.4f}  > +{MARGIN}: {r['n_above']}  < -{MARGIN}: {r['n_below']}")
    report()
    report(f"Velikost učinka in značilnost, skupaj (Wilcoxon, Holm čez {len(PAIRS)} parov, alfa {alpha}):")
    for _, r in overall.iterrows():
        report(f"  {r['algorithm']:14} razlika {r['diff_mean']:+.4f}, mediana {r['diff_median']:+.4f}, "
               f"IQR [{r['diff_q1']:+.4f}, {r['diff_q3']:+.4f}], d_z {r['d_z']:+.2f}, "
               f"p_Holm {r['p_holm']:.2g}{' *' if r['significant'] else ''}")
    report()
    report("Po domenah (povprečna razlika naš - objavljeni):")
    report(f"  {'domena':26} {'n':>3} " + " ".join(f"{a:>14}" for a, _ in PAIRS))
    for dom in DOMAINS + [ALL]:
        sub = overall if dom == ALL else by_domain[by_domain["group"] == dom]
        if sub.empty:
            continue
        diffs = sub.set_index("algorithm")["diff_mean"]
        report(f"  {dom:26} {int(sub['n'].iloc[0]):3d} " + " ".join(f"{diffs[a]:+14.4f}" for a, _ in PAIRS))
    report()
    report(f"Po domenah, d_z / p_Holm (Holm čez {len(PAIRS)} parov v domeni; '-' = manj kot {MIN_TEST} množic, "
           f"* = značilno):")
    report(f"  {'domena':26} {'n':>3} " + " ".join(f"{a:>14}" for a, _ in PAIRS))
    for dom in DOMAINS + [ALL]:
        sub = overall if dom == ALL else by_domain[by_domain["group"] == dom]
        if sub.empty:
            continue
        sub = sub.set_index("algorithm")
        cells = []
        for a, _ in PAIRS:
            r = sub.loc[a]
            ph = "-" if np.isnan(r["p_holm"]) else f"{r['p_holm']:.2g}" + ("*" if r["significant"] else "")
            cells.append(f"{r['d_z']:+.2f}/{ph}".rjust(14))
        report(f"  {dom:26} {int(sub['n'].iloc[0]):3d} " + " ".join(cells))
    report()
    report(f"Neuglašeni ansambli za več kot {MARGIN} nad objavljenimi uglašenimi:")
    for algo in DEFAULT_TREES:
        d = table.set_index("dataset")[algo + "_diff"]
        report(f"  {algo:14} " + (", ".join(f"{k} {v:+.4f}" for k, v in d[d > MARGIN].items()) or "-"))
    big = table.set_index("dataset")
    report("Množice, kjer je kateri ansambel nad objavljenim: " + ", ".join(
        f"{k} ({int(big.loc[k, 'n_rows'])} primerov)" for k in big.index
        if (big.loc[k, [a + '_diff' for a in DEFAULT_TREES]] > MARGIN).any()))
    d = big["tabpfn_diff"].sort_values()
    report("TabPFN-3.5 - TabPFN v2, najnižje: " + ", ".join(f"{k} {v:+.4f}" for k, v in d.head(3).items()))
    report("TabPFN-3.5 - TabPFN v2, najvišje: " + ", ".join(f"{k} {v:+.4f}" for k, v in d.tail(3).items()))
    report()
    report("Množice po domenah:")
    for dom in DOMAINS:
        names = table.loc[table["domain"] == dom, "dataset"].tolist()
        report(f"  {dom} ({len(names)}): {', '.join(names)}")

    out_dir = os.path.join(run_dir, "summary")
    table.to_csv(os.path.join(out_dir, "literature_per_dataset.csv"), index=False)
    overall.to_csv(os.path.join(out_dir, "literature_overall.csv"), index=False)
    by_domain.to_csv(os.path.join(out_dir, "literature_by_domain.csv"), index=False)
    with open(os.path.join(out_dir, "literature_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report.lines) + "\n")
    print(f"\nZapisano v {os.path.relpath(out_dir, REPO_ROOT)}/literature_*")


if __name__ == "__main__":
    main()
