"""Analiza dodatnega poskusa: XGBoost in LightGBM s stopnjo učenja 0,05 in 200 oz. 500 drevesi.

Poskus je sprožila mentorjeva pripomba k prvemu osnutku (2026-12-01); zasnova in
načrt analize sta bila zapisana pred zagonom (CLAUDE.md, What is next, korak 9).
Štiri različice (config.yaml: boost_lr005) primerja s privzetima XGBoost in
LightGBM ter z ostalimi algoritmi diplome na istih foldih. Nobena različica ni
izbrana na podatkih, zato vedno poročamo vse štiri. Vse številke tega poskusa, ki
gredo v diplomo, izpiše ta skript.

Trije zagoni in njihove reference (privzeti algoritmi diplome):
    cc18_boost_lr005        cc18_v4/combined          72 naborov
    medic3_raw_boost_lr005  medic3_raw_v2/combined    en nabor, 220 razredov
    medic3_160_boost_lr005  medic3_160_v2/combined    en nabor, 160 razredov

Kaj izračuna za vsak zagon (ROC-AUC, točnost, logaritemska izguba):
  1. Preverbe: število vrstic, napake, parametri v stolpcu hyperparameters enaki
     config.yaml, isti foldi kot v referenci (n_train, n_test, n_classes),
     privzeta XGBoost in LightGBM proti referenci.
  2. Različica proti svojemu privzetemu algoritmu. CC18: Wilcoxonov test na
     povprečjih po naborih; Medic3: popravljeni t-test za ponovljeno prečno
     preverjanje. Holmov popravek čez štiri različice.
  3. Različica proti ostalim algoritmom: v tabeli diplome zamenja svoj privzeti
     algoritem, nato isti testi in ista družina primerjav kot v diplomi (vsi pari,
     Holm; src/stats.py). Tako je razvidno, ali bi se sklepi diplome spremenili.
  4. CC18: vrstni red algoritmov, če sta zamenjana oba privzeta hkrati.
  5. CC18, časi: razmerje median po naborih; koliko učenj je zastalo.
  6. Medic3: razpon po foldih (mentor navaja 48,37 % točnosti) in ali LightGBM
     še vedno odpove (ROC-AUC blizu 0,5).
  Pri 2., 3. in primerjavi z uglašenim XGBoost še velikost učinka (dodano
  2026-12-21): kvartila in sd dobička ter Cohenov d_z (src.stats.paired_effect,
  Lakens 2013); pozitiven d_z pomeni boljšo različico. Pri Medic3 so enote foldi,
  zato je d_z tam precenjen in je le opis doslednosti po foldih.
Raziskovalno (ni bilo v načrtu, tako je treba tudi poročati): nenasičeni nabori
CC18, odvisnost dobička od števila razredov, 500 proti 200 drevesom in primerjava
z uglašenim XGBoost (cc18_xgb_tuned) na skupnih naborih.

"Dobiček" je povsod razlika, usmerjena tako, da pozitivna pomeni boljšo različico
(pri logaritemski izgubi torej privzeti - različica).

Zagon (iz korena repozitorija):
    python scripts/analyze_boost_lr005.py
    python scripts/analyze_boost_lr005.py --only medic3_raw_boost_lr005
Izhod: <zagon>/summary/boost_report.txt, boost_overall.csv, boost_vs_default.csv,
boost_vs_others.csv; pri CC18 še boost_per_dataset.csv, boost_classes.csv,
boost_vs_tuned.csv in boost_times.csv.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.config import load_config  # noqa: E402
from src.metrics import HIGHER_IS_BETTER  # noqa: E402
from src.stats import (  # noqa: E402
    corrected_resampled_ttest, holm, paired_effect, single_dataset_tests, wilcoxon_holm,
)
from src.summary import METRIC_LABELS, rank_matrix, resolve_results, saturated_mask  # noqa: E402

RUNS = [("cc18_boost_lr005", "cc18_v4/combined"),
        ("medic3_raw_boost_lr005", "medic3_raw_v2/combined"),
        ("medic3_160_boost_lr005", "medic3_160_v2/combined")]
TUNED_RUN, TUNED = "cc18_xgb_tuned", "xgboost_tuned"
METRICS = list(HIGHER_IS_BETTER)
KEYS = ["dataset", "repeat", "fold"]
MENTOR_ACCURACY = 0.4837       # mentorjev XGBoost na Medic3: 0,05, 200 dreves, globina 6
# Učenje je "zastalo", če traja več kot 10x dlje od najhitrejšega istega algoritma na istem
# naboru in več kot 1 s (pod 1 s je razlika le zagon niti pri prvem učenju).
STALL_FACTOR, STALL_MIN_S = 10, 1.0
COLLAPSE_ROC_AUC = 0.6         # fold z nižjim ROC-AUC štejemo za odpoved LightGBM
CLASS_GROUPS = [("2 razreda", 2, 2), ("3 do 9 razredov", 3, 9), ("10 ali več razredov", 10, 10 ** 6)]
NAMES = {"tabpfn": "TabPFN-3.5", "tabicl": "TabICL", "catboost": "CatBoost",
         "lightgbm": "LightGBM (privzeti)", "xgboost": "XGBoost (privzeti)",
         "random_forest": "Naključni gozd", "xgboost_tuned": "XGBoost (uglašeni)",
         "xgboost_lr005_n200": "XGBoost 0,05/200", "xgboost_lr005_n500": "XGBoost 0,05/500",
         "lightgbm_lr005_n200": "LightGBM 0,05/200", "lightgbm_lr005_n500": "LightGBM 0,05/500"}


class Report:
    """Izpis na zaslon in hkrati v boost_report.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


def load(run, config):
    """results.csv z dodanima accuracy in log_loss iz metrics.csv ter stolpcem failed."""
    csv, base = resolve_results(run, config)
    df = pd.read_csv(csv, dtype={"dataset_id": str}, float_precision="round_trip")
    m = pd.read_csv(os.path.join(base, "metrics.csv"), float_precision="round_trip")
    keys = ["run_id", "dataset", "algorithm", "repeat", "fold"]
    df = df.merge(m[keys + ["accuracy", "log_loss"]], on=keys, how="left", validate="one_to_one")
    df["failed"] = df["error"].notna() | df[METRICS].isna().any(axis=1)
    return df, base


def sign(metric):
    return 1 if HIGHER_IS_BETTER[metric] else -1


def wilcoxon(a, b):
    """Dvostranski Wilcoxonov test predznačenih rangov (ničle zsplit, kot src/stats.py)."""
    d = a - b
    return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)


def effect(gain):
    """Velikost učinka dobička: kvartila, sd in Cohenov d_z (src.stats.paired_effect).

    Ker je dobiček usmerjen, pozitiven d_z vedno pomeni boljšo različico (tudi pri
    logaritemski izgubi). Pri Medic3 so enote foldi, zato je d_z precenjen (glej
    VELIKOST UČINKA v src/stats.py).
    """
    e = paired_effect(gain)
    return {"q1_gain": e["q1_diff"], "q3_gain": e["q3_diff"], "sd_gain": e["sd_diff"], "d_z": e["d_z"]}


def add_holm(rows, alpha):
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"], r["significant"] = float(p), bool(p < alpha)
    return rows


def check(report, new, ref, variants, config):
    """Preverbe pred analizo; napačen zagon analizo ustavi."""
    fits = config["n_splits"] * config["n_repeats"]
    datasets = sorted(new["dataset"].unique())
    algos = sorted(new["algorithm"].unique())
    expected = len(datasets) * len(algos) * fits
    duplicated = int(new.duplicated(KEYS + ["algorithm"]).sum())
    report(f"  vrstic {len(new)} (pričakovanih {expected} = {len(datasets)} x {len(algos)} x {fits}), "
           f"podvojenih {duplicated}, neuspelih {int(new['failed'].sum())}, "
           f"commit {', '.join(sorted(new['git_commit'].unique()))}")
    wrong = [name for name, spec in variants.items()
             if not (new.loc[new["algorithm"] == name, "hyperparameters"].map(json.loads)
                     == {k: v for k, v in spec.items() if k != "base"}).all()]
    report(f"  parametri vseh različic enaki config.yaml: {not wrong}")
    shape = ["n_train", "n_test", "n_classes"]
    a = new[new["algorithm"] == "xgboost"].set_index(KEYS)[shape].sort_index()
    b = ref[ref["algorithm"] == "xgboost"].set_index(KEYS)[shape].sort_index()
    same_folds = a.equals(b)
    report(f"  isti nabori in foldi kot v referenci: {same_folds}")
    for algo in ("xgboost", "lightgbm"):
        x = new[new["algorithm"] == algo].set_index(KEYS)["roc_auc"]
        d = (x - ref[ref["algorithm"] == algo].set_index(KEYS)["roc_auc"]).abs()
        report(f"  {NAMES[algo]} proti referenci: enakih {int((d == 0).sum())} od {len(d)}, "
               f"največja razlika ROC-AUC {d.max():.1e}")
    if len(new) != expected or duplicated or new["failed"].any() or wrong or not same_folds:
        raise SystemExit("Preverbe niso uspele - analize ne nadaljujem.")


# --------------------------------------------------------------------------- #
# CC18: več naborov                                                            #
# --------------------------------------------------------------------------- #

def analyse_cc18(report, new, ref, variants, config):
    alpha = config["alpha"]
    thesis = [a for a in NAMES if a in set(ref["algorithm"])]
    both = pd.concat([ref, new[new["algorithm"].isin(variants)]], ignore_index=True)
    pivots = {m: both.groupby(["dataset", "algorithm"])[m].mean().unstack() for m in METRICS}
    saturated = saturated_mask(pivots["roc_auc"][thesis], config["saturation_threshold"])
    n_classes = new.groupby("dataset")["n_classes"].first()
    subsets = {"vsi": saturated.index, "nenasičeni": saturated.index[~saturated]}
    vs_default, vs_others, overall = [], [], []

    for metric in METRICS:
        pivot, s = pivots[metric], sign(metric)
        report()
        report(f"== {METRIC_LABELS[metric]} ==")
        for subset, names in subsets.items():
            p = pivot.loc[names]
            block = []
            for name, spec in variants.items():
                gain = s * (p[name] - p[spec["base"]])
                block.append({"metric": metric, "subset": subset, "n": len(p), "variant": name,
                              "default": spec["base"], "mean_default": p[spec["base"]].mean(),
                              "mean_variant": p[name].mean(), "mean_gain": gain.mean(),
                              "median_gain": gain.median(), "better": int((gain > 0).sum()),
                              "worse": int((gain < 0).sum()), "p": wilcoxon(p[name], p[spec["base"]]),
                              **effect(gain)})
            vs_default += add_holm(block, alpha)
            report(f"  različica proti svojemu privzetemu algoritmu, {subset} ({len(p)}):")
            for r in block:
                report(f"    {NAMES[r['variant']]:18s} dobiček povp. {r['mean_gain']:+.4f}, mediana "
                       f"{r['median_gain']:+.4f}, IQR [{r['q1_gain']:+.4f}, {r['q3_gain']:+.4f}], "
                       f"d_z {r['d_z']:+.2f}, boljša/slabša {r['better']}/{r['worse']}, "
                       f"p_Holm {r['p_holm']:.2g}{' *' if r['significant'] else ''}")

        # Različica zamenja svoj privzeti algoritem v tabeli diplome (vseh 72 naborov).
        report("  različica namesto privzetega algoritma v tabeli diplome (15 parov, Holm):")
        for name, spec in variants.items():
            table = pivot[[name if a == spec["base"] else a for a in thesis]]
            pairs = wilcoxon_holm(table, alpha, HIGHER_IS_BETTER[metric])
            text = []
            for _, r in pairs[(pairs["a"] == name) | (pairs["b"] == name)].iterrows():
                first = r["a"] == name
                other = r["b"] if first else r["a"]
                gain = s * (table[name] - table[other])
                row = {"metric": metric, "variant": name, "other": other, "n": int(r["n"]),
                       "mean_gain": gain.mean(), "median_gain": gain.median(),
                       "better": int(r["wins_a"] if first else r["wins_b"]),
                       "worse": int(r["wins_b"] if first else r["wins_a"]),
                       "p": r["p"], "p_holm": r["p_holm"], "significant": bool(r["significant"]),
                       **effect(gain)}
                vs_others.append(row)
                text.append(f"{NAMES[other]} {row['better']}:{row['worse']} p_Holm {row['p_holm']:.2g}"
                            f"{' *' if row['significant'] else ''} d_z {row['d_z']:+.2f}")
            report(f"    {NAMES[name]}: " + "; ".join(text))

        # Vrstni red: tabela diplome, oba privzeta zamenjana z 200 oz. 500 drevesi, vseh deset.
        tables = {"diploma": thesis}
        for n in sorted({spec["n_estimators"] for spec in variants.values()}):
            swap = {spec["base"]: name for name, spec in variants.items() if spec["n_estimators"] == n}
            tables[f"zamenjana_{n}"] = [swap.get(a, a) for a in thesis]
        tables["vseh_deset"] = thesis + list(variants)
        report("  vrstni red po povprečnem rangu (povprečje metrike / rang):")
        for label, columns in tables.items():
            ranks = rank_matrix(pivot[columns], HIGHER_IS_BETTER[metric]).mean().sort_values()
            for a, rank in ranks.items():
                overall.append({"metric": metric, "table": label, "n": len(pivot), "algorithm": a,
                                "mean": pivot[a].mean(), "mean_rank": rank})
            report(f"    {label}: " + ", ".join(
                f"{NAMES[a]} {pivot[a].mean():.4f} / {rank:.2f}" for a, rank in ranks.items()))

    # Raziskovalno ---------------------------------------------------------------------
    report()
    report("== raziskovalno (ni bilo v načrtu) ==")
    report("  dobiček proti številu razredov:")
    class_rows = []
    for metric in METRICS:
        for name, spec in variants.items():
            gain = sign(metric) * (pivots[metric][name] - pivots[metric][spec["base"]])
            rho = stats.spearmanr(n_classes.reindex(gain.index), gain)
            for label, lo, hi in CLASS_GROUPS:
                g = gain[n_classes.reindex(gain.index).between(lo, hi)]
                class_rows.append({"metric": metric, "variant": name, "classes": label, "n": len(g),
                                   "mean_gain": g.mean(), "median_gain": g.median(),
                                   "better": int((g > 0).sum()), "worse": int((g < 0).sum()),
                                   "spearman_rho": rho.statistic, "spearman_p": rho.pvalue})
            parts = [f"{r['classes']} ({r['n']}) {r['mean_gain']:+.4f} {r['better']}/{r['worse']}"
                     for r in class_rows[-len(CLASS_GROUPS):]]
            report(f"    {METRIC_LABELS[metric]}, {NAMES[name]}: " + "; ".join(parts)
                   + f"; Spearman {rho.statistic:+.2f} (p = {rho.pvalue:.2g})")

    report("  500 proti 200 drevesom (dobiček 500):")
    for metric in METRICS:
        for base in ("xgboost", "lightgbm"):
            a, b = pivots[metric][f"{base}_lr005_n500"], pivots[metric][f"{base}_lr005_n200"]
            gain = sign(metric) * (a - b)
            report(f"    {METRIC_LABELS[metric]}, {base}: povp. {gain.mean():+.4f}, mediana "
                   f"{gain.median():+.4f}, boljše/slabše {int((gain > 0).sum())}/{int((gain < 0).sum())}, "
                   f"p = {wilcoxon(a, b):.2g}")

    gain = pivots["roc_auc"]["xgboost_lr005_n200"] - pivots["roc_auc"]["xgboost"]
    order = gain.sort_values()
    report("  XGBoost 0,05/200, ROC-AUC: največji dobički " + ", ".join(
        f"{d} {v:+.4f}" for d, v in order[::-1][:4].items()) + "; največje izgube " + ", ".join(
        f"{d} {v:+.4f}" for d, v in order[:4].items()))

    tuned, _ = load(TUNED_RUN, config)
    shared = sorted(tuned["dataset"].unique())
    report(f"  proti uglašenemu XGBoost ({TUNED_RUN}) na {len(shared)} skupnih naborih:")
    tuned_rows = []
    for metric in METRICS:
        p = pivots[metric].loc[shared].copy()
        p[TUNED] = tuned.groupby("dataset")[metric].mean()
        for name in ("xgboost_lr005_n200", "xgboost_lr005_n500", TUNED):
            gain = sign(metric) * (p[name] - p["xgboost"])
            to_tuned = sign(metric) * (p[TUNED] - p[name])
            tuned_rows.append({"metric": metric, "n": len(p), "algorithm": name, "mean": p[name].mean(),
                               "gain_vs_default": gain.mean(), "tuned_minus_this": to_tuned.mean(),
                               "tuned_better": int((to_tuned > 0).sum()),
                               "p_vs_tuned": np.nan if name == TUNED else wilcoxon(p[TUNED], p[name]),
                               "d_z_gain_vs_default": effect(gain)["d_z"],
                               "d_z_tuned_minus_this": np.nan if name == TUNED else effect(to_tuned)["d_z"]})
        report(f"    {METRIC_LABELS[metric]}: privzeti {p['xgboost'].mean():.4f}; " + "; ".join(
            f"{NAMES[r['algorithm']]} {r['mean']:.4f} (dobiček {r['gain_vs_default']:+.4f}"
            + ("" if r["algorithm"] == TUNED else
               f", uglašeni boljši na {r['tuned_better']}, p = {r['p_vs_tuned']:.2g}, "
               f"d_z {r['d_z_tuned_minus_this']:+.2f}") + ")"
            for r in tuned_rows[-3:]))

    # Časi ------------------------------------------------------------------------------
    report()
    report("== časi učenja (le mediane; foldi istega nabora na istem vozlišču, razen velikih) ==")
    for label, df in (("zagon", new), ("referenca", ref[ref["algorithm"].isin(["xgboost", "lightgbm"])])):
        fastest = df.groupby(["dataset", "algorithm"])["train_time_s"].transform("min")
        slow = df[(df["train_time_s"] > STALL_FACTOR * fastest) & (df["train_time_s"] > STALL_MIN_S)]
        report(f"  {label}: zastalih učenj (več kot {STALL_FACTOR}x najhitrejše istega algoritma na istem "
               f"naboru in več kot {STALL_MIN_S:g} s) {len(slow)} od {len(df)}, na {slow['dataset'].nunique()} naborih"
               + (f", najdaljše {slow['train_time_s'].max():.0f} s, zapisana "
                  f"{slow['timestamp'].min()} do {slow['timestamp'].max()}" if len(slow) else ""))
    # Če zastane večina učenj, je pokvarjena tudi mediana. Primerjava znotraj zagona tega ne ujame
    # (lahko zastanejo vsa), zato mediano privzetega algoritma primerjamo z referenco.
    medians = new.groupby(["dataset", "algorithm"])["train_time_s"].median().unstack()
    ref_medians = ref.groupby(["dataset", "algorithm"])["train_time_s"].median().unstack()
    bad = [(d, a) for a in ("xgboost", "lightgbm") for d in medians.index
           if medians.loc[d, a] > max(STALL_FACTOR * ref_medians.loc[d, a], STALL_MIN_S)]
    report("  neuporabna mediana privzetega algoritma (proti referenci): " + (", ".join(
        f"{d} / {a} {medians.loc[d, a]:.0f} s namesto {ref_medians.loc[d, a]:.2f} s" for d, a in bad) or "nobena"))
    time_rows = []
    for name, spec in variants.items():
        use = [d for d in medians.index if (d, spec["base"]) not in bad]
        ratio = medians.loc[use, name] / medians.loc[use, spec["base"]]
        time_rows.append({"variant": name, "default": spec["base"], "n": len(ratio),
                          "median_ratio": ratio.median(), "q25": ratio.quantile(0.25),
                          "q75": ratio.quantile(0.75)})
        report(f"  {NAMES[name]} proti privzetemu: mediana razmerij {ratio.median():.1f} "
               f"(IQR {ratio.quantile(0.25):.1f}-{ratio.quantile(0.75):.1f}, {len(ratio)} naborov)")

    per_dataset = pd.DataFrame({"n_classes": n_classes, "saturated": saturated})
    for metric in METRICS:
        per_dataset = per_dataset.join(pivots[metric].add_prefix(f"{metric}__"))
    return {"overall": overall, "vs_default": vs_default, "vs_others": vs_others,
            "per_dataset": per_dataset.reset_index(), "classes": class_rows,
            "vs_tuned": tuned_rows, "times": time_rows}


# --------------------------------------------------------------------------- #
# Medic3: en nabor                                                             #
# --------------------------------------------------------------------------- #

def analyse_medic3(report, new, ref, variants, config):
    alpha = config["alpha"]
    only_variants = new[new["algorithm"].isin(variants)]
    both = pd.concat([ref, only_variants], ignore_index=True)
    usable = [a for a in NAMES if a in set(both["algorithm"])
              and not both.loc[both["algorithm"] == a, "failed"].any()]
    ratio = float(new["n_test"].mean() / new["n_train"].mean())
    overall, vs_default, vs_others = [], [], []

    report()
    report("== povprečje, standardni odklon in razpon 15 foldov (privzeti algoritmi iz reference) ==")
    for metric in METRICS:
        by_fold = both.pivot(index="fold", columns="algorithm", values=metric)[usable]
        order = by_fold.mean().sort_values(ascending=not HIGHER_IS_BETTER[metric])
        for a in order.index:
            x = by_fold[a]
            overall.append({"metric": metric, "algorithm": a, "n_folds": len(x), "mean": x.mean(),
                            "std": x.std(ddof=1), "min": x.min(), "max": x.max()})
            report(f"  {METRIC_LABELS[metric]:20s} {NAMES[a]:20s} {x.mean():.4f} ± {x.std(ddof=1):.4f} "
                   f"({x.min():.4f}-{x.max():.4f})")

    for metric in METRICS:
        by_fold, s = both.pivot(index="fold", columns="algorithm", values=metric), sign(metric)
        report()
        report(f"== {METRIC_LABELS[metric]} ==")
        block = []
        for name, spec in variants.items():
            gain = s * (by_fold[name] - by_fold[spec["base"]])
            t, p = corrected_resampled_ttest(gain.to_numpy(), ratio)
            block.append({"metric": metric, "variant": name, "default": spec["base"],
                          "mean_default": by_fold[spec["base"]].mean(), "mean_variant": by_fold[name].mean(),
                          "mean_gain": gain.mean(), "better": int((gain > 0).sum()),
                          "worse": int((gain < 0).sum()), "t": t, "p": p, **effect(gain)})
        vs_default += add_holm(block, alpha)
        report("  različica proti svojemu privzetemu algoritmu (popravljeni t-test, Holm čez 4;")
        report("  d_z po foldih je precenjen, ker se učne množice prekrivajo - le opis doslednosti):")
        for r in block:
            report(f"    {NAMES[r['variant']]:18s} dobiček {r['mean_gain']:+.4f}, IQR [{r['q1_gain']:+.4f}, "
                   f"{r['q3_gain']:+.4f}], d_z {r['d_z']:+.2f}, foldi "
                   f"{r['better']}/{r['worse']}, p_Holm {r['p_holm']:.2g}{' *' if r['significant'] else ''}")
        report("  različica namesto privzetega algoritma v tabeli diplome (vsi pari, Holm):")
        for name, spec in variants.items():
            table = both[~both["algorithm"].isin([v for v in variants if v != name] + [spec["base"]])]
            pairs, excluded, _ = single_dataset_tests(table, alpha, metric)
            text = []
            for _, r in pairs[(pairs["a"] == name) | (pairs["b"] == name)].iterrows():
                first = r["a"] == name
                other = r["b"] if first else r["a"]
                row = {"metric": metric, "variant": name, "other": other, "n_pairs_holm": len(pairs),
                       "mean_gain": s * (r["mean_diff"] if first else -r["mean_diff"]),
                       "better": int(r["wins_a"] if first else r["wins_b"]),
                       "worse": int(r["wins_b"] if first else r["wins_a"]),
                       "p": r["p"], "p_holm": r["p_holm"], "significant": bool(r["significant"]),
                       **effect(s * (by_fold[name] - by_fold[other]))}
                vs_others.append(row)
                text.append(f"{NAMES[other]} {row['mean_gain']:+.4f} {row['better']}:{row['worse']} "
                            f"p_Holm {row['p_holm']:.2g}{' *' if row['significant'] else ''}")
            report(f"    {NAMES[name]} ({len(pairs)} parov): " + "; ".join(text))
        gain = s * (by_fold["xgboost_lr005_n500"] - by_fold["xgboost_lr005_n200"])
        report(f"  raziskovalno, XGBoost 500 proti 200 drevesom: dobiček {gain.mean():+.4f}, foldi "
               f"{int((gain > 0).sum())}/{int((gain < 0).sum())}, "
               f"p = {corrected_resampled_ttest(gain.to_numpy(), ratio)[1]:.2g}")
    if excluded:
        report(f"  brez primerjave (neuspeh na vsaj enem foldu): {', '.join(NAMES[a] for a in excluded)}")

    report()
    report("== mentorjeva vrednost in odpoved LightGBM ==")
    x = new[new["algorithm"] == "xgboost_lr005_n200"]["accuracy"]
    report(f"  XGBoost 0,05/200 (mentorjeva nastavitev): točnost {x.mean():.4f}, foldi {x.min():.4f}-"
           f"{x.max():.4f}; mentor navaja {MENTOR_ACCURACY:.4f}, foldov z vsaj toliko "
           f"{int((x >= MENTOR_ACCURACY).sum())} od {len(x)}")
    for algo in ["lightgbm"] + [v for v, spec in variants.items() if spec["base"] == "lightgbm"]:
        x = new[new["algorithm"] == algo]["roc_auc"]
        report(f"  {NAMES[algo]}, ta zagon: ROC-AUC {x.mean():.4f} ({x.min():.4f}-{x.max():.4f}), foldov pod "
               f"{COLLAPSE_ROC_AUC} {int((x < COLLAPSE_ROC_AUC).sum())} od {len(x)}")
    return {"overall": overall, "vs_default": vs_default, "vs_others": vs_others}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=[r for r, _ in RUNS], help="Analiziraj le en zagon (privzeto vse tri)")
    args = parser.parse_args()

    config = load_config()
    variants = config["boost_lr005"]
    for run, reference in RUNS:
        if args.only and run != args.only:
            continue
        report = Report()
        new, run_dir = load(run, config)
        ref, ref_dir = load(reference, config)
        report(f"Stopnja učenja 0,05: {os.path.relpath(run_dir, REPO_ROOT)} proti "
               f"{os.path.relpath(ref_dir, REPO_ROOT)}")
        check(report, new, ref, variants, config)
        analyse = analyse_medic3 if new["dataset"].nunique() == 1 else analyse_cc18
        tables = analyse(report, new, ref, variants, config)
        out_dir = os.path.join(run_dir, "summary")
        os.makedirs(out_dir, exist_ok=True)
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"boost_{name}.csv"), index=False)
        with open(os.path.join(out_dir, "boost_report.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(report.lines) + "\n")
        print(f"\nZapisano v {os.path.relpath(out_dir, REPO_ROOT)}/boost_*\n")


if __name__ == "__main__":
    main()
