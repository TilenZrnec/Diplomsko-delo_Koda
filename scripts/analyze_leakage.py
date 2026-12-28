"""Test uhajanja podatkov: vnaprej določena analiza zagona (zasnova, utemeljitve in viri
v results/runs/cc18_leakage/DESIGN.md; parametri v config.yaml, razdelek leakage).

    python scripts/analyze_leakage.py cc18_leakage --reference medic3_160_leakage
    python scripts/analyze_leakage.py leakage_smoke_local          # tehnični preizkus

Razširitev 2026-12-21 (results/runs/cc18_leakage_ext/DESIGN.md), skupini B in C:
    python scripts/analyze_leakage.py cc18_leakage_ext --reference medic3_160_leakage \
        --only saturated --tag saturated                             # B: 29 nasičenih
    python scripts/analyze_leakage.py cc18_leakage_ext --also cc18_leakage \
        --reference medic3_160_leakage --tag all                     # C: vseh 64

Kaj izračuna:
  1. Za vsak nabor, algoritem in različico povprečni ROC-AUC čez folde.
  2. padec = ROC-AUC(original) - ROC-AUC(različica), za vsako spremenjeno različico.
  3. delta = padec(temeljni model) - padec(CatBoost). Kontrola odšteje del padca, ki
     ga povzroči že sama sprememba podatkov (šum, razbite vezi); monotona preslikava
     drevesa skoraj ne spremeni, temeljni model pa dobi drugačne vrednosti.
  4. Enostranski Wilcoxonov test predznačenih rangov čez nabore, H1: delta > 0
     (temeljni model pade bolj kot kontrola, kot bi pri pomnjenju); ničle razdeli
     zero_method="zsplit" kot src/stats.py (Demšar 2006). Holmov popravek čez obe
     spremenjeni različici znotraj modela. Glavni model je leakage.primary
     (TabPFN-3.5), ostali (TabICL) so drugotni rezultat.
  5. Referenca (--reference, Medic3-160, nikoli objavljen): enak delta in še po
     foldih. Vnaprej določeno pravilo: značilen rezultat na CC18 je skladen s
     pomnjenjem le, če je delta na referenci ZNAČILNO MANJŠI od mediane delta na
     CC18 - enostranski popravljeni t-test za ponovljeno prečno preverjanje na
     foldih reference (Bouckaert in Frank 2004, popravek Nadeau in Bengio 2003;
     src/stats.py), H1: povprečni delta na referenci < mediana delta na CC18.
     Sicer ga ne moremo ločiti od splošne občutljivosti modela na preslikavo.
     (Prvotno pravilo brez testa, »delta na referenci < mediana«, je na
     sintetičnih podatkih z enakim padcem na obeh straneh dalo napačen sklep -
     šum foldov ga naredi skoraj za met kovanca; spremenjeno 2026-10-21, pred
     vsakim zagonom na pravih podatkih, glej DESIGN.md.)

  6. Velikost učinka (dodano 2026-12-21 po mentorjevih pripombah, pred rezultati
     razširitve; test in odločitev se ne spremenita): Cohenov d_z = povprečje delta /
     vzorčni standardni odklon delta čez nabore (Lakens 2013, enačba 6; Cohenove meje
     0,2/0,5/0,8 so le dogovor, Lakens: »arbitrary«), povprečje, mediana in IQR delta ter
     prednost temeljnega modela pred CatBoostom (ROC-AUC modela - ROC-AUC CatBoosta,
     povprečje čez nabore) na izvirni in spremenjeni različici in delež izgubljene
     prednosti 1 - prednost(različica) / prednost(original) = povprečje delta / prednost(
     original); le kjer je izvirna prednost pozitivna, pri skupini --only saturated nikoli
     (majhna prednost, nestabilen delež - DESIGN.md razširitve).

Možnosti za razširitev: --also ZAGON združi še druge zagone (nabori se ne smejo
prekrivati), --only saturated|nonsaturated obdrži le nabore, ki so v diplomskem zagonu
(--check-against) nasičeni (najboljši povprečni ROC-AUC >= saturation_threshold) oziroma
nenasičeni, --tag IME izhodne datoteke poimenuje leakage_IME_*, --out-dir jih zapiše
drugam (npr. za preizkus).

Preverbe (niso del testa): vse pričakovane vrstice brez napak (nabor, kjer katerikoli
algoritem v katerikoli različici ni uspel, je iz testa izločen in izpisan); padec
CatBoosta pri monotoni različici (naj bo ~0); izvirna različica proti diplomskim
rezultatom na istih foldih (--check-against; CatBoost naj bo enak, temeljna modela
do ~1e-3 zaradi GPU).

Izhod: <zagon>/summary/leakage_per_dataset.csv, leakage_tests.csv/.tex,
leakage_reference.csv (z referenco) in leakage_report.txt (to, kar se izpiše).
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
from src.stats import corrected_resampled_ttest, holm  # noqa: E402
from src.summary import resolve_results, to_latex  # noqa: E402

# Najmanj naborov za Wilcoxonov test: pri n = 5 je najmanjša enostranska p = 1/32.
MIN_DATASETS = 6
NAMES = {"tabpfn": "TabPFN-3.5", "tabicl": "TabICL", "catboost": "CatBoost",
         "monotone": "monotona preslikava", "monotone_noise": "preslikava s šumom"}


class Report:
    """Izpis na zaslon in hkrati v leakage_report.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


def load_run(path_or_id, config):
    """results.csv zagona testa uhajanja; doda base_id (nabor brez pripone različice)."""
    csv, run_dir = resolve_results(path_or_id, config)
    df = pd.read_csv(csv, dtype={"dataset_id": str}, float_precision="round_trip")
    if "perturbation" not in df.columns or df["perturbation"].isna().any():
        raise SystemExit(f"{csv}: ni zagon testa uhajanja (manjka stolpec perturbation)")
    unknown = set(df["perturbation"]) - set(config["leakage"]["arms"])
    if unknown:
        raise SystemExit(f"{csv}: neznane različice {sorted(unknown)}")
    df["base_id"] = [i[: -len(a) - 1] for i, a in zip(df["dataset_id"], df["perturbation"])]
    df["base_name"] = [n[: -len(a) - 1] for n, a in zip(df["dataset"], df["perturbation"])]
    return df, run_dir


def complete_datasets(df, leakage, n_folds, report):
    """Vrne vrstice le tistih naborov, kjer je vsak (algoritem, različica) uspel na vseh foldih."""
    good = df[df["error"].isna() & df["roc_auc"].notna()]
    counts = good.groupby(["base_id", "algorithm", "perturbation"])["fold"].nunique()
    keep = []
    for base in sorted(df["base_id"].unique()):
        missing = [(alg, arm) for alg in leakage["algorithms"] for arm in leakage["arms"]
                   if counts.get((base, alg, arm), 0) != n_folds]
        if missing:
            report(f"  IZLOČEN {base}: nepopolno ali z napako {missing}")
        else:
            keep.append(base)
    return good[good["base_id"].isin(keep)]


def deltas(df, leakage):
    """Tabela (nabor, model, različica): povprečni ROC-AUC, padca in delta."""
    control = leakage["control"]
    perturbed = [a for a in leakage["arms"] if a != "original"]
    means = df.groupby(["base_id", "base_name", "algorithm", "perturbation"])["roc_auc"].mean()
    means = means.unstack("perturbation")
    rows = []
    for (base, name, alg), m in means.iterrows():
        if alg == control:
            continue
        c = means.loc[(base, name, control)]
        for arm in perturbed:
            drop_model = m["original"] - m[arm]
            drop_control = c["original"] - c[arm]
            rows.append({
                "dataset_id": base, "dataset": name, "model": alg, "arm": arm,
                "auc_original": m["original"], "auc_arm": m[arm],
                "drop_model": drop_model,
                "control_auc_original": c["original"], "control_auc_arm": c[arm],
                "drop_control": drop_control,
                "delta": drop_model - drop_control,
            })
    return pd.DataFrame(rows)


def fold_deltas(df, leakage, model, arm):
    """delta po foldih (isti foldi v vseh različicah) za en model in eno različico."""
    p = df.pivot_table(index=["algorithm", "fold"], columns="perturbation", values="roc_auc")
    drop = p["original"] - p[arm]
    return (drop.loc[model] - drop.loc[leakage["control"]]).sort_index()


def run_tests(per_dataset, leakage, alpha, allow_share=True):
    rows = []
    models = [leakage["primary"]] + [a for a in leakage["algorithms"]
                                      if a not in (leakage["primary"], leakage["control"])]
    for model in models:
        block = []
        for arm in [a for a in leakage["arms"] if a != "original"]:
            d = per_dataset[(per_dataset["model"] == model) & (per_dataset["arm"] == arm)]["delta"]
            row = {"model": model, "role": "glavni" if model == leakage["primary"] else "drugotni",
                   "arm": arm, "n": len(d), "median_delta": d.median(), "mean_delta": d.mean(),
                   "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
                   "statistic": np.nan, "p": np.nan}
            if len(d) >= MIN_DATASETS:
                res = stats.wilcoxon(d, zero_method="zsplit", alternative="greater")
                row["statistic"], row["p"] = float(res.statistic), float(res.pvalue)
            row.update(effect_sizes(per_dataset, model, arm, allow_share=allow_share))
            block.append(row)
        ps = [r["p"] for r in block]
        adjusted = holm(ps) if not any(np.isnan(ps)) else [np.nan] * len(ps)
        for r, ph in zip(block, adjusted):
            r["p_holm"] = ph
            r["significant"] = bool(ph < alpha) if not np.isnan(ph) else None
        rows += block
    return pd.DataFrame(rows)


def effect_sizes(per_dataset, model, arm, allow_share=True):
    """Velikost učinka za en model in eno različico (točka 6 v opisu modula)."""
    d = per_dataset[(per_dataset["model"] == model) & (per_dataset["arm"] == arm)]
    delta = d["delta"]
    sd = float(delta.std(ddof=1)) if len(delta) > 1 else np.nan
    lead_original = float((d["auc_original"] - d["control_auc_original"]).mean())
    lead_arm = float((d["auc_arm"] - d["control_auc_arm"]).mean())
    share = np.nan
    if allow_share and lead_original > 0:
        share = 1.0 - lead_arm / lead_original
    return {"sd_delta": sd, "d_z": float(delta.mean()) / sd if sd and sd > 0 else np.nan,
            "q1_delta": float(delta.quantile(0.25)), "q3_delta": float(delta.quantile(0.75)),
            "iqr_delta": float(delta.quantile(0.75) - delta.quantile(0.25)),
            "lead_original": lead_original, "lead_arm": lead_arm, "share_lead_lost": share}


def saturated_ids(other, threshold):
    """Nabori, ki so v diplomskem zagonu nasičeni (najboljši povprečni ROC-AUC >= prag)."""
    csv, _ = resolve_results(other)
    thesis = pd.read_csv(csv, dtype={"dataset_id": str}, float_precision="round_trip")
    best = thesis.groupby(["dataset_id", "algorithm"])["roc_auc"].mean().groupby("dataset_id").max()
    return set(best[best >= threshold].index)


def check_against(df, other, label, report):
    """Izvirna različica proti diplomskemu zagonu na istih (nabor, algoritem, fold)."""
    csv, _ = resolve_results(other)
    thesis = pd.read_csv(csv, dtype={"dataset_id": str}, float_precision="round_trip")
    mine = df[df["perturbation"] == "original"][["base_id", "algorithm", "fold", "roc_auc"]]
    merged = mine.merge(thesis[["dataset_id", "algorithm", "fold", "roc_auc"]],
                        left_on=["base_id", "algorithm", "fold"],
                        right_on=["dataset_id", "algorithm", "fold"], suffixes=("", "_thesis"))
    if merged.empty:
        report(f"  {label}: ni skupnih učenj z {other}")
        return
    diff = (merged["roc_auc"] - merged["roc_auc_thesis"]).abs()
    for alg, d in diff.groupby(merged["algorithm"]):
        report(f"  {label}, {NAMES.get(alg, alg)}: {len(d)} učenj, enakih {int((d == 0).sum())}, "
               f"največja |razlika| {d.max():.2e} (proti {other})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="Zagon testa (npr. cc18_leakage) ali pot do results.csv")
    parser.add_argument("--reference", default=None, help="Zagon na referenčnem naboru (medic3_160_leakage)")
    parser.add_argument("--check-against", default="cc18_v4/combined",
                        help="Diplomski zagon za preverbo izvirne različice (privzeto cc18_v4/combined)")
    parser.add_argument("--reference-check-against", default="medic3_160_v2/combined",
                        help="Diplomski zagon za preverbo reference (privzeto medic3_160_v2/combined)")
    parser.add_argument("--also", action="append", default=[],
                        help="Še en zagon testa, ki ga združimo s prvim (lahko večkrat)")
    parser.add_argument("--only", choices=["saturated", "nonsaturated"], default=None,
                        help="Le nasičeni oz. nenasičeni nabori po diplomskem zagonu (--check-against)")
    parser.add_argument("--tag", default=None, help="Izhodne datoteke leakage_TAG_* namesto leakage_*")
    parser.add_argument("--out-dir", default=None, help="Mapa za izhod (privzeto <zagon>/summary)")
    args = parser.parse_args()

    config = load_config()
    leakage, alpha = config["leakage"], config["alpha"]
    n_folds = int(leakage["repeats"]) * config["n_splits"]
    report = Report()

    df_all, run_dir = load_run(args.run, config)
    report(f"Test uhajanja: {os.path.relpath(run_dir, REPO_ROOT)} "
           f"({df_all['base_id'].nunique()} naborov, {len(df_all)} vrstic, {n_folds} foldov)")
    for other in args.also:
        df_other, other_dir = load_run(other, config)
        common = set(df_other["base_id"]) & set(df_all["base_id"])
        if common:
            raise SystemExit(f"--also {other}: nabori se prekrivajo s prvim zagonom: {sorted(common)}")
        report(f"  + {os.path.relpath(other_dir, REPO_ROOT)} ({df_other['base_id'].nunique()} naborov, "
               f"{len(df_other)} vrstic)")
        df_all = pd.concat([df_all, df_other], ignore_index=True)
    if args.only:
        sat = saturated_ids(args.check_against, config["saturation_threshold"])
        keep = df_all["base_id"].isin(sat) == (args.only == "saturated")
        dropped = sorted(set(df_all.loc[~keep, "base_name"]))
        report(f"  --only {args.only} (prag {config['saturation_threshold']} v {args.check_against}): "
               f"ostane {df_all.loc[keep, 'base_id'].nunique()} naborov, izpadejo {dropped or 'nobeden'}")
        df_all = df_all[keep]
    expected = df_all["base_id"].nunique() * len(leakage["arms"]) * len(leakage["algorithms"]) * n_folds
    report(f"  pričakovanih vrstic {expected}, z napako {int(df_all['error'].notna().sum())}")
    df = complete_datasets(df_all, leakage, n_folds, report)
    per_dataset = deltas(df, leakage)
    tests = run_tests(per_dataset, leakage, alpha, allow_share=args.only != "saturated")

    # Pri 5-kratnem preverjanju je testna množica četrtina učne (popravek variance).
    ratio = 1.0 / (config["n_splits"] - 1)
    ref, ref_rows, ref_folds = None, [], {}
    if args.reference:
        ref_all, _ = load_run(args.reference, config)
        ref = complete_datasets(ref_all, leakage, n_folds, report)
        ref_table = deltas(ref, leakage)
        for _, r in ref_table.iterrows():
            folds = fold_deltas(ref, leakage, r["model"], r["arm"])
            ref_folds[(r["model"], r["arm"])] = folds.to_numpy()
            t, p = corrected_resampled_ttest(folds.to_numpy(), ratio)
            ref_rows.append({**r.to_dict(), "fold_deltas": " ".join(f"{v:+.4f}" for v in folds),
                             "n_folds_positive": int((folds > 0).sum()),
                             "corrected_t": t, "corrected_p_two_sided": p})
    ref_df = pd.DataFrame(ref_rows)

    # Odločitev po vnaprej določenem pravilu.
    verdicts = []
    for _, r in tests.iterrows():
        cc18_median = per_dataset[(per_dataset["model"] == r["model"])
                                  & (per_dataset["arm"] == r["arm"])]["delta"].median()
        ref_delta, p_below = np.nan, np.nan
        d = ref_folds.get((r["model"], r["arm"]))
        if d is not None:
            ref_delta = float(d.mean())
            # H1: povprečni delta na referenci < mediana delta na CC18 (mediano 34
            # naborov obravnavamo kot znano konstanto); enostranska p iz t.
            t, _ = corrected_resampled_ttest(d - cc18_median, ratio)
            p_below = float(stats.t.cdf(t, df=len(d) - 1)) if not np.isnan(t) else np.nan
        if r["significant"] is None:
            verdict = f"test ni izveden (manj kot {MIN_DATASETS} naborov)"
        elif not r["significant"]:
            verdict = "ni značilen: ni dokazov za pomnjenje vrednosti"
        elif np.isnan(p_below):
            verdict = "značilen; brez reference ga ne moremo ločiti od splošne občutljivosti"
        elif p_below < alpha:
            verdict = ("značilen, delta na referenci pa značilno manjši od mediane CC18: "
                       "skladno s pomnjenjem (ni dokaz)")
        else:
            verdict = ("značilen, a delta na referenci ni značilno manjši od mediane CC18: "
                       "ne moremo ga ločiti od splošne občutljivosti na preslikavo")
        verdicts.append((cc18_median, ref_delta, p_below, verdict))
    tests["cc18_median_delta"] = [v[0] for v in verdicts]
    tests["reference_delta"] = [v[1] for v in verdicts]
    tests["reference_p_below_median"] = [v[2] for v in verdicts]
    tests["verdict"] = [v[3] for v in verdicts]

    report()
    report("Rezultat (enostranski Wilcoxon, H1: delta > 0; Holm znotraj modela; "
           f"alpha {alpha}):")
    for _, r in tests.iterrows():
        report(f"  {NAMES[r['model']]:11} {NAMES[r['arm']]:20} n={r['n']:2d}  mediana delta "
               f"{r['median_delta']:+.4f}  delta>0 na {r['n_positive']}/{r['n']}  p={r['p']:.4g}  "
               f"p_Holm={r['p_holm']:.4g}")
        report(f"      referenca: delta {r['reference_delta']:+.4f}, p(referenca < mediana CC18) = "
               f"{r['reference_p_below_median']:.4g}")
        report(f"      -> {r['verdict']}")
        share = ("" if np.isnan(r["share_lead_lost"]) else
                 f", izgubljeno {100 * r['share_lead_lost']:.0f} % prednosti")
        report(f"      velikost učinka: d_z = {r['d_z']:+.2f}; delta povprečje {r['mean_delta']:+.4f}, "
               f"IQR [{r['q1_delta']:+.4f}, {r['q3_delta']:+.4f}]; prednost pred "
               f"{NAMES[leakage['control']]} {r['lead_original']:+.4f} -> {r['lead_arm']:+.4f}{share}")

    report()
    report("Preverbe (niso del testa):")
    ctrl = per_dataset[(per_dataset["model"] == leakage["primary"]) & (per_dataset["arm"] == "monotone")]
    if len(ctrl):
        report(f"  padec kontrole ({NAMES[leakage['control']]}) pri monotoni preslikavi: mediana "
               f"{ctrl['drop_control'].median():+.2e}, največji |padec| {ctrl['drop_control'].abs().max():.2e}")
    if args.check_against:
        check_against(df, args.check_against, "izvirna različica", report)
    if ref is not None and args.reference_check_against:
        check_against(ref, args.reference_check_against, "referenca, izvirna", report)
    if len(ref_df):
        report("  referenca po foldih (delta; popravljeni t-test je le informativen):")
        for _, r in ref_df.iterrows():
            report(f"    {NAMES[r['model']]:11} {NAMES[r['arm']]:20} {r['fold_deltas']}  "
                   f"p={r['corrected_p_two_sided']:.3g}")

    out_dir = args.out_dir or os.path.join(run_dir, "summary")
    prefix = f"leakage_{args.tag}_" if args.tag else "leakage_"
    os.makedirs(out_dir, exist_ok=True)
    per_dataset.to_csv(os.path.join(out_dir, prefix + "per_dataset.csv"), index=False)
    tests.to_csv(os.path.join(out_dir, prefix + "tests.csv"), index=False)
    if len(ref_df):
        ref_df.to_csv(os.path.join(out_dir, prefix + "reference.csv"), index=False)
    tex = tests.assign(model=tests["model"].map(NAMES), arm=tests["arm"].map(NAMES))[
        ["model", "arm", "n", "median_delta", "n_positive", "p", "p_holm", "reference_delta",
         "reference_p_below_median"]]
    with open(os.path.join(out_dir, prefix + "tests.tex"), "w", encoding="utf-8") as f:
        f.write(to_latex(
            tex, "Test uhajanja: delta = padec temeljnega modela minus padec CatBoosta "
                 "(ROC-AUC), enostranski Wilcoxonov test s Holmovim popravkom; Medic3: delta "
                 "in enostranski popravljeni t-test, ali je manjši od mediane na CC18.",
            "tab:uhajanje", floatfmt=".4f",
            column_names=["Model", "Različica", "n", "Mediana delta", "delta > 0", "p",
                          "p (Holm)", "Medic3 delta", "p (Medic3 manjši)"]))
    with open(os.path.join(out_dir, prefix + "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report.lines) + "\n")
    print(f"\nZapisano v {os.path.relpath(out_dir, REPO_ROOT)}/{prefix}*")


if __name__ == "__main__":
    main()
