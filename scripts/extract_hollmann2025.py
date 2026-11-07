"""Iz dodatnega gradiva članka o TabPFN v2 izlušči ROC-AUC po podatkovnih množicah.

Vir: Hollmann in sod., »Accurate predictions on small data with a tabular
foundation model«, Nature 637, 319-326 (2025), doi 10.1038/s41586-024-08328-6,
Supplementary Information (41586_2024_8328_MOESM1_ESM.pdf):
https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_MOESM1_ESM.pdf

Uporabimo Supplementary Table 4 (»Raw Performance Scores per Dataset for the
TabZilla Benchmark«): povprečni ROC-AUC in standardni odklon čez delitve za 102
klasifikacijski množici in 11 metod, po eni uri uglaševanja. Uglaševanje,
delitve in metrika so opisani v članku (Methods); povzetek v results/literature/README.md.

PDF pretvorimo v besedilo s `pdftotext -layout` (poppler-utils), nato vsako vrstico
tabele razčlenimo na ime, nalogo OpenML, identifikator množice in 11 parov
»vrednost (± odklon)«. Skript se ustavi, če katera vrstica nima natanko 11 parov ali
tabela nima 102 različnih množic, zato ničesar ne izpusti tiho.

Zagon (iz korena repozitorija):
    python scripts/extract_hollmann2025.py <pot/do/41586_2024_8328_MOESM1_ESM.pdf>
Izhod: results/literature/hollmann2025_tabzilla.csv
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO_ROOT, "results", "literature", "hollmann2025_tabzilla.csv")

# Vrstni red stolpcev v glavi tabele 4 (AutoGluon, CatBoost, KNN, LightGBM, RF,
# »Linear Regression« - pri klasifikaciji logistična regresija -, MLP, SVM, XGB,
# TabPFN (PHE), TabPFN).
METHODS = ["autogluon", "catboost", "knn", "lightgbm", "random_forest", "linear",
           "mlp", "svm", "xgboost", "tabpfn_phe", "tabpfn"]
N_DATASETS = 102  # članek: »102 datasets« v zbirki TabZilla
ROW = re.compile(r"^(\S+)\s+(\d+) \((\d+)\)\s+(.*)$")
PAIR = re.compile(r"(-?\d+\.\d+)\s*\(±\s*(\d+\.\d+)\)")


def parse_table4(text):
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Supplementary Table 4")]
    if len(starts) != 1:
        raise SystemExit(f"Pričakovan en začetek tabele 4, najdenih {len(starts)}")
    rows = []
    for line in lines[starts[0] + 1:]:
        m = ROW.match(line)
        if not m:
            continue  # glava, številka strani, prazna vrstica
        pairs = PAIR.findall(m.group(4))
        if len(pairs) != len(METHODS):
            raise SystemExit(f"Vrstica nima {len(METHODS)} vrednosti: {line!r}")
        row = {"name": m.group(1), "task_id": int(m.group(2)), "dataset_id": int(m.group(3))}
        for method, (mean, std) in zip(METHODS, pairs):
            row[method] = float(mean)
            row[method + "_std"] = float(std)
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table) != N_DATASETS or table["dataset_id"].nunique() != N_DATASETS:
        raise SystemExit(f"Pričakovanih {N_DATASETS} različnih množic, najdenih "
                         f"{len(table)} vrstic in {table['dataset_id'].nunique()} množic")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", help="41586_2024_8328_MOESM1_ESM.pdf")
    args = parser.parse_args()
    with open(args.pdf, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    try:
        text = subprocess.run(["pdftotext", "-layout", args.pdf, "-"], check=True,
                              capture_output=True, text=True).stdout
    except FileNotFoundError:
        sys.exit("Manjka pdftotext (paket poppler-utils).")
    table = parse_table4(text)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"PDF sha256 {digest}")
    print(f"Tabela 4: {len(table)} množic, {len(METHODS)} metod -> {os.path.relpath(OUT, REPO_ROOT)}")


if __name__ == "__main__":
    main()
