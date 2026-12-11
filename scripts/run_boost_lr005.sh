#!/bin/bash
#SBATCH --job-name=tfm-boost
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/boost-%A_%a.out
#SBATCH --account=fri-users

# Dodatni poskus po mentorjevih pripombah k prvemu osnutku (2026-12-01): XGBoost in
# LightGBM s stopnjo učenja 0,05 in 200 oziroma 500 drevesi (config.yaml:
# boost_lr005, src/models/boost_lr005.py). V istem zagonu tečeta tudi privzeta
# XGBoost in LightGBM, z dvema namenoma: (1) preverba - njuni rezultati morajo biti
# enaki diplomskim (cc18_v4/combined, medic3_raw_v2/combined, medic3_160_v2/combined),
# (2) časi vseh različic so izmerjeni na istem vozlišču.
#
# Samo CPU: particije ne določamo (privzeta particija all, največ 2 dni; long 7 dni).
#
# DVA NAČINA (spremenljivka SPLIT):
#   brez SPLIT       - en array task = en nabor, vseh šest algoritmov zaporedoma;
#                      indeks = mesto nabora v DATASET_SET. Za navadne nabore CC18.
#   SPLIT=algorithm  - en array task = en (nabor, algoritem); indeks = nabor x 6 +
#                      mesto algoritma v ALGORITHMS (0 xgboost, 1 xgboost_lr005_n200,
#                      2 xgboost_lr005_n500, 3 lightgbm, 4 lightgbm_lr005_n200,
#                      5 lightgbm_lr005_n500). Za Medic3 (en nabor: indeksi 0-5) in
#                      štiri velike nabore CC18, da algoritmi tečejo hkrati.
# Runner piše za vsako podmnožico algoritmov svojo datoteko
# (per_dataset/<id>__<algoritmi>.csv), zato si taski ne prepisujejo kontrolnih točk;
# scripts/merge_results.py vse združi v results.csv.
#
# Ocena (2026-12-11, časi privzetih algoritmov v cc18_v4/combined x število dreves;
# na počasnem vozlišču wn116/wn119 do ~2,6-krat dlje): CC18 skupaj ~62 h računanja,
# od tega Devnagari-Script ~39 h in CIFAR_10 ~14 h, ostalih 68 naborov ~3,5 h
# (najdaljši isolet ~1,4 h); Medic3 220 razredov ~13 h (XGBoost s 500 drevesi
# ~6,4 h), 160 razredov ~6 h.
#
# ODDAJA (iz korena repozitorija na Arnesu, po git pull):
#   a) CC18, 68 navadnih naborov:
#      DATASET_SET=cc18 RUN_ID=cc18_boost_lr005 sbatch --array=0-26,28-59,62-69,71%8 scripts/run_boost_lr005.sh
#   b) CC18, štirje veliki (27 mnist_784, 60 Devnagari-Script, 61 CIFAR_10,
#      70 Fashion-MNIST) po algoritmih, v particiji long (XGBoost s 500 drevesi na
#      Devnagari-Script ~17 h na hitrem vozlišču):
#      DATASET_SET=cc18 SPLIT=algorithm RUN_ID=cc18_boost_lr005 sbatch --array=162-167,360-371,420-425 --partition=long --time=4-00:00:00 scripts/run_boost_lr005.sh
#   c) Medic3, vseh 220 razredov:
#      DATASET_SET=medic3 SPLIT=algorithm RUN_ID=medic3_raw_boost_lr005 sbatch --array=0-5 --time=2-00:00:00 scripts/run_boost_lr005.sh
#   d) Medic3, 160 razredov:
#      DATASET_SET=medic3_160 SPLIT=algorithm RUN_ID=medic3_160_boost_lr005 sbatch --array=0-5 --time=2-00:00:00 scripts/run_boost_lr005.sh
# Ponovna oddaja po prekinitvi (TIMEOUT): isti ukaz z ISTIM RUN_ID, le --array s
# prekinjenimi indeksi - runner nadaljuje za zadnjim končanim foldom.

set -euo pipefail

if [ -z "${DATASET_SET:-}" ]; then
    echo "NAPAKA: nastavi DATASET_SET (cc18, medic3 ali medic3_160)." >&2
    exit 1
fi
if [ -z "${RUN_ID:-}" ]; then
    echo "NAPAKA: nastavi RUN_ID (npr. RUN_ID=cc18_boost_lr005), sicer bi vsaka oddaja dobila svojo mapo." >&2
    exit 1
fi
ALGORITHMS="${ALGORITHMS:-xgboost xgboost_lr005_n200 xgboost_lr005_n500 lightgbm lightgbm_lr005_n200 lightgbm_lr005_n500}"
SPLIT="${SPLIT:-dataset}"
MAMBA="$HOME/bin/micromamba run -p ${TABULAR_ENV:-$HOME/envs/tabular3.5}"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs
read -r -a ALGO_LIST <<< "$ALGORITHMS"
N_ALGOS=${#ALGO_LIST[@]}

case "$SPLIT" in
    dataset)
        DS_INDEX=$SLURM_ARRAY_TASK_ID
        RUN_ALGOS=("${ALGO_LIST[@]}")
        ;;
    algorithm)
        DS_INDEX=$((SLURM_ARRAY_TASK_ID / N_ALGOS))
        RUN_ALGOS=("${ALGO_LIST[$((SLURM_ARRAY_TASK_ID % N_ALGOS))]}")
        ;;
    *)
        echo "NAPAKA: SPLIT mora biti dataset ali algorithm, ne '$SPLIT'." >&2
        exit 1
        ;;
esac

# tail -n1: micromamba run lahko na stdout doda uvodne vrstice, zanima nas le število.
N_SPECS=$($MAMBA python -c "from src.config import load_config, dataset_specs; print(len(dataset_specs(load_config(), '$DATASET_SET')))" | tail -n1)
if [ "$DS_INDEX" -ge "$N_SPECS" ]; then
    echo "NAPAKA: task $SLURM_ARRAY_TASK_ID da nabor $DS_INDEX, ki je izven obsega (0..$((N_SPECS - 1)))." >&2
    exit 1
fi

echo "RUN_ID=$RUN_ID  (task $SLURM_ARRAY_TASK_ID: nabor $DS_INDEX od $N_SPECS v $DATASET_SET, algoritmi: ${RUN_ALGOS[*]})"
$MAMBA python -m src.run_one_dataset \
    --dataset-set "$DATASET_SET" --index "$DS_INDEX" --run-id "$RUN_ID" \
    --algorithms "${RUN_ALGOS[@]}"
