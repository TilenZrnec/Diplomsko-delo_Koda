"""Register modelov: ime iz config.yaml -> modul z run() funkcijo.

Vsak modul izpostavi:
  * run(X_train, y_train, X_test, y_test, categorical_cols, random_state) -> dict
    s ključi model, roc_auc, train_time_s, inference_time_s, error,
    preprocessing, raw_error, device, proba;
  * USES_GPU (bool) - ali teče na GPU; runner take modele pred prvim merjenim
    učenjem ogreje, da fold 0 ne vsebuje nalaganja utež in inicializacije CUDA.
"""

from . import (
    boost_lr005,
    catboost_model,
    lightgbm_model,
    random_forest,
    tabicl_model,
    tabpfn_model,
    xgboost_model,
    xgboost_tuned,
)

REGISTRY = {
    "random_forest": random_forest,
    "xgboost": xgboost_model,
    "lightgbm": lightgbm_model,
    "catboost": catboost_model,
    "tabpfn": tabpfn_model,
    "tabicl": tabicl_model,
    # Poskus uglaševanja (ni v config.yaml algorithms; poženeš ga z --algorithms
    # xgboost_tuned): XGBoost z iskanjem po mreži in gnezdenim prečnim preverjanjem.
    "xgboost_tuned": xgboost_tuned,
}

# Dodatni poskus po mentorjevih pripombah (2026-12-01): XGBoost in LightGBM z nižjo
# stopnjo učenja in več drevesi, npr. xgboost_lr005_n200. Imena in parametri so v
# config.yaml (boost_lr005); tudi teh ni v config.yaml algorithms, zato jih glavni
# protokol nikoli ne požene - le scripts/run_boost_lr005.sh z --algorithms.
REGISTRY.update(boost_lr005.variants())
