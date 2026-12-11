"""LightGBM (privzeti hiperparametri).

Nativno obravnava manjkajoče vrednosti. Kategorične spremenljivke se
pretvorijo v pandas 'category' dtype, kar LightGBM prepozna kot nativne
kategorične stolpce (brez ročnega kodiranja).

Zakaj kategorične stolpce naštejemo izrecno (categorical_feature), čeprav je
privzeto 'auto': 'auto' upošteva le NEurejene pandas kategorične stolpce,
openml-python pa vse nominalne atribute označi kot urejene (ordered=True), čeprav
vrstnega reda nimajo. Privzeti klic na takem vhodu bi jih tiho obravnaval kot
številske kode. Izrecni seznam da natanko isto kot privzeti klic fit(X, y) na
pravilno označenih (neurejenih) stolpcih - preverjeno 2026-10-14 (razlika
napovedi 0), preverja ga scripts/audit_defaults.py.
"""

import time

from lightgbm import LGBMClassifier

from src.utils import compute_roc_auc, describe_device

USES_GPU = False

PREPROCESSING = (
    "nativna obravnava NaN; kategorične stolpce pretvorimo v pandas "
    "'category' dtype za nativno kategorično podporo LightGBM; preostale "
    "stolpce eksplicitno pretvorimo v float (nekateri numerični OpenML "
    "atributi se zaradi manjkajočih vrednosti naložijo kot object dtype)"
)


def run(X_train, y_train, X_test, y_test, categorical_cols, random_state, params=None):
    """Privzeti LightGBM. params (slovar) poda le dodatni poskus boost_lr005
    (src/models/boost_lr005.py, npr. learning_rate in n_estimators); privzeto
    None, tj. knjižnične privzete vrednosti - glavni protokol ga nikoli ne poda."""
    result = {
        "model": "LightGBM",
        "roc_auc": None,
        "train_time_s": None,
        "inference_time_s": None,
        "error": None,
        "preprocessing": PREPROCESSING,
        "raw_error": None,
        "device": describe_device(USES_GPU),
        "proba": None,
        "classes": None,
    }
    try:
        X_train = X_train.copy()
        X_test = X_test.copy()

        numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
        # nekateri OpenML atributi so uradno numerični, a se zaradi manjkajočih
        # vrednosti naložijo kot object dtype (npr. stolpec, ki je 100 % NaN) -
        # LightGBM sprejme le int/float/bool/category, zato jih eksplicitno pretvorimo
        X_train[numeric_cols] = X_train[numeric_cols].astype(float)
        X_test[numeric_cols] = X_test[numeric_cols].astype(float)

        for c in categorical_cols:
            X_train[c] = X_train[c].astype("category")
            X_test[c] = X_test[c].astype("category").cat.set_categories(X_train[c].cat.categories)

        clf = LGBMClassifier(random_state=random_state, verbosity=-1, **(params or {}))

        t0 = time.perf_counter()
        clf.fit(X_train, y_train, categorical_feature=categorical_cols or "auto")
        result["train_time_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        proba = clf.predict_proba(X_test)
        result["inference_time_s"] = time.perf_counter() - t0

        # classes_ so oznake razredov v vrstnem redu stolpcev proba. Pri naborih
        # z zelo redkimi razredi jih je lahko manj kot v celotnem naboru (razreda,
        # ki ga v učnem foldu ni, model ne pozna), zato jih metrika potrebuje.
        result["classes"] = clf.classes_
        result["roc_auc"] = compute_roc_auc(y_test, proba, clf.classes_)
        result["proba"] = proba
    except Exception as e:
        result["error"] = str(e)
    return result
