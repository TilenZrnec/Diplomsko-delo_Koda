"""XGBoost in LightGBM z nižjo stopnjo učenja in več drevesi (dodatni poskus).

Mentor je v pripombah k prvemu osnutku (2026-12-01) rezultate drevesnih modelov
označil za sumljivo slabe in zapisal, da se za veliko razredov (kot Medic3)
priporoča nižja stopnja učenja, npr. 0,05, in več dreves, 200 do 500. Ta modul iz
config.yaml (razdelek boost_lr005) naredi po en algoritem za vsako vrstico, npr.
xgboost_lr005_n200 (stopnja učenja 0,05, 200 dreves), in ga src/models/__init__.py
doda v REGISTRY. Runner ga zato kliče natanko tako kot privzete algoritme.

Vsaka različica pokliče run() privzetega modula (xgboost_model ali lightgbm_model)
z dodatnim argumentom params. Vhod, predobdelava, seme in foldi so zato natanko
isti kot pri privzetem algoritmu; razlikujejo se le parametri iz config.yaml. To ni
uglaševanje: nastavitvi sta določeni vnaprej, ne izbrani na podatkih. Uporabljeni
parametri gredo v stolpec hyperparameters (JSON) vsake vrstice rezultatov.

Zagon na Arnesu: scripts/run_boost_lr005.sh (v istem zagonu tečeta tudi privzeta
XGBoost in LightGBM - preverba proti diplomskim rezultatom in časi na istem vozlišču).
"""

from types import SimpleNamespace

from src.config import load_config
from src.models import lightgbm_model, xgboost_model

# Privzeti moduli, ki jih različica lahko razširi, in ime za stolpec model.
BASES = {"xgboost": (xgboost_model, "XGBoost"), "lightgbm": (lightgbm_model, "LightGBM")}


def make_variant(name, spec):
    """Iz ene vrstice config.yaml naredi objekt z run() in USES_GPU, kot ga pričakuje runner."""
    params = dict(spec)
    base_name = params.pop("base", None)
    if base_name not in BASES:
        raise KeyError(f"config.yaml boost_lr005.{name}: base mora biti eden od {sorted(BASES)}, "
                       f"ne {base_name!r}")
    module, label = BASES[base_name]
    model_name = f"{label} ({', '.join(f'{k}={v}' for k, v in params.items())})"

    def run(X_train, y_train, X_test, y_test, categorical_cols, random_state):
        result = module.run(X_train, y_train, X_test, y_test, categorical_cols, random_state,
                            params=params)
        result["model"] = model_name
        result["tuning"] = dict(params)  # runner ga zapiše v stolpec hyperparameters
        return result

    return SimpleNamespace(run=run, USES_GPU=module.USES_GPU, BASE=base_name,
                           PARAMS=dict(params), PREPROCESSING=module.PREPROCESSING)


def variants(config=None):
    """{ime: različica} za vse vrstice razdelka boost_lr005 v config.yaml."""
    section = (config or load_config()).get("boost_lr005") or {}
    return {name: make_variant(name, spec) for name, spec in section.items()}
