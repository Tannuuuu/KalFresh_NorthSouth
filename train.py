"""
train.py - Train the models and save the bundle (no metrics; see evaluate.py).

1. Q10 is fitted from the data: per training fruit, total life L = End_Of_Life_Day;
   a straight line through log(mean L per storage group) vs group temperature gives
   Q10 = exp(-10 * slope).
2. Each photo's days left is converted to the reference temperature T_REF_C:
   rsl_ref = RSL * Q10 ** ((T_group - T_REF_C) / 10).
3. rsl_ref_reg (LightGBM regressor, image features only) predicts rsl_ref.
4. stage_model (ordinal.OrdinalStageClassifier) predicts the ripening stage.
Early stopping uses GroupKFold by fruit on the training split only.
Run: python train.py
"""

import json
import os
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from config import (
    COLOUR_FEATURES, GROUP_TEMP_C, LGBM_RSL_PARAMS, LGBM_STAGE_PARAMS, MODEL_PATH, OOD_PCT_HIGH, OOD_PCT_LOW,
    Q10_SENSITIVITY_AMBIENT_C, REPORTS_DIR, T_REF_C,
)
from dataset import build_or_load_dataset, censored_counts, get_train_test_split, labelled, load_feature_refs
from features import FEATURE_NAMES
from ordinal import OrdinalStageClassifier, fit_grouped_early_stopping

PACKAGES = ["lightgbm", "scikit-learn", "scikit-image", "opencv-python-headless", "numpy", "pandas"]


def fit_q10(fruit_life: pd.DataFrame, group_temp: dict) -> float:
    """fruit_life: one row per fruit with 'Storage Group' and 'End_Of_Life_Day'."""
    means = fruit_life.groupby('Storage Group')['End_Of_Life_Day'].mean()
    temps = np.array([group_temp[g] for g in means.index])
    slope = np.polyfit(temps, np.log(means.to_numpy(dtype=float)), 1)[0]
    return float(np.exp(-10.0 * slope))


def rsl_at_reference(rsl: np.ndarray, temp_c: np.ndarray, q10: float, t_ref_c: float = T_REF_C) -> np.ndarray:
    """Days left at temp_c converted to the reference temperature."""
    return np.asarray(rsl, float) * q10 ** ((np.asarray(temp_c, float) - t_ref_c) / 10.0)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).strip()
    except Exception:
        return "unknown"


def train_bundle(train_df: pd.DataFrame, feature_refs: dict, q10: float) -> dict:
    """Fit both models on labelled training rows and return the model bundle."""
    X = train_df[FEATURE_NAMES]
    groups = train_df['Sample'].to_numpy()
    stage_model = OrdinalStageClassifier(LGBM_STAGE_PARAMS).fit(
        X, train_df['Ripening Index Classification'].to_numpy(), groups)
    rsl_ref = rsl_at_reference(train_df['RSL'], train_df['storage_temp'], q10)
    rsl_ref_reg = fit_grouped_early_stopping(LGBMRegressor, LGBM_RSL_PARAMS, X, rsl_ref, groups)
    Xc = train_df[list(COLOUR_FEATURES)]
    colour_stage_model = OrdinalStageClassifier(LGBM_STAGE_PARAMS).fit(
        Xc, train_df['Ripening Index Classification'].to_numpy(), groups)
    colour_rsl_ref_reg = fit_grouped_early_stopping(LGBMRegressor, LGBM_RSL_PARAMS, Xc, rsl_ref, groups)
    ranges = {f: (float(np.percentile(X[f], OOD_PCT_LOW)), float(np.percentile(X[f], OOD_PCT_HIGH)))
              for f in FEATURE_NAMES}
    return {
        'stage_model': stage_model,
        'rsl_ref_reg': rsl_ref_reg,
        'feature_names': list(FEATURE_NAMES),
        'feature_refs': feature_refs,
        'q10': float(q10),
        't_ref_c': T_REF_C,
        'feature_ranges': ranges,
        'colour_stage_model': colour_stage_model,
        'colour_rsl_ref_reg': colour_rsl_ref_reg,
        'colour_feature_names': list(COLOUR_FEATURES),
        'versions': {p: version(p) for p in PACKAGES},
        'trained_at': datetime.now(timezone.utc).isoformat(timespec="seconds"),
        'git_commit': _git_commit(),
    }


def _write_json(name: str, obj) -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def train_models() -> dict:
    df = build_or_load_dataset()
    cens = censored_counts(df)
    print(f"Censored fruit (never reached end of shelf life), excluded from training: {cens}")
    _write_json("censored.json", cens)

    train_df, _ = get_train_test_split(df)
    train_df = labelled(train_df)
    fruit = train_df.drop_duplicates('Sample')[['Storage Group', 'End_Of_Life_Day']]
    q10 = fit_q10(fruit, GROUP_TEMP_C)
    print(f"Q10 fitted on {len(fruit)} training fruit: {q10:.3f}")
    sens = {str(t): fit_q10(fruit, {**GROUP_TEMP_C, "Tam": t}) for t in Q10_SENSITIVITY_AMBIENT_C}
    _write_json("q10_sensitivity.json", {"ambient_assumed_c_to_q10": sens})

    bundle = train_bundle(train_df, load_feature_refs(), q10)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model bundle to {MODEL_PATH}")
    return bundle


if __name__ == "__main__":
    train_models()
